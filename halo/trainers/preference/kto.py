# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Distributed KTO trainer: EP, TP and PP; CP unsupported (it would split the full-sequence log-prob sums and KL term).
Under EP/TP the reference is not parallelized. PP is precompute-only and ``apo_zero_unpaired``-only, a per-row function
of the last stage's logits."""

import functools
import weakref
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import is_peft_model
from trl import KTOTrainer
from trl.models.utils import disable_gradient_checkpointing
from trl.trainer.utils import use_adapter

from halo.data.completion_spans import completion_labels
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.kernels.logprobs import sequence_logprobs
from halo.models.introspection.config_access import narrow_to_text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.head_projection import HeadProjector, OutputEmbedding, resolve_output_embedding
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
from halo.trainers.parallelism.pipeline_loss_adapter import PipelineLossAdapter, row_count_normalizer, rows_with_labels
from halo.trainers.parallelism.pipeline_rules import (
    reject_missing_precomputed_reference,
    reject_positional_model_or_args,
    reject_pp_compute_metrics,
    reject_pp_ref_model,
)
from halo.trainers.preference.preference_rules import reject_kto_pp_loss_type
from halo.trainers.preference.trl_preference import TRLPreferenceMixin
from halo.trainers.trl_dataset_prep import TRLDatasetPrepMixin

_KTO_NON_MODEL_KEYS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "completion_mask",
        "KL_input_ids",
        "KL_attention_mask",
        "KL_completion_mask",
        "KL_token_type_ids",
        "KL_mm_token_type_ids",
        "label",
        "ref_logps",
        "ref_KL_logps",
    }
)
_KTO_MODALITY_KEYS = frozenset(
    {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "mm_token_type_ids",
        "KL_mm_token_type_ids",
    }
)
_HYBRID_SDPA_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"})


def _right_pad_2d(tensor: torch.Tensor, width: int, value: int) -> torch.Tensor:
    return tensor if tensor.size(1) >= width else F.pad(tensor, (0, width - tensor.size(1)), value=value)


def _backbone_attention_mask(
    unwrapped_model: nn.Module, attention_mask: torch.Tensor
) -> torch.Tensor | dict[str, torch.Tensor | None]:
    """On a right-padded Qwen3.5 text batch under ``sdpa``, causal full attention over ``[0, t]`` is identical at every
    real query ``t < L_i`` without materializing a 4D ``[B, 1, T, T]`` additive mask, letting PyTorch dispatch Flash
    SDP with native GQA while ``linear_attention`` keeps ``attention_mask`` to zero right-padded states."""
    if attention_mask.dim() != 2 or attention_mask.numel() == 0:
        return attention_mask
    base = base_transformers_model(unwrapped_model)
    text_cfg = narrow_to_text_config(getattr(base, "config", None))
    if (
        getattr(text_cfg, "model_type", None) in _HYBRID_SDPA_MODEL_TYPES
        and getattr(text_cfg, "_attn_implementation", None) == "sdpa"
        and bool((attention_mask[:, :-1] >= attention_mask[:, 1:]).all() and (attention_mask[:, 0] != 0).all())
    ):
        return {"full_attention": None, "linear_attention": attention_mask}
    return attention_mask


class DistributedKTOTrainer(
    TRLPreferenceMixin, HiddenStateForwardMixin, DistributedTrainerMixin, TRLDatasetPrepMixin, KTOTrainer
):
    _tag_names = ["trl", "kto"]

    PP_REFUSAL = None
    REFERENCE_COLUMNS = ("ref_logps", "ref_KL_logps")
    REFERENCE_TOKEN_SETTINGS = "per_device_train_batch_size or dataset_num_proc, which pair the KL completions"
    LIGER_DISABLE_REASON = (
        "Disabling TRL's use_liger_kernel for KTO: TRL's chunked KTO log-prob path refuses the "
        "router aux loss. Liger kernels are still applied at the model level by "
        "load_distributed_model."
    )

    def _reject_unsupported_pp_options(self, kwargs: dict) -> None:
        """The PP loss reproduces ``beta`` and both desirability weights; ctor parameters are read from ``kwargs``
        only, as in DPO."""
        reject_positional_model_or_args(kwargs)
        training_args = kwargs["args"]
        reject_kto_pp_loss_type(training_args)
        reject_pp_ref_model(kwargs.get("ref_model"), "the ref_logps dataset column")
        reject_missing_precomputed_reference(
            "KTO",
            training_args,
            kwargs.get("train_dataset"),
            kwargs.get("eval_dataset"),
            ("ref_logps",),
        )
        reject_pp_compute_metrics(
            kwargs.get("compute_metrics"),
            (
                "TRL's KTO "
                "prediction_step hands metrics the RAW logits plane (outputs.logits, paired with "
                "input_ids), and a pipeline can only serve that by broadcasting "
                "[rows, max_length, vocab] logits from the last stage to every rank in the chain — "
                "the eval hop the adapter's predictions_fn exists to shrink, and multiple GB per "
                "row at a production vocabulary. Any smaller tensor would be a different "
                "prediction than the non-PP path's. Evaluate on eval_loss alone, or compute the "
                "metric in a non-PP run."
            ),
        )

    def _reference_columns(self) -> tuple[str, ...]:
        """``ref_KL_logps`` only when the loss carries a KL term (``calculate_KL``, never under PP)."""
        return self.REFERENCE_COLUMNS if self.calculate_KL else ("ref_logps",)

    def _reference_settings(self) -> dict:
        """The collator's truncation, which keeps the start of each assembled sequence."""
        return {"max_length": self.args.max_length}

    def _pp_loss_adapter(self) -> PipelineLossAdapter:
        """Rows are independent, so the microbatch split is safe at any size. ``pin_runner_columns=False`` because
        KTO's columns feed TRL's unpaired-preference collator, which needs TRL's own signature set."""
        return PipelineLossAdapter(
            token_loss_fn=self._pp_kto_token_loss,
            batch_transform=self._pp_kto_batch_transform,
            normalizer=row_count_normalizer,
            extra_target_keys=("ref_logps", "label"),
            pad_spec={"completion_mask": 0},
            eval_normalizer=row_count_normalizer,
            pin_runner_columns=False,
        )

    def _pp_kto_batch_transform(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Labels are the completion token ids at the positions TRL's shifted ``completion_mask`` scores; ``label``
        becomes a per-row float tensor so the microbatch split can carry it."""
        input_ids = batch["input_ids"]
        return {
            "input_ids": input_ids,
            "attention_mask": batch["attention_mask"],
            "labels": completion_labels(input_ids, batch["completion_mask"]),
            "ref_logps": batch["ref_logps"].float(),
            "label": torch.as_tensor(batch["label"], dtype=torch.float32, device=input_ids.device),
        }

    def _pp_kto_token_loss(self, logits: torch.Tensor, target: dict[str, torch.Tensor]) -> torch.Tensor:
        """Summed per-row apo_zero_unpaired losses: ``desirable_weight · (1 − σ(β·logratio))`` and ``undesirable_weight
        · σ(β·logratio)``. TRL takes ``losses.nanmean()``; sum ÷ row count is equivalent when no row is NaN, and lets a
        NaN from corrupted data or references surface instead of being dropped from the mean."""
        seq_logps = sequence_logprobs(logits, target["labels"])
        logratios = seq_logps - target["ref_logps"].float()
        desirable = target["label"].bool()
        per_row = torch.where(
            desirable,
            self.desirable_weight * (1 - torch.sigmoid(self.beta * logratios)),
            self.undesirable_weight * torch.sigmoid(self.beta * logratios),
        )
        return (per_row * rows_with_labels(target["labels"]).float()).sum()

    def _resolve_kto_embedding(self, unwrapped_model: nn.Module) -> OutputEmbedding | None:
        """Cached output embedding for hidden-state KTO scoring; ``None`` when the head is quantized or unsupported."""
        base = base_transformers_model(unwrapped_model)
        cache = getattr(self, "_kto_output_embeddings", None)
        if cache is None:
            cache = self._kto_output_embeddings = weakref.WeakKeyDictionary()
        if base not in cache:
            try:
                emb = resolve_output_embedding(base, self._head_transform(base))
            except (TypeError, ValueError):
                emb = None
            if emb is not None and (
                not isinstance(emb.linear, nn.Linear)
                or hasattr(emb.linear.weight, "quant_state")
                or getattr(emb.linear.weight, "dtype", None) not in (torch.float16, torch.bfloat16, torch.float32)
            ):
                emb = None
            cache[base] = emb
        return cache[base]

    def _can_use_chunked_kto(self, model: nn.Module, inputs: object, *, return_outputs: bool) -> bool:
        """Whether ``inputs`` can score through ``HeadProjector`` without materializing ``[B, T, V]`` logits."""
        if (
            return_outputs
            or getattr(self, "is_encoder_decoder", False)
            or getattr(self, "aux_loss_enabled", False)
            or getattr(self, "_tp_size", 1) != 1
            or getattr(self, "_pp_runner", None) is not None
            or not isinstance(inputs, Mapping)
            or "input_ids" not in inputs
            or "completion_mask" not in inputs
            or any(inputs.get(key) is not None for key in _KTO_MODALITY_KEYS)
        ):
            return False
        unwrapped = self.accelerator.unwrap_model(model)
        if self._resolve_kto_embedding(unwrapped) is None:
            return False
        return not (
            self.ref_model is not None
            and not getattr(self, "precompute_ref_logps", False)
            and self._resolve_kto_embedding(self.accelerator.unwrap_model(self.ref_model)) is None
        )

    def _kto_head_projector(self, unwrapped_model: nn.Module) -> HeadProjector:
        emb = self._resolve_kto_embedding(unwrapped_model)
        if emb is None:
            raise RuntimeError("KTO hidden-state scoring resolved no supported OutputEmbedding.")
        return emb.projector()

    def _score_kto_sequences(
        self,
        unwrapped_model: nn.Module,
        head: HeadProjector,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        completion_mask: torch.Tensor,
        extra_kwargs: Mapping,
        *,
        compute_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run ``hidden_state_backbone`` and score ``HeadProjector.logprobs`` at ``completion_mask[:, 1:]`` only."""
        bump_forward_generation()
        backbone = hidden_state_backbone(unwrapped_model)
        attn_arg = _backbone_attention_mask(unwrapped_model, attention_mask)
        with self.accelerator.autocast():
            hidden = backbone(
                input_ids=input_ids,
                attention_mask=attn_arg,
                use_cache=False,
                **extra_kwargs,
            ).last_hidden_state[:, :-1, :]
        targets = input_ids[:, 1:]
        mask = completion_mask[:, 1:].bool()
        kept = mask.flatten().nonzero().squeeze(1)
        proj_inputs = head.head_inputs_at(hidden, kept)
        flat_targets = targets.flatten().index_select(0, kept)
        logps_kept, ent_kept = head.logprobs(proj_inputs, flat_targets, 1.0, compute_entropy=compute_entropy)
        per_token_logps = logps_kept.new_zeros(mask.numel()).index_put((kept,), logps_kept).view(mask.shape)
        per_token_ent = (
            ent_kept.detach().new_zeros(mask.numel()).index_put((kept,), ent_kept.detach()).view(mask.shape)
            if compute_entropy
            else None
        )
        return per_token_logps.sum(-1), per_token_ent

    def _score_kto_pair_no_grad(
        self, unwrapped_model: nn.Module, batch: Mapping
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score ``(completion_logps, KL_logps)`` in one concatenated ``no_grad`` forward when ``calculate_KL`` is on."""
        head = self._kto_head_projector(unwrapped_model)
        comp_extra = {k: v for k, v in batch.items() if k not in _KTO_NON_MODEL_KEYS}
        if not self.calculate_KL:
            comp_logps, _ = self._score_kto_sequences(
                unwrapped_model,
                head,
                batch["input_ids"],
                batch["attention_mask"],
                batch["completion_mask"],
                comp_extra,
                compute_entropy=False,
            )
            return comp_logps, None
        if comp_extra or "KL_token_type_ids" in batch:
            comp_logps, _ = self._score_kto_sequences(
                unwrapped_model,
                head,
                batch["input_ids"],
                batch["attention_mask"],
                batch["completion_mask"],
                comp_extra,
                compute_entropy=False,
            )
            kl_extra = {"token_type_ids": batch["KL_token_type_ids"]} if "KL_token_type_ids" in batch else {}
            kl_logps, _ = self._score_kto_sequences(
                unwrapped_model,
                head,
                batch["KL_input_ids"],
                batch["KL_attention_mask"],
                batch["KL_completion_mask"],
                kl_extra,
                compute_entropy=False,
            )
            return comp_logps, kl_logps

        comp_ids, kl_ids = batch["input_ids"], batch["KL_input_ids"]
        rows = comp_ids.size(0)
        width = max(comp_ids.size(1), kl_ids.size(1))
        raw_pad = getattr(self, "padding_value", None)
        pad_id = int(raw_pad) if raw_pad is not None and raw_pad >= 0 else 0
        cat_ids = torch.cat((_right_pad_2d(comp_ids, width, pad_id), _right_pad_2d(kl_ids, width, pad_id)), dim=0)
        cat_attn = torch.cat(
            (_right_pad_2d(batch["attention_mask"], width, 0), _right_pad_2d(batch["KL_attention_mask"], width, 0)),
            dim=0,
        )
        cat_mask = torch.cat(
            (_right_pad_2d(batch["completion_mask"], width, 0), _right_pad_2d(batch["KL_completion_mask"], width, 0)),
            dim=0,
        )
        both_logps, _ = self._score_kto_sequences(
            unwrapped_model, head, cat_ids, cat_attn, cat_mask, {}, compute_entropy=False
        )
        return both_logps[:rows], both_logps[rows:]

    def _redirected_kto_pair_no_grad(self, target_model: nn.Module, batch: Mapping):
        unwrapped = self.accelerator.unwrap_model(target_model)
        fn = functools.partial(self._score_kto_pair_no_grad, unwrapped, batch)
        return self._chunked_forward_redirection(
            target_model, unwrapped, lambda **_kw: fn(), input_ids=batch["input_ids"]
        )

    def compute_ref_log_probs(self, model, inputs):
        if not self._can_use_chunked_kto(model, inputs, return_outputs=False):
            return super().compute_ref_log_probs(model, inputs)
        batch = {k: (v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
            if self.ref_model is None and is_peft_model(self.model):
                policy_unwrapped = self.accelerator.unwrap_model(self.model)
                with use_adapter(
                    policy_unwrapped, adapter_name="ref" if "ref" in policy_unwrapped.peft_config else None
                ):
                    return self._redirected_kto_pair_no_grad(model, batch)
            return self._redirected_kto_pair_no_grad(model, batch)

    def _forward_kto_policy(
        self, unwrapped_policy: nn.Module, batch: Mapping, side_outputs: dict[str, torch.Tensor | None]
    ) -> torch.Tensor:
        policy_head = self._kto_head_projector(unwrapped_policy)
        if self.calculate_KL:
            kl_extra = {"token_type_ids": batch["KL_token_type_ids"]} if "KL_token_type_ids" in batch else {}
            with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
                kl_logps, _ = self._score_kto_sequences(
                    unwrapped_policy,
                    policy_head,
                    batch["KL_input_ids"],
                    batch["KL_attention_mask"],
                    batch["KL_completion_mask"],
                    kl_extra,
                    compute_entropy=False,
                )
            side_outputs["kl_logps"] = kl_logps
        comp_extra = {k: v for k, v in batch.items() if k not in _KTO_NON_MODEL_KEYS}
        completion_logps, per_token_entropy = self._score_kto_sequences(
            unwrapped_policy,
            policy_head,
            batch["input_ids"],
            batch["attention_mask"],
            batch["completion_mask"],
            comp_extra,
            compute_entropy=True,
        )
        side_outputs["per_token_entropy"] = per_token_entropy
        return completion_logps

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self._can_use_chunked_kto(model, inputs, return_outputs=return_outputs):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        return self._chunked_kto_compute_loss(model, inputs)

    def _chunked_kto_compute_loss(self, model: nn.Module, inputs: Mapping) -> torch.Tensor:
        """Exact TRL 1.14 KTO objective scored through ``HeadProjector`` on completion tokens + concatenated ref pass."""
        mode = "train" if self.model.training else "eval"
        batch = {k: (v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        labels = batch["label"]
        num_chosen = labels.sum().to(self.accelerator.device)
        num_rejected = (len(labels) - num_chosen).to(self.accelerator.device)

        ref_completion_logps = ref_kl_logps = None
        if not self.precompute_ref_logps:
            with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
                if is_peft_model(self.model) and self.ref_model is None:
                    unwrapped_policy = self.accelerator.unwrap_model(model)
                    with use_adapter(
                        unwrapped_policy, adapter_name="ref" if "ref" in unwrapped_policy.peft_config else None
                    ):
                        ref_completion_logps, ref_kl_logps = self._redirected_kto_pair_no_grad(model, batch)
                else:
                    ref_completion_logps, ref_kl_logps = self._redirected_kto_pair_no_grad(self.ref_model, batch)

        unwrapped_policy = self.accelerator.unwrap_model(model)
        side_outputs: dict[str, torch.Tensor | None] = {"kl_logps": None, "per_token_entropy": None}
        policy_fn = functools.partial(self._forward_kto_policy, unwrapped_policy, batch, side_outputs)
        completion_logps = self._chunked_forward_redirection(
            model, unwrapped_policy, lambda **_kw: policy_fn(), input_ids=batch["input_ids"]
        )
        kl_logps = side_outputs["kl_logps"]
        per_token_entropy = side_outputs["per_token_entropy"]
        if completion_logps.shape[0] != len(labels):
            raise ValueError(
                "There is a mismatch between the number of examples in this batch and the number of "
                "examples for which an output sequence was predicted."
            )

        device = completion_logps.device
        bool_labels = torch.as_tensor(labels, dtype=torch.bool, device=device)
        chosen_idx = torch.nonzero(bool_labels, as_tuple=False).view(-1)
        rejected_idx = torch.nonzero(~bool_labels, as_tuple=False).view(-1)
        chosen_logps = completion_logps.index_select(0, chosen_idx)
        rejected_logps = completion_logps.index_select(0, rejected_idx)

        if self.precompute_ref_logps:
            ref_chosen_logps = batch["ref_logps"].index_select(0, chosen_idx)
            ref_rejected_logps = batch["ref_logps"].index_select(0, rejected_idx)
            ref_kl_logps = batch["ref_KL_logps"] if self.calculate_KL else None
        else:
            ref_chosen_logps = ref_completion_logps.index_select(0, chosen_idx)
            ref_rejected_logps = ref_completion_logps.index_select(0, rejected_idx)

        if self.calculate_KL:
            kl = (kl_logps - ref_kl_logps).mean().detach()
            kl = self.accelerator.gather_for_metrics(kl).mean().clamp(min=0)
        else:
            kl = torch.zeros(1, device=chosen_logps.device)

        if chosen_logps.shape[0] != 0 or ref_chosen_logps.shape[0] != 0:
            chosen_logratios = chosen_logps - ref_chosen_logps
            if self.loss_type == "kto":
                chosen_losses = 1 - F.sigmoid(self.beta * (chosen_logratios - kl))
            elif self.loss_type == "apo_zero_unpaired":
                chosen_losses = 1 - F.sigmoid(self.beta * chosen_logratios)
            else:
                raise ValueError(f"Unsupported KTO loss_type: {self.loss_type!r}")
            chosen_rewards = self.beta * chosen_logratios.detach()
        else:
            chosen_losses = torch.empty(0, device=device, dtype=torch.float32)
            chosen_rewards = torch.empty(0, device=device, dtype=torch.float32)

        if rejected_logps.shape[0] != 0 or ref_rejected_logps.shape[0] != 0:
            rejected_logratios = rejected_logps - ref_rejected_logps
            if self.loss_type == "kto":
                rejected_losses = 1 - F.sigmoid(self.beta * (kl - rejected_logratios))
            elif self.loss_type == "apo_zero_unpaired":
                rejected_losses = F.sigmoid(self.beta * rejected_logratios)
            else:
                raise ValueError(f"Unsupported KTO loss_type: {self.loss_type!r}")
            rejected_rewards = self.beta * rejected_logratios.detach()
        else:
            rejected_losses = torch.empty(0, device=device, dtype=torch.float32)
            rejected_rewards = torch.empty(0, device=device, dtype=torch.float32)

        losses = torch.cat((self.desirable_weight * chosen_losses, self.undesirable_weight * rejected_losses), 0)
        self._metrics[mode]["kl"].append(kl.item())

        mask = batch["completion_mask"][:, 1:]
        entropy_sum = self.accelerator.gather_for_metrics((per_token_entropy * mask).sum()).sum()
        total_tokens = self.accelerator.gather_for_metrics(mask.sum()).sum()
        entropy = (entropy_sum / total_tokens).item() if total_tokens > 0 else 0.0
        self._metrics[mode]["entropy"].append(entropy)

        if mode == "train":
            num_tokens_in_batch = self.accelerator.gather_for_metrics(batch["attention_mask"].sum()).sum().item()
            self._total_train_tokens += num_tokens_in_batch // self._tp_size
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

        all_num_chosen = self.accelerator.gather_for_metrics(num_chosen).sum().item()
        all_num_rejected = self.accelerator.gather_for_metrics(num_rejected).sum().item()
        if all_num_chosen > 0:
            self._metrics[mode]["rewards/chosen"].append(
                self.accelerator.gather_for_metrics(chosen_rewards.nansum()).nansum().item() / all_num_chosen
            )
            self._metrics[mode]["logps/chosen"].append(
                self.accelerator.gather_for_metrics(chosen_logps.nansum()).nansum().item() / all_num_chosen
            )
        if all_num_rejected > 0:
            self._metrics[mode]["rewards/rejected"].append(
                self.accelerator.gather_for_metrics(rejected_rewards.nansum()).nansum().item() / all_num_rejected
            )
            self._metrics[mode]["logps/rejected"].append(
                self.accelerator.gather_for_metrics(rejected_logps.nansum()).nansum().item() / all_num_rejected
            )
        if all_num_chosen > 0 and all_num_rejected > 0:
            self._metrics[mode]["rewards/margins"].append(
                self._metrics[mode]["rewards/chosen"][-1] - self._metrics[mode]["rewards/rejected"][-1]
            )

        return losses.nanmean()
