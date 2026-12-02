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
"""Distributed DPO trainer: EP, TP and PP; CP unsupported (the Bradley-Terry loss needs full-sequence sums). Under
EP/TP the reference is not parallelized: use PEFT/LoRA or ``precompute_ref_log_probs``. PP is precompute-only and
interleaves the concat into pairs."""

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import IterableDataset
from trl import DPOTrainer
from trl.data_utils import is_conversational

from halo.data.completion_spans import completion_labels
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, resolve_map_num_proc
from halo.data.pipeline.preferences import tokenize_preference_row
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.kernels import sm90_ptx_norms_and_loss as _g4
from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, sequence_logprobs
from halo.model_loading.model_preparation import find_generation_config, resolve_build_config
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.dtensor import materialize_dtensor
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
from halo.trainers.parallelism.pipeline_loss_adapter import (
    PipelineLossAdapter,
    interleave_halves,
    interleave_pairs,
    pair_count_normalizer,
    split_pairs,
    valid_pairs,
)
from halo.trainers.parallelism.pipeline_rules import (
    reject_missing_precomputed_reference,
    reject_positional_model_or_args,
    reject_pp_compute_metrics,
    reject_pp_ref_model,
)
from halo.trainers.preference.preference_rules import reject_dpo_pp_objective
from halo.trainers.preference.trl_preference import TRLPreferenceMixin
from halo.trainers.trl_dataset_prep import TRLDatasetPrepMixin

# The preference tokenizer's columns, renamed to the ones TRL's DPO collator reads.
_TRL_TOKEN_COLUMNS = {
    "prompt_input_ids": "prompt_ids",
    "chosen_input_ids": "chosen_ids",
    "rejected_input_ids": "rejected_ids",
}


def _ipo_pair_loss(
    beta: float, chosen_scores: torch.Tensor, rejected_scores: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """IPO normalizes by the unshifted completion-token count, matching TRL's ``completion_mask.sum(dim=1)``."""
    counts = (labels != LABEL_IGNORE_INDEX).sum(dim=-1).clamp(min=1).float()
    chosen_counts, rejected_counts = split_pairs(counts)
    ipo_delta = chosen_scores / chosen_counts - rejected_scores / rejected_counts
    return (ipo_delta - 1 / (2 * beta)) ** 2


# ``(beta, chosen_scores, rejected_scores, labels) -> per-pair loss``, shared by the PP gate and the
# last-stage loss so the two cannot drift apart; score-only types drop the labels.
_PP_PAIR_LOSSES: dict[str, Callable[[float, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "sigmoid": lambda beta, chosen, rejected, labels: -F.logsigmoid(beta * (chosen - rejected)),
    "hinge": lambda beta, chosen, rejected, labels: torch.relu(1 - beta * (chosen - rejected)),
    "ipo": _ipo_pair_loss,
}


def _prompt_leaves_room(row: dict, max_length: int) -> bool:
    return len(row["prompt_ids"]) < max_length


def _resolve_turn_end_configs(model, args) -> tuple:
    """The policy's model and generation configs; for a model id, read from the checkpoint TRL's constructor loads."""
    if not isinstance(model, str):
        return getattr(model, "config", None), getattr(model, "generation_config", None)
    init_kwargs = getattr(args, "model_init_kwargs", None) or {}
    revision = init_kwargs.get("revision")
    trust_remote_code = init_kwargs.get("trust_remote_code", getattr(args, "trust_remote_code", False))
    return (
        resolve_build_config(model, revision=revision, trust_remote_code=trust_remote_code),
        find_generation_config(model, revision=revision),
    )


class DistributedDPOTrainer(
    HiddenStateForwardMixin, TRLPreferenceMixin, DistributedTrainerMixin, TRLDatasetPrepMixin, DPOTrainer
):
    _tag_names = ["trl", "dpo"]

    PP_REFUSAL = None
    # TRL concatenates chosen ⧺ rejected into one forward, so every MoE layer sees twice the rows.
    FORWARD_ROWS_PER_EXAMPLE = 2
    REFERENCE_COLUMNS = ("ref_chosen_logps", "ref_rejected_logps")
    LIGER_DISABLE_REASON = (
        "Disabling TRL's use_liger_kernel for DPO: TRL's chunked DPO log-prob path refuses the router "
        "aux loss and skips the family's head transform. Liger kernels are still applied at the model "
        "level by load_distributed_model."
    )

    def __init__(self, *args, **kwargs):
        # TRL tokenizes inside its constructor, before ``self.model`` exists, and the model config is where Gemma 4
        # lists the ``<turn|>`` that closes its turns.
        self._turn_end_configs = _resolve_turn_end_configs(
            get_ctor_arg(args, kwargs, "model", self.CTOR_POSITIONS),
            get_ctor_config(args, kwargs, self.CTOR_POSITIONS),
        )
        super().__init__(*args, **kwargs)

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        """Templated string rows tokenize as SMPO's do, each completion closed by the turn's own terminator: TRL's
        string path appends ``eos_token`` to any completion whose text does not end with it, a second terminator after
        ``<|im_end|>\\n`` or Gemma 4's ``<turn|>\\n``. Message rows keep TRL's path, and a split already holding the id
        columns, which ``evaluate(eval_dataset=...)`` hands back, is returned as it is."""
        first_row = next(iter(dataset))
        if set(_TRL_TOKEN_COLUMNS.values()).issubset(first_row):
            return dataset
        if is_conversational(first_row):
            return super()._prepare_dataset(dataset, processing_class, args, dataset_name)
        if "prompt" not in first_row:
            raise ValueError(
                f"DPO dataset '{dataset_name}' holds text rows without a 'prompt' column, so the completions cannot "
                "be split off. Pass message rows, or text rows with an explicit 'prompt'."
            )
        tokenizer = resolve_tokenizer(processing_class)
        # The collator cuts each sequence to ``max_length``, so no budget applies here.
        tokenize_kwargs = {
            "processing_class": tokenizer,
            "max_prompt_length": None,
            "max_completion_length": None,
            "truncation_mode": args.truncation_mode,
            "eos_token_ids": resolve_eos_token_ids(tokenizer, *self._turn_end_configs),
        }
        # As TRL drops them: under ``keep_start`` such a prompt leaves the collator no completion token to train.
        drops_full_prompts = args.max_length is not None and args.truncation_mode == "keep_start"
        if isinstance(dataset, IterableDataset):
            # Lazy, as TRL maps an iterable split: no rank waits on another for it.
            dataset = dataset.map(tokenize_preference_row, fn_kwargs=tokenize_kwargs).rename_columns(
                _TRL_TOKEN_COLUMNS
            )
            if not drops_full_prompts:
                return dataset
            return dataset.filter(_prompt_leaves_room, fn_kwargs={"max_length": args.max_length})
        num_proc = resolve_map_num_proc(args.dataset_num_proc)
        dataset = coordinated_map(
            dataset,
            tokenize_preference_row,
            num_proc=num_proc,
            desc=f"Tokenizing {dataset_name} dataset",
            fn_kwargs=tokenize_kwargs,
        ).rename_columns(_TRL_TOKEN_COLUMNS)
        if not drops_full_prompts:
            return dataset
        before = len(dataset)
        dataset = coordinated_filter(
            dataset,
            _prompt_leaves_room,
            desc=f"Dropping fully truncated {dataset_name} rows",
            num_proc=num_proc,
            fn_kwargs={"max_length": args.max_length},
        )
        report_rejected_rows(
            before,
            len(dataset),
            f"the {dataset_name} split's keep_start cut (a prompt filling max_length={args.max_length})",
        )
        return dataset

    def _reject_unsupported_pp_options(self, kwargs: dict) -> None:
        """Ctor parameters are read from ``kwargs`` only, since a positional argument would rebind TRL's ``model``
        slot."""
        reject_positional_model_or_args(kwargs)
        training_args = kwargs["args"]
        reject_pp_ref_model(kwargs.get("ref_model"), "ref_chosen_logps/ref_rejected_logps dataset columns")
        reject_missing_precomputed_reference(
            "DPO",
            training_args,
            kwargs.get("train_dataset"),
            kwargs.get("eval_dataset"),
            self.REFERENCE_COLUMNS,
        )
        reject_pp_compute_metrics(
            kwargs.get("compute_metrics"),
            (
                "TRL's DPO "
                "prediction_step hands metrics the RAW logits plane of the [chosen ⧺ rejected] "
                "concat (outputs.logits, paired with input_ids), and a pipeline cannot serve that "
                "convention. Its rows are interleaved [c0, r0, c1, r1, ...] so the concat's halves "
                "are not where a metric expects them; re-chunking them back would mis-slice a "
                "partial eval batch (the trailing inert rows are trimmed off the interleaved axis, "
                "which in concat order cuts into the chosen half); and the plane itself — "
                "[rows, max_length, vocab] — would be broadcast from the last stage to every rank "
                "in the chain. Any smaller tensor would be a different prediction than the non-PP "
                "path's. Evaluate on eval_loss alone, or compute the metric in a non-PP run."
            ),
        )
        reject_dpo_pp_objective(training_args, supported=_PP_PAIR_LOSSES)

    def _reference_settings(self) -> dict:
        """The collator's truncation and ``ld_alpha``'s reshaping of the summed reference log-probs."""
        return {
            "max_length": self.args.max_length,
            "truncation_mode": self.args.truncation_mode,
            "ld_alpha": self.ld_alpha,
        }

    def _pp_loss_adapter(self) -> PipelineLossAdapter:
        """``completion_mask`` rides ``pad_spec`` for full-length tensors; reference log-probs ship interleaved to stay
        row-aligned. ``pin_runner_columns=False`` because DPO's columns feed TRL's preference collator, which needs
        TRL's own signature set."""
        return PipelineLossAdapter(
            token_loss_fn=self._pp_dpo_token_loss,
            batch_transform=self._pp_dpo_batch_transform,
            normalizer=pair_count_normalizer,
            extra_target_keys=("ref_logps",),
            pad_spec={"completion_mask": 0},
            eval_normalizer=pair_count_normalizer,
            pin_runner_columns=False,
        )

    def _pp_dpo_batch_transform(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """``tensor_split`` of the concat would compare unrelated examples. Labels are the completion token ids at the
        positions TRL's ``shift_completion_mask`` scores."""
        input_ids = interleave_halves(batch["input_ids"])
        attention_mask = interleave_halves(batch["attention_mask"])
        completion_mask = interleave_halves(batch["completion_mask"])
        labels = completion_labels(input_ids, completion_mask)
        ref_logps = interleave_pairs(batch["ref_chosen_logps"].float(), batch["ref_rejected_logps"].float())
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "ref_logps": ref_logps,
        }

    def _pp_dpo_token_loss(self, logits: torch.Tensor, target: dict[str, torch.Tensor]) -> torch.Tensor:
        """Summed per-pair DPO losses over one interleaved microbatch; reproduces TRL's ``_compute_loss`` for the
        subset ``_reject_unsupported_pp_options`` gates on."""
        labels = target["labels"]
        seq_logps = sequence_logprobs(logits, labels)
        chosen_logps, rejected_logps = split_pairs(seq_logps)
        ref_chosen_logps, ref_rejected_logps = split_pairs(target["ref_logps"].float())
        chosen_scores = chosen_logps - ref_chosen_logps
        rejected_scores = rejected_logps - ref_rejected_logps
        pair_valid = valid_pairs(labels)

        loss = seq_logps.new_zeros(())
        for loss_type, loss_weight in zip(self.loss_types, self.loss_weights, strict=True):
            per_pair = _PP_PAIR_LOSSES[loss_type](self.beta, chosen_scores, rejected_scores, labels)
            loss = loss + (per_pair * pair_valid).sum() * loss_weight
        return loss

    def _can_use_sm90_ptx_dpo(self, model, inputs, return_outputs: bool = False) -> bool:
        if (
            return_outputs
            or getattr(self, "use_liger_kernel", False)
            or getattr(self, "use_weighting", False)
            or getattr(self, "aux_loss_enabled", False)
            or any(k in inputs for k in ("pixel_values", "input_features"))
        ):
            return False
        ids = inputs.get("input_ids")
        if (
            not isinstance(ids, torch.Tensor)
            or not ids.is_cuda
            or torch.cuda.get_device_capability(ids.device)[0] != 9
            or _g4.get_core_ptx_ext() is None
        ):
            return False
        models_to_check = [model]
        if getattr(self, "ref_model", None) is not None and not getattr(self, "precompute_ref_logps", False):
            models_to_check.append(self.ref_model)
        for m in models_to_check:
            unw = self.accelerator.unwrap_model(m)
            base = base_transformers_model(unw)
            head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
            if (
                type(head) is not nn.Linear
                or head.bias is not None
                or head.weight.requires_grad
                or head.weight.dtype not in (torch.bfloat16, torch.float32)
                or hidden_state_backbone(base) is None
                or any(getattr(sub, "base_layer", None) is head for sub in unw.modules())
            ):
                return False
            tr = self._head_transform(unw)
            if tr.logit_scale is not None or tr.vocab_size is not None:
                return False
        return True

    def _get_per_token_logps_and_entropies(self, model, model_kwargs, input_ids, completion_mask):
        """Hopper active-token softcapped PTX DPO log-probs: skips prompt/pad tokens and never materializes [2B,L,V]."""
        bump_forward_generation()
        unw = self.accelerator.unwrap_model(model)
        base = base_transformers_model(unw)
        backbone = hidden_state_backbone(base)
        head = base.get_output_embeddings()
        tr = self._head_transform(unw)
        shift_labels = input_ids[..., 1:]
        shift_mask = completion_mask[..., 1:].bool()
        masked_targets = torch.where(shift_mask, shift_labels.to(torch.long), LABEL_IGNORE_INDEX)
        act_h = _g4.launch_async_active_labels(None, masked_targets, int(head.weight.shape[0]))
        with self.accelerator.autocast():
            outputs = backbone(**model_kwargs)
        hidden = outputs.last_hidden_state[:, :-1]
        w = materialize_dtensor(head.weight)
        if hidden.dtype == torch.bfloat16 and w.dtype != torch.bfloat16 and not w.requires_grad:
            w = w.to(torch.bfloat16)
        active_idx = _g4.finish_async_active_labels(act_h)
        if active_idx is not None:
            if active_idx.numel() == 0:
                per_token_logps = hidden[..., 0].float() * 0.0
            else:
                h_act = hidden.reshape(-1, hidden.shape[-1]).index_select(0, active_idx)
                y_act = masked_targets.reshape(-1).index_select(0, active_idx)
                lp_act, _ = chunked_head_logprobs(h_act, w, y_act, None, 1.0, softcap=tr.softcap)
                per_token_logps = (
                    torch.zeros(shift_mask.numel(), device=hidden.device, dtype=torch.float32)
                    .index_copy(0, active_idx, lp_act)
                    .view_as(shift_labels)
                )
        else:
            lp_flat, _ = chunked_head_logprobs(
                hidden.reshape(-1, hidden.shape[-1]), w, masked_targets.reshape(-1), None, 1.0, softcap=tr.softcap
            )
            per_token_logps = lp_flat.view_as(shift_labels)
        return per_token_logps, torch.zeros_like(per_token_logps), outputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self._can_use_sm90_ptx_dpo(model, inputs, return_outputs):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        self._forward_redirection = self._chunked_forward_redirection
        self.use_liger_kernel = True
        try:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        finally:
            self.use_liger_kernel = False

    def compute_ref_log_probs(self, model, inputs):
        if not self._can_use_sm90_ptx_dpo(model, inputs, return_outputs=False):
            return super().compute_ref_log_probs(model, inputs)
        self._forward_redirection = self._chunked_forward_redirection
        self.use_liger_kernel = True
        try:
            return super().compute_ref_log_probs(model, inputs)
        finally:
            self.use_liger_kernel = False
