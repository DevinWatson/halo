#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Dataset generator for SiliconBit-Bench (ft-gpt-oss).

Generates 100% original pure-binary systems synthesis tasks across:
  - 4 ID binary families (train + id_bit eval):
      1. packed_wire_header_codec
      2. branchless_bitmask_transform
      3. twos_complement_qformat_saturating_alu
      4. crc_hamming_frame_codec
  - 2 held-out OOD binary families (ood_bit eval only):
      5. leb128_zigzag_stream_transcoder
      6. endian_bitstream_state_machine
  - 40 general coding/math anchors (general_anchor eval only)

Default sizes:
  - Train: 560 prompts (140 per ID family)
  - Eval:  240 held-out items (120 id_bit, 80 ood_bit, 40 general_anchor)

Every item carries 32 deterministic edge-case bit vectors. Reference witness
solutions are verified 32/32 through the hardened `verifier.py` subprocess at
generation time and stripped before writing to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.ft_gpt_oss.verifier import verify_batch  # noqa: E402

NUM_VECTORS = 32

SYSTEM_PROMPT_TRAIN = (
    "You are an expert low-level binary systems engineer. "
    "Implement the exact Python 3 function specified by the user. "
    "Use only Python built-ins and standard safe modules (math, collections, itertools, functools, heapq, bisect, typing). "
    "Output ONLY a single fenced ```python``` code block containing the complete self-contained function definition."
)

SYSTEM_PROMPT_EVAL = (
    "Act as a firmware bit-level codec developer. "
    "Write one standalone Python3 routine matching the exact binary contract below, "
    "relying solely on core builtins plus allowed standard helpers. "
    "Reply exclusively with a markdown python block holding your routine."
)


def _make_prompt(user_text: str, split: str = "train") -> list[dict[str, str]]:
    sys_msg = SYSTEM_PROMPT_TRAIN if split == "train" else SYSTEM_PROMPT_EVAL
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_text},
    ]


def _bit_reverse(val: int, width: int) -> int:
    out = 0
    for _ in range(width):
        out = (out << 1) | (val & 1)
        val >>= 1
    return out


def _rotl(val: int, shift: int, width: int) -> int:
    mask = (1 << width) - 1
    shift %= width
    val &= mask
    return ((val << shift) | (val >> (width - shift))) & mask


def _rotr(val: int, shift: int, width: int) -> int:
    mask = (1 << width) - 1
    shift %= width
    val &= mask
    return ((val >> shift) | (val << (width - shift))) & mask


def _sign_extend(val: int, width: int) -> int:
    mask = (1 << width) - 1
    val &= mask
    sign = 1 << (width - 1)
    return val - (1 << width) if (val & sign) else val


def _alt_pattern(width: int, start_one: bool) -> int:
    pat = 0xAAAAAAAAAAAAAAAA if start_one else 0x5555555555555555
    return pat & ((1 << width) - 1)


def _edge_uint_vectors(width: int, rng: random.Random, count: int = NUM_VECTORS) -> list[int]:
    max_u = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    seeds = [
        0,
        1,
        2,
        max_u,
        max_u - 1,
        sign_bit,
        sign_bit - 1,
        sign_bit + 1,
        _alt_pattern(width, False),
        _alt_pattern(width, True),
        (1 << (width // 2)) - 1,
        1 << (width // 2),
        0xFF & max_u,
        (0x80 << max(0, width - 8)) & max_u,
    ]
    out: list[int] = []
    seen: set[int] = set()
    for v in seeds:
        if v not in seen and len(out) < count:
            seen.add(v)
            out.append(v)
    while len(out) < count:
        v = rng.getrandbits(width)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out[:count]


# ---------------------------------------------------------------------------
# ID Family 1: packed_wire_header_codec
# ---------------------------------------------------------------------------
def _gen_packed_wire_header_codec(idx: int, rng: random.Random, split: str) -> dict[str, Any]:
    variant = idx % 3
    width = rng.choice([32, 48, 64])
    mask_w = (1 << width) - 1
    scramble = rng.getrandbits(width) if rng.random() < 0.7 else 0

    # Partition bits into 4 payload fields + 1 check field (either 1-bit parity or 4-bit xor-nibble)
    check_mode = rng.choice(["even_parity", "odd_parity", "xor_nibble"])
    check_bits = 4 if check_mode == "xor_nibble" else 1
    avail = width - check_bits

    # Allocate 4 field widths summing to avail
    w0 = rng.randint(4, min(8, avail - 12))  # version / tag (unsigned)
    w1 = rng.randint(5, min(12, avail - w0 - 8))  # signed delta / offset
    w2 = rng.randint(5, min(12, avail - w0 - w1 - 4))  # unsigned flags / seq
    w3 = avail - w0 - w1 - w2  # signed or unsigned payload
    f3_signed = rng.choice([True, False])
    fields = [
        {"name": "version", "offset": 0, "width": w0, "signed": False},
        {"name": "delta", "offset": w0, "width": w1, "signed": True},
        {"name": "flags", "offset": w0 + w1, "width": w2, "signed": False},
        {"name": "payload", "offset": w0 + w1 + w2, "width": w3, "signed": f3_signed},
    ]
    check_offset = avail
    data_mask = (1 << avail) - 1

    def compute_check(data_bits: int) -> int:
        data_bits &= data_mask
        if check_mode == "even_parity":
            return data_bits.bit_count() & 1
        if check_mode == "odd_parity":
            return (data_bits.bit_count() & 1) ^ 1
        # xor_nibble: XOR all 4-bit nibbles of data_bits
        acc = 0
        rem = data_bits
        while rem:
            acc ^= rem & 0xF
            rem >>= 4
        return acc & 0xF

    is_eval = split != "train"
    if variant == 0:
        fn_name = "unpack_frame_hdr" if is_eval else "decode_wire_header"
        expected_ver = rng.randint(1, (1 << min(w0, 4)) - 1)
        forbidden_mask = rng.randint(1, (1 << min(w2, 6)) - 1)

        def ref_fn(word: int) -> dict[str, int]:
            w = (word & mask_w) ^ scramble
            data_bits = w & data_mask
            got_chk = (w >> check_offset) & ((1 << check_bits) - 1)
            exp_chk = compute_check(data_bits)
            out: dict[str, int] = {}
            for f in fields:
                raw_v = (data_bits >> f["offset"]) & ((1 << f["width"]) - 1)
                out[f["name"]] = _sign_extend(raw_v, f["width"]) if f["signed"] else raw_v
            is_valid = int(
                got_chk == exp_chk
                and out["version"] == expected_ver
                and (out["flags"] & forbidden_mask) == 0
            )
            out["valid"] = is_valid
            return out

        # Build 32 vectors: mix of valid constructed headers + edge/corrupted words
        vectors: list[int] = []
        base_edges = _edge_uint_vectors(width, rng, 16)
        vectors.extend(base_edges)
        for k in range(16):
            ver = expected_ver if k < 12 else rng.getrandbits(w0)
            delta_u = rng.getrandbits(w1) if k not in (0, 1, 2) else [0, 1 << (w1 - 1), (1 << w1) - 1][k]
            flg = (rng.getrandbits(w2) & ~forbidden_mask) if k < 10 else rng.getrandbits(w2)
            pay = rng.getrandbits(w3) if k not in (3, 4) else [0, (1 << w3) - 1][k - 3]
            db = (
                (ver & ((1 << w0) - 1))
                | ((delta_u & ((1 << w1) - 1)) << fields[1]["offset"])
                | ((flg & ((1 << w2) - 1)) << fields[2]["offset"])
                | ((pay & ((1 << w3) - 1)) << fields[3]["offset"])
            )
            chk = compute_check(db)
            if k in (14, 15):
                chk ^= 1
            word = ((db | (chk << check_offset)) ^ scramble) & mask_w
            vectors.append(word)

        tests = [{"args": [w], "expected": ref_fn(w)} for w in vectors[:NUM_VECTORS]]
        chk_desc = (
            "1-bit even parity (equal to `bin(data_bits).count('1') & 1`)"
            if check_mode == "even_parity"
            else "1-bit odd parity (equal to `(bin(data_bits).count('1') & 1) ^ 1`)"
            if check_mode == "odd_parity"
            else "4-bit nibble-XOR checksum (XOR of all 4-bit chunks `(data_bits >> (4*k)) & 0xF`)"
        )
        field_lines = "\n".join(
            f"  - `{f['name']}`: bits `[{f['offset']}, {f['offset'] + f['width'] - 1}]` "
            f"(width {f['width']}, {'signed two-s complement' if f['signed'] else 'unsigned'})"
            for f in fields
        )
        if is_eval:
            chk_tag = (
                "even_popcount_mod2"
                if check_mode == "even_parity"
                else "odd_popcount_mod2"
                if check_mode == "odd_parity"
                else "nibble_xor4"
            )
            tbl = "\n".join(
                f"  {f['name']} := slice(lo={f['offset']}, len={f['width']}, kind={'i' if f['signed'] else 'u'}{f['width']})"
                for f in fields
            )
            prompt = (
                f"Target signature: `def {fn_name}(raw_frame: int) -> dict[str, int]`\n"
                f"Register width: {width}b; descramble key: `0x{scramble:X}`; payload mask: `0x{data_mask:X}` ({avail}b).\n"
                f"Procedure:\n"
                f"* `u = (raw_frame & 0x{mask_w:X}) ^ 0x{scramble:X}`\n"
                f"* `body = u & 0x{data_mask:X}`; `tag = (u >> {check_offset}) & 0x{(1 << check_bits) - 1:X}`\n"
                f"* Unpack fields from `body` (iN = 2s-complement sign-extended, uN = unsigned):\n{tbl}\n"
                f"* Checksum rule `{chk_tag}` over `body` (`even_popcount_mod2`: popcount%2; `odd_popcount_mod2`: (popcount%2)^1; `nibble_xor4`: XOR of all 4b chunks).\n"
                f"* `valid = 1` iff `tag == calc_chk`, `version == {expected_ver}`, and `(flags & 0x{forbidden_mask:X}) == 0`; else `0`.\n"
                f"Return dict with keys `version`, `delta`, `flags`, `payload`, `valid` (all int)."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(word: int) -> dict[str, int]` for a {width}-bit packed wire header.\n\n"
                f"Specification:\n"
                f"1. Mask `word` to {width} bits (`word & 0x{mask_w:X}`) and XOR with scramble mask `0x{scramble:X}` to obtain `unscrambled`.\n"
                f"2. Let `data_bits = unscrambled & 0x{data_mask:X}` (the lower {avail} bits) and "
                f"`check_field = (unscrambled >> {check_offset}) & 0x{(1 << check_bits) - 1:X}`.\n"
                f"3. Extract the following fields from `data_bits` (bit 0 is LSB):\n{field_lines}\n"
                f"4. Expected check value over `data_bits` is {chk_desc}.\n"
                f"5. Set `valid = 1` if and only if ALL three hold: "
                f"`check_field == expected_check`, `version == {expected_ver}`, and `(flags & 0x{forbidden_mask:X}) == 0`; otherwise `valid = 0`.\n"
                f"6. Return `{{'version': ..., 'delta': ..., 'flags': ..., 'payload': ..., 'valid': ...}}` with exact Python `int` values."
            )
        chk_code = (
            "    exp_chk = data_bits.bit_count() & 1\n"
            if check_mode == "even_parity"
            else "    exp_chk = (data_bits.bit_count() & 1) ^ 1\n"
            if check_mode == "odd_parity"
            else "    exp_chk = 0\n    rem = data_bits\n    while rem:\n        exp_chk ^= rem & 0xF\n        rem >>= 4\n"
        )
        witness = (
            f"def {fn_name}(word: int) -> dict[str, int]:\n"
            f"    w = (word & 0x{mask_w:X}) ^ 0x{scramble:X}\n"
            f"    data_bits = w & 0x{data_mask:X}\n"
            f"    got_chk = (w >> {check_offset}) & 0x{(1 << check_bits) - 1:X}\n"
            f"{chk_code}"
            f"    def sext(v: int, bits: int) -> int:\n"
            f"        sign = 1 << (bits - 1)\n"
            f"        return v - (1 << bits) if (v & sign) else v\n"
            f"    version = (data_bits >> {fields[0]['offset']}) & 0x{(1 << w0) - 1:X}\n"
            f"    delta = sext((data_bits >> {fields[1]['offset']}) & 0x{(1 << w1) - 1:X}, {w1})\n"
            f"    flags = (data_bits >> {fields[2]['offset']}) & 0x{(1 << w2) - 1:X}\n"
            f"    raw_p = (data_bits >> {fields[3]['offset']}) & 0x{(1 << w3) - 1:X}\n"
            f"    payload = {'sext(raw_p, ' + str(w3) + ')' if f3_signed else 'raw_p'}\n"
            f"    valid = 1 if (got_chk == exp_chk and version == {expected_ver} and (flags & 0x{forbidden_mask:X}) == 0) else 0\n"
            f"    return {{'version': version, 'delta': delta, 'flags': flags, 'payload': payload, 'valid': valid}}\n"
        )
    elif variant == 1:
        fn_name = "pack_frame_hdr" if is_eval else "encode_wire_header"

        def clamp_field(val: int, bw: int, is_signed: bool) -> int:
            if is_signed:
                lo, hi = -(1 << (bw - 1)), (1 << (bw - 1)) - 1
                v = max(lo, min(hi, val))
                return v & ((1 << bw) - 1)
            return max(0, min((1 << bw) - 1, val))

        def ref_fn_enc(vals: list[int]) -> int:
            db = 0
            for val, f in zip(vals, fields, strict=True):
                u = clamp_field(val, f["width"], f["signed"])
                db |= u << f["offset"]
            chk = compute_check(db)
            return ((db | (chk << check_offset)) ^ scramble) & mask_w

        vec_args: list[list[int]] = [
            [0, 0, 0, 0],
            [(1 << w0) - 1, (1 << (w1 - 1)) - 1, (1 << w2) - 1, (1 << (w3 - 1)) - 1 if f3_signed else (1 << w3) - 1],
            [0, -(1 << (w1 - 1)), 0, -(1 << (w3 - 1)) if f3_signed else 0],
            [-5, -(1 << w1), -1, -(1 << w3)],  # underflow clamping
            [1 << (w0 + 2), 1 << (w1 + 2), 1 << (w2 + 2), 1 << (w3 + 2)],  # overflow clamping
            [1, -1, 1, -1],
        ]
        while len(vec_args) < NUM_VECTORS:
            v0 = rng.randint(-4, (1 << w0) + 4)
            v1 = rng.randint(-(1 << w1), (1 << w1))
            v2 = rng.randint(-4, (1 << w2) + 4)
            v3 = rng.randint(-(1 << w3), (1 << w3)) if f3_signed else rng.randint(-4, (1 << w3) + 4)
            vec_args.append([v0, v1, v2, v3])
        tests = [{"args": [a], "expected": ref_fn_enc(a)} for a in vec_args[:NUM_VECTORS]]
        chk_desc = (
            "1-bit even parity (`data_bits.bit_count() & 1`)"
            if check_mode == "even_parity"
            else "1-bit odd parity (`(data_bits.bit_count() & 1) ^ 1`)"
            if check_mode == "odd_parity"
            else "4-bit nibble-XOR checksum (XOR of all 4-bit chunks of `data_bits`)"
        )
        field_lines = "\n".join(
            f"  - `fields[{i}]` (`{f['name']}`): bits `[{f['offset']}, {f['offset'] + f['width'] - 1}]`, "
            f"width {f['width']}, {'signed two-s complement, clamped to [' + str(-(1 << (f['width'] - 1))) + ', ' + str((1 << (f['width'] - 1)) - 1) + ']' if f['signed'] else 'unsigned, clamped to [0, ' + str((1 << f['width']) - 1) + ']'}"
            for i, f in enumerate(fields)
        )
        if is_eval:
            chk_tag = (
                "even_popcount_mod2"
                if check_mode == "even_parity"
                else "odd_popcount_mod2"
                if check_mode == "odd_parity"
                else "nibble_xor4"
            )
            tbl = "\n".join(
                f"  item[{i}] -> offset={f['offset']}, len={f['width']}, "
                f"clamp=[{-(1 << (f['width'] - 1)) if f['signed'] else 0}, {(1 << (f['width'] - 1)) - 1 if f['signed'] else (1 << f['width']) - 1}], "
                f"signed={f['signed']}"
                for i, f in enumerate(fields)
            )
            prompt = (
                f"Target signature: `def {fn_name}(regs: list[int]) -> int`\n"
                f"Task: serialize 4 registers into a {width}b scrambled frame word.\n"
                f"Bitfield map (LSB=0):\n{tbl}\n"
                f"Checksum: attach `{chk_tag}` ({check_bits}b) of the assembled {avail}b body at bit {check_offset} "
                f"(`even_popcount_mod2`: popcount%2; `odd_popcount_mod2`: (popcount%2)^1; `nibble_xor4`: XOR of 4b nibbles).\n"
                f"Finalize: `((body | (chk << {check_offset})) ^ 0x{scramble:X}) & 0x{mask_w:X}`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(fields: list[int]) -> int` that packs 4 integer fields into a {width}-bit wire header.\n\n"
                f"Specification:\n"
                f"1. Clamp each input field to its valid range, convert signed fields to two's-complement bit patterns of their width, "
                f"and pack them into `data_bits` (bit 0 is LSB):\n{field_lines}\n"
                f"2. Compute `check_field` over `data_bits` using {chk_desc}, and place it at bit offset {check_offset} (width {check_bits}).\n"
                f"3. XOR the combined {width}-bit word with scramble mask `0x{scramble:X}` and return the resulting {width}-bit unsigned `int`."
            )
        chk_code = (
            "    chk = db.bit_count() & 1\n"
            if check_mode == "even_parity"
            else "    chk = (db.bit_count() & 1) ^ 1\n"
            if check_mode == "odd_parity"
            else "    chk = 0\n    rem = db\n    while rem:\n        chk ^= rem & 0xF\n        rem >>= 4\n"
        )
        witness = (
            f"def {fn_name}(fields: list[int]) -> int:\n"
            f"    specs = {[(f['offset'], f['width'], f['signed']) for f in fields]!r}\n"
            f"    db = 0\n"
            f"    for val, (off, bw, is_s) in zip(fields, specs):\n"
            f"        if is_s:\n"
            f"            lo, hi = -(1 << (bw - 1)), (1 << (bw - 1)) - 1\n"
            f"            u = max(lo, min(hi, val)) & ((1 << bw) - 1)\n"
            f"        else:\n"
            f"            u = max(0, min((1 << bw) - 1, val))\n"
            f"        db |= u << off\n"
            f"{chk_code}"
            f"    return ((db | (chk << {check_offset})) ^ 0x{scramble:X}) & 0x{mask_w:X}\n"
        )
    else:
        fn_name = "patch_frame_hdr" if is_eval else "transcode_wire_header"
        seq_step = rng.randint(1, 5)

        def ref_fn_trans(word: int, delta_adj: int) -> int:
            w = (word & mask_w) ^ scramble
            db = w & data_mask
            # Update delta (signed, saturating) and flags (unsigned wrapping + seq_step)
            raw_d = (db >> fields[1]["offset"]) & ((1 << w1) - 1)
            d_s = _sign_extend(raw_d, w1) + delta_adj
            lo_d, hi_d = -(1 << (w1 - 1)), (1 << (w1 - 1)) - 1
            d_clamped = max(lo_d, min(hi_d, d_s)) & ((1 << w1) - 1)

            raw_f = (db >> fields[2]["offset"]) & ((1 << w2) - 1)
            new_f = (raw_f + seq_step) & ((1 << w2) - 1)

            clear_mask = ~((((1 << w1) - 1) << fields[1]["offset"]) | (((1 << w2) - 1) << fields[2]["offset"]))
            new_db = (db & clear_mask) | (d_clamped << fields[1]["offset"]) | (new_f << fields[2]["offset"])
            new_db &= data_mask
            chk = compute_check(new_db)
            return ((new_db | (chk << check_offset)) ^ scramble) & mask_w

        edge_words = _edge_uint_vectors(width, rng, NUM_VECTORS)
        adjs = [0, 1, -1, 1 << (w1 - 1), -(1 << (w1 - 1)), (1 << w1), -(1 << w1)] + [
            rng.randint(-(1 << w1), 1 << w1) for _ in range(NUM_VECTORS - 7)
        ]
        tests = [{"args": [w, a], "expected": ref_fn_trans(w, a)} for w, a in zip(edge_words, adjs, strict=True)]
        chk_desc = (
            "1-bit even parity (`new_data.bit_count() & 1`)"
            if check_mode == "even_parity"
            else "1-bit odd parity (`(new_data.bit_count() & 1) ^ 1`)"
            if check_mode == "odd_parity"
            else "4-bit nibble-XOR checksum over `new_data`"
        )
        if is_eval:
            chk_tag = (
                "even_popcount_mod2"
                if check_mode == "even_parity"
                else "odd_popcount_mod2"
                if check_mode == "odd_parity"
                else "nibble_xor4"
            )
            prompt = (
                f"Target signature: `def {fn_name}(raw_frame: int, step_delta: int) -> int`\n"
                f"Modify a {width}b scrambled packet header (scramble=`0x{scramble:X}`, body_mask=`0x{data_mask:X}`):\n"
                f"* Unmask: `body = ((raw_frame & 0x{mask_w:X}) ^ 0x{scramble:X}) & 0x{data_mask:X}`.\n"
                f"* Slice A (signed i{w1} at bit {fields[1]['offset']}): sign-extend, add `step_delta`, clamp to `[{-(1 << (w1 - 1))}, {(1 << (w1 - 1)) - 1}]`, write back.\n"
                f"* Slice B (unsigned u{w2} at bit {fields[2]['offset']}): add `{seq_step}` mod `2^{w2}`, write back.\n"
                f"* Keep remaining body bits intact; recalculate `{chk_tag}` ({check_bits}b) at bit {check_offset}, re-XOR with `0x{scramble:X}`, mask to {width}b."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(word: int, delta_adj: int) -> int` that updates a {width}-bit wire header in place.\n\n"
                f"Specification:\n"
                f"1. Mask `word` to {width} bits and XOR with scramble mask `0x{scramble:X}` to get `unscrambled`.\n"
                f"2. Let `data_bits = unscrambled & 0x{data_mask:X}`.\n"
                f"3. Extract signed {w1}-bit two's-complement field `delta` at bits `[{fields[1]['offset']}, {fields[1]['offset'] + w1 - 1}]`, "
                f"add `delta_adj`, and saturate to `[{-(1 << (w1 - 1))}, {(1 << (w1 - 1)) - 1}]`.\n"
                f"4. Extract unsigned {w2}-bit field `flags` at bits `[{fields[2]['offset']}, {fields[2]['offset'] + w2 - 1}]`, "
                f"and increment it modulo `2^{w2}` by `{seq_step}`.\n"
                f"5. Replace `delta` and `flags` inside `data_bits` (leaving all other bits of `data_bits` unchanged) to form `new_data`.\n"
                f"6. Recompute the {check_bits}-bit check field at offset {check_offset} using {chk_desc}, "
                f"XOR the full {width}-bit word with `0x{scramble:X}`, and return the unsigned {width}-bit `int`."
            )
        chk_code = (
            "    chk = new_db.bit_count() & 1\n"
            if check_mode == "even_parity"
            else "    chk = (new_db.bit_count() & 1) ^ 1\n"
            if check_mode == "odd_parity"
            else "    chk = 0\n    rem = new_db\n    while rem:\n        chk ^= rem & 0xF\n        rem >>= 4\n"
        )
        witness = (
            f"def {fn_name}(word: int, delta_adj: int) -> int:\n"
            f"    w = (word & 0x{mask_w:X}) ^ 0x{scramble:X}\n"
            f"    db = w & 0x{data_mask:X}\n"
            f"    raw_d = (db >> {fields[1]['offset']}) & 0x{(1 << w1) - 1:X}\n"
            f"    d_s = (raw_d - (1 << {w1}) if (raw_d & (1 << ({w1} - 1))) else raw_d) + delta_adj\n"
            f"    d_clamped = max({-(1 << (w1 - 1))}, min({(1 << (w1 - 1)) - 1}, d_s)) & 0x{(1 << w1) - 1:X}\n"
            f"    raw_f = (db >> {fields[2]['offset']}) & 0x{(1 << w2) - 1:X}\n"
            f"    new_f = (raw_f + {seq_step}) & 0x{(1 << w2) - 1:X}\n"
            f"    clear_mask = ~((0x{(1 << w1) - 1:X} << {fields[1]['offset']}) | (0x{(1 << w2) - 1:X} << {fields[2]['offset']}))\n"
            f"    new_db = ((db & clear_mask) | (d_clamped << {fields[1]['offset']}) | (new_f << {fields[2]['offset']})) & 0x{data_mask:X}\n"
            f"{chk_code}"
            f"    return ((new_db | (chk << {check_offset})) ^ 0x{scramble:X}) & 0x{mask_w:X}\n"
        )

    return {
        "id": f"sb-{split}-wire-{idx:04d}",
        "split": split,
        "family": "packed_wire_header_codec",
        "prompt": _make_prompt(prompt, split),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# ID Family 2: branchless_bitmask_transform
# ---------------------------------------------------------------------------
def _gen_branchless_bitmask_transform(idx: int, rng: random.Random, split: str) -> dict[str, Any]:
    variant = idx % 3
    is_eval = split != "train"

    if variant == 0:
        fn_name = "gather_scatter_word" if is_eval else "pext_pdep_transform"
        width = rng.choice([16, 32])
        mask_w = (1 << width) - 1
        k_bits = rng.randint(6, width - 4)
        gather_positions = sorted(rng.sample(range(width), k_bits))
        scatter_positions = sorted(rng.sample(range(width), k_bits))
        gather_mask = sum(1 << p for p in gather_positions)
        scatter_mask = sum(1 << p for p in scatter_positions)
        rot_k = rng.randint(1, k_bits - 1)
        rot_dir = rng.choice(["left", "right"])
        mid_op = rng.choice(["gray", "reverse"])
        post_xor = rng.getrandbits(width)

        def ref_pext(x: int) -> int:
            x &= mask_w
            ext = 0
            out_bit = 0
            for b in range(width):
                if (gather_mask >> b) & 1:
                    if (x >> b) & 1:
                        ext |= 1 << out_bit
                    out_bit += 1
            ext = (ext ^ (ext >> 1)) & ((1 << k_bits) - 1) if mid_op == "gray" else _bit_reverse(ext, k_bits)
            ext = _rotl(ext, rot_k, k_bits) if rot_dir == "left" else _rotr(ext, rot_k, k_bits)
            dep = 0
            in_bit = 0
            for b in range(width):
                if (scatter_mask >> b) & 1:
                    if (ext >> in_bit) & 1:
                        dep |= 1 << b
                    in_bit += 1
            return ((x & ~scatter_mask) | dep) ^ post_xor

        vectors = _edge_uint_vectors(width, rng, NUM_VECTORS)
        tests = [{"args": [v], "expected": ref_pext(v)} for v in vectors]
        mid_desc = (
            "convert `ext` to binary-reflected Gray code (`ext ^ (ext >> 1)`)"
            if mid_op == "gray"
            else f"reverse the bit order of the {k_bits}-bit value `ext`"
        )
        if is_eval:
            stage_op = "gray_enc(t)=t^(t>>1)" if mid_op == "gray" else f"bitrev_{k_bits}(t)"
            rot_op = f"rol({k_bits}, {rot_k})" if rot_dir == "left" else f"ror({k_bits}, {rot_k})"
            prompt = (
                f"Target signature: `def {fn_name}(in_word: int) -> int`\n"
                f"Width: {width}b (`in_word &= 0x{mask_w:X}`).\n"
                f"Pipeline:\n"
                f"* Gather {k_bits} selected bits via `src_mask = 0x{gather_mask:X}` (lowest set bit -> bit 0 of `t`).\n"
                f"* Apply `{stage_op}` then `{rot_op}` on the {k_bits}b value `t`.\n"
                f"* Scatter those {k_bits} bits into `dst_mask = 0x{scatter_mask:X}` -> `deposited`.\n"
                f"* Output `(((in_word & ~0x{scatter_mask:X}) | deposited) ^ 0x{post_xor:X}) & 0x{mask_w:X}`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(x: int) -> int` performing a {width}-bit PEXT/PDEP bitmask transform.\n\n"
                f"Specification:\n"
                f"1. Mask `x` to {width} bits (`x & 0x{mask_w:X}`).\n"
                f"2. Perform parallel bit extract (PEXT) with `gather_mask = 0x{gather_mask:X}` ({k_bits} set bits): "
                f"collect the bits of `x` at set bit positions of `gather_mask` in ascending bit-index order into a {k_bits}-bit unsigned integer `ext` (LSB = lowest set bit of `gather_mask`).\n"
                f"3. Transform `ext`: {mid_desc}, then circularly rotate the {k_bits}-bit result {rot_dir} by {rot_k} bit(s).\n"
                f"4. Perform parallel bit deposit (PDEP) of the {k_bits}-bit transformed `ext` into `scatter_mask = 0x{scatter_mask:X}`.\n"
                f"5. Blend with untouched bits of `x` via `(x & ~scatter_mask) | dep`, XOR with `0x{post_xor:X}`, and return the {width}-bit unsigned `int`."
            )
        mid_code = (
            f"    ext = (ext ^ (ext >> 1)) & 0x{(1 << k_bits) - 1:X}\n"
            if mid_op == "gray"
            else f"    rev = 0\n    for _ in range({k_bits}):\n        rev = (rev << 1) | (ext & 1)\n        ext >>= 1\n    ext = rev\n"
        )
        rot_code = (
            f"    ext = ((ext << {rot_k}) | (ext >> ({k_bits} - {rot_k}))) & 0x{(1 << k_bits) - 1:X}\n"
            if rot_dir == "left"
            else f"    ext = ((ext >> {rot_k}) | (ext << ({k_bits} - {rot_k}))) & 0x{(1 << k_bits) - 1:X}\n"
        )
        witness = (
            f"def {fn_name}(x: int) -> int:\n"
            f"    x &= 0x{mask_w:X}\n"
            f"    ext = 0\n"
            f"    ob = 0\n"
            f"    for b in range({width}):\n"
            f"        if (0x{gather_mask:X} >> b) & 1:\n"
            f"            if (x >> b) & 1:\n"
            f"                ext |= 1 << ob\n"
            f"            ob += 1\n"
            f"{mid_code}"
            f"{rot_code}"
            f"    dep = 0\n"
            f"    ib = 0\n"
            f"    for b in range({width}):\n"
            f"        if (0x{scatter_mask:X} >> b) & 1:\n"
            f"            if (ext >> ib) & 1:\n"
            f"                dep |= 1 << b\n"
            f"            ib += 1\n"
            f"    return (((x & ~0x{scatter_mask:X}) | dep) ^ 0x{post_xor:X}) & 0x{mask_w:X}\n"
        )
    elif variant == 1:
        fn_name = "lane_swar_eval" if is_eval else "swar_lane_kernel"
        lane_w = rng.choice([8, 16])
        n_lanes = 4
        width = lane_w * n_lanes
        mask_w = (1 << width) - 1
        lane_mask = (1 << lane_w) - 1
        rot_r = rng.randint(1, lane_w - 1)
        sat_op = rng.choice(["add", "sub"])
        sat_const = rng.randint(5, min(90, lane_mask // 2))
        odd_xor = rng.randint(1, lane_mask)

        def ref_swar(x: int) -> int:
            x &= mask_w
            out = 0
            for lane in range(n_lanes):
                v = (x >> (lane * lane_w)) & lane_mask
                v = _rotl(v, rot_r, lane_w)
                v = min(lane_mask, v + sat_const) if sat_op == "add" else max(0, v - sat_const)
                if v.bit_count() & 1:
                    v ^= odd_xor
                out |= (v & lane_mask) << (lane * lane_w)
            return out

        vectors = _edge_uint_vectors(width, rng, NUM_VECTORS)
        tests = [{"args": [v], "expected": ref_swar(v)} for v in vectors]
        op_desc = (
            f"unsigned saturating add with `{sat_const}` (clamped at `0x{lane_mask:X}`)"
            if sat_op == "add"
            else f"unsigned saturating subtract of `{sat_const}` (clamped at `0`)"
        )
        if is_eval:
            clamp_expr = f"min(0x{lane_mask:X}, u + {sat_const})" if sat_op == "add" else f"max(0, u - {sat_const})"
            prompt = (
                f"Target signature: `def {fn_name}(in_word: int) -> int`\n"
                f"Split `{width}b` register `in_word & 0x{mask_w:X}` into {n_lanes} contiguous `{lane_w}b` subwords (subword 0 at LSB).\n"
                f"Per-subword transform:\n"
                f"* `u = rol_{lane_w}(subword, {rot_r})`\n"
                f"* `u = {clamp_expr}`\n"
                f"* If `u` has odd Hamming weight, `u ^= 0x{odd_xor:X}`\n"
                f"Reassemble all {n_lanes} subwords into one {width}b unsigned int."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(x: int) -> int` executing a {n_lanes}-lane SWAR kernel on a {width}-bit unsigned word "
                f"({n_lanes} lanes of {lane_w} bits each, lane 0 at bits `[0, {lane_w - 1}]`).\n\n"
                f"For each {lane_w}-bit lane `v` independently:\n"
                f"1. Circularly rotate `v` left within {lane_w} bits by {rot_r} bit(s).\n"
                f"2. Apply {op_desc}.\n"
                f"3. If the popcount (number of 1-bits) of the resulting lane is odd, XOR the lane with `0x{odd_xor:X}`.\n"
                f"4. Repack all {n_lanes} lanes into a {width}-bit unsigned integer and return it."
            )
        sat_code = (
            f"        v = min(0x{lane_mask:X}, v + {sat_const})\n"
            if sat_op == "add"
            else f"        v = max(0, v - {sat_const})\n"
        )
        witness = (
            f"def {fn_name}(x: int) -> int:\n"
            f"    x &= 0x{mask_w:X}\n"
            f"    out = 0\n"
            f"    for lane in range({n_lanes}):\n"
            f"        v = (x >> (lane * {lane_w})) & 0x{lane_mask:X}\n"
            f"        v = ((v << {rot_r}) | (v >> ({lane_w} - {rot_r}))) & 0x{lane_mask:X}\n"
            f"{sat_code}"
            f"        if v.bit_count() & 1:\n"
            f"            v ^= 0x{odd_xor:X}\n"
            f"        out |= (v & 0x{lane_mask:X}) << (lane * {lane_w})\n"
            f"    return out\n"
        )
    else:
        fn_name = "zorder_mix_halves" if is_eval else "morton_bit_permute"
        half_w = rng.choice([8, 12, 16])
        full_w = 2 * half_w
        half_mask = (1 << half_w) - 1
        full_mask = (1 << full_w) - 1
        a_pre = rng.choice(["none", "gray", "reverse"])
        b_pre = rng.choice(["none", "gray", "reverse"])
        a_even = rng.choice([True, False])
        rot_r = rng.randint(1, full_w - 1)
        post_xor = rng.getrandbits(full_w)

        def _apply_pre(v: int, mode: str) -> int:
            v &= half_mask
            if mode == "gray":
                return (v ^ (v >> 1)) & half_mask
            if mode == "reverse":
                return _bit_reverse(v, half_w)
            return v

        def ref_morton(a: int, b: int) -> int:
            aa = _apply_pre(a, a_pre)
            bb = _apply_pre(b, b_pre)
            z = 0
            for i in range(half_w):
                ba = (aa >> i) & 1
                bbit = (bb >> i) & 1
                if a_even:
                    z |= (ba << (2 * i)) | (bbit << (2 * i + 1))
                else:
                    z |= (bbit << (2 * i)) | (ba << (2 * i + 1))
            z = _rotr(z, rot_r, full_w)
            return (z ^ post_xor) & full_mask

        a_vecs = _edge_uint_vectors(half_w, rng, NUM_VECTORS)
        b_vecs = _edge_uint_vectors(half_w, rng, NUM_VECTORS)
        rng.shuffle(b_vecs)
        b_vecs[0] = 0
        b_vecs[1] = half_mask
        tests = [{"args": [a, b], "expected": ref_morton(a, b)} for a, b in zip(a_vecs, b_vecs, strict=True)]
        interleave_desc = (
            "place bit `i` of `a'` at even bit `2*i` and bit `i` of `b'` at odd bit `2*i + 1`"
            if a_even
            else "place bit `i` of `b'` at even bit `2*i` and bit `i` of `a'` at odd bit `2*i + 1`"
        )
        if is_eval:
            even_src = "lhs_t -> even bits (2*i), rhs_t -> odd bits (2*i+1)" if a_even else "rhs_t -> even bits (2*i), lhs_t -> odd bits (2*i+1)"
            prompt = (
                f"Target signature: `def {fn_name}(lhs: int, rhs: int) -> int`\n"
                f"Inputs: two `{half_w}b` unsigned halves (`& 0x{half_mask:X}`).\n"
                f"Steps:\n"
                f"* Preprocess: `lhs_t = op_{a_pre}(lhs)`, `rhs_t = op_{b_pre}(rhs)` (`none`=id, `gray`=v^(v>>1), `reverse`={half_w}b bit-reversal).\n"
                f"* Bit-interleave into {full_w}b `z`: {even_src}.\n"
                f"* Return `(ror_{full_w}(z, {rot_r}) ^ 0x{post_xor:X}) & 0x{full_mask:X}`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(a: int, b: int) -> int` computing a transformed {full_w}-bit Morton (Z-order) code "
                f"from two {half_w}-bit unsigned inputs.\n\n"
                f"Specification:\n"
                f"1. Mask `a` and `b` to {half_w} bits (`& 0x{half_mask:X}`).\n"
                f"2. Pre-transform `a` with mode `{a_pre}` and `b` with mode `{b_pre}` to get `a'`, `b'` "
                f"(`none`: identity; `gray`: `v ^ (v >> 1)`; `reverse`: reverse the {half_w} bits).\n"
                f"3. Interleave `a'` and `b'` into a {full_w}-bit word `z`: for `i` in `0..{half_w - 1}`, {interleave_desc}.\n"
                f"4. Circularly rotate `z` right within {full_w} bits by {rot_r} bit(s), XOR with `0x{post_xor:X}`, and return the {full_w}-bit unsigned `int`."
            )
        witness = (
            f"def {fn_name}(a: int, b: int) -> int:\n"
            f"    def pre(v: int, mode: str) -> int:\n"
            f"        v &= 0x{half_mask:X}\n"
            f"        if mode == 'gray':\n"
            f"            return (v ^ (v >> 1)) & 0x{half_mask:X}\n"
            f"        if mode == 'reverse':\n"
            f"            r = 0\n"
            f"            for _ in range({half_w}):\n"
            f"                r = (r << 1) | (v & 1)\n"
            f"                v >>= 1\n"
            f"            return r\n"
            f"        return v\n"
            f"    aa = pre(a, {a_pre!r})\n"
            f"    bb = pre(b, {b_pre!r})\n"
            f"    z = 0\n"
            f"    for i in range({half_w}):\n"
            f"        ba = (aa >> i) & 1\n"
            f"        bbit = (bb >> i) & 1\n"
            f"        z |= {'(ba << (2 * i)) | (bbit << (2 * i + 1))' if a_even else '(bbit << (2 * i)) | (ba << (2 * i + 1))'}\n"
            f"    z = ((z >> {rot_r}) | (z << ({full_w} - {rot_r}))) & 0x{full_mask:X}\n"
            f"    return (z ^ 0x{post_xor:X}) & 0x{full_mask:X}\n"
        )

    return {
        "id": f"sb-{split}-swar-{idx:04d}",
        "split": split,
        "family": "branchless_bitmask_transform",
        "prompt": _make_prompt(prompt, split),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# ID Family 3: twos_complement_qformat_saturating_alu
# ---------------------------------------------------------------------------
def _round_shift_signed(val: int, shift: int, mode: str) -> int:
    if shift == 0:
        return val
    half = 1 << (shift - 1)
    mask = (1 << shift) - 1
    if mode == "floor":
        return val >> shift
    if mode == "trunc_zero":
        return val >> shift if val >= 0 else -((-val) >> shift)
    if mode == "round_half_up":
        return (val + half) >> shift
    # round_half_even (convergent rounding toward nearest even integer)
    q = val >> shift
    rem = val & mask
    if rem > half or (rem == half and (q & 1) == 1):
        return q + 1
    return q


def _gen_qformat_alu(idx: int, rng: random.Random, split: str) -> dict[str, Any]:
    variant = idx % 3
    width = rng.choice([16, 24, 32])
    frac = rng.randint(4, min(10, width - 4))
    mask_w = (1 << width) - 1
    min_s = -(1 << (width - 1))
    max_s = (1 << (width - 1)) - 1
    rmode = rng.choice(["floor", "trunc_zero", "round_half_up", "round_half_even"])

    rmode_desc = {
        "floor": "arithmetic right shift `v >> F` (floor toward -infinity)",
        "trunc_zero": "truncation toward zero (`v >> F` if `v >= 0` else `-((-v) >> F)`)",
        "round_half_up": "round-half-toward-+infinity (`(v + (1 << (F - 1))) >> F`)",
        "round_half_even": "round-half-to-even: let `q = v >> F`, `rem = v & ((1 << F) - 1)`, `half = 1 << (F - 1)`; return `q + 1` if `rem > half` or (`rem == half` and `q` is odd), else `q`",
    }[rmode]

    rmode_eval = {
        "floor": "floor_div: `val >> sh`",
        "trunc_zero": "trunc_0: `val >> sh` (non-neg) else `-((-val) >> sh)`",
        "round_half_up": "half_pos_inf: `(val + (1 << (sh - 1))) >> sh`",
        "round_half_even": "bankers_even: `q=val>>sh; r=val&((1<<sh)-1); h=1<<(sh-1); q+1 if r>h or (r==h and q&1) else q`",
    }[rmode]
    is_eval = split != "train"

    if variant == 0:
        fn_name = "fixed_point_fmac" if is_eval else "qformat_mac_sat"

        def ref_mac(acc: int, a: int, b: int) -> list[int]:
            acc_s = _sign_extend(acc, width)
            a_s = _sign_extend(a, width)
            b_s = _sign_extend(b, width)
            scaled = _round_shift_signed(a_s * b_s, frac, rmode)
            total = acc_s + scaled
            ovf = 0
            if total > max_s:
                total = max_s
                ovf = 1
            elif total < min_s:
                total = min_s
                ovf = 1
            return [total & mask_w, ovf]

        # Build 32 edge-case triples including INT_MIN*INT_MIN, half-way ties, saturation both ways
        sign_u = 1 << (width - 1)
        half_u = 1 << (frac - 1)
        fixed_triples = [
            (0, 0, 0),
            (0, sign_u, sign_u),
            (max_s, max_s, max_s),
            (sign_u, sign_u, max_s),
            (0, 1, half_u),
            (0, 3, half_u),
            (0, mask_w, half_u),
            (0, (mask_w - 2) & mask_w, half_u),
            (max_s, 1, 1 << frac),
            (sign_u, mask_w, 1 << frac),
            (mask_w, mask_w, mask_w),
            (1, 1, 1),
        ]
        while len(fixed_triples) < NUM_VECTORS:
            fixed_triples.append(
                (rng.getrandbits(width), rng.getrandbits(width), rng.getrandbits(width))
            )
        tests = [{"args": [x, y, z], "expected": ref_mac(x, y, z)} for x, y, z in fixed_triples[:NUM_VECTORS]]
        if is_eval:
            prompt = (
                f"Target signature: `def {fn_name}(acc_reg: int, lhs: int, rhs: int) -> list[int]`\n"
                f"DSP unit: signed {width}b Q{width - 1 - frac}.{frac} saturating FMA (mask=`0x{mask_w:X}`, range=[{min_s}, {max_s}]).\n"
                f"Operations:\n"
                f"* Sign-extend `acc_reg`, `lhs`, `rhs` from {width}b 2s-complement.\n"
                f"* Multiply `p = lhs_s * rhs_s`, rescale by `sh = {frac}` via {rmode_eval}.\n"
                f"* Sum `s = acc_s + scaled`; clip to `[{min_s}, {max_s}]` (`clipped = 1` if out of range else `0`).\n"
                f"* Return `[s & 0x{mask_w:X}, clipped]`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(acc: int, a: int, b: int) -> list[int]` for a {width}-bit signed Q{width - 1 - frac}.{frac} saturating MAC unit.\n\n"
                f"Specification:\n"
                f"1. Interpret `acc`, `a`, `b` as {width}-bit unsigned bit patterns of two's-complement signed integers (mask to `& 0x{mask_w:X}`, then sign-extend from bit {width - 1}).\n"
                f"2. Compute exact product `prod = a_s * b_s` and scale by `2^-{frac}` (`F = {frac}`) using `{rmode}`: {rmode_desc}.\n"
                f"3. Compute `total = acc_s + scaled`.\n"
                f"4. Saturate `total` to `[{min_s}, {max_s}]`. Set `ovf = 1` if saturation occurred, else `0`.\n"
                f"5. Return `[total & 0x{mask_w:X}, ovf]` (a 2-element list of Python `int`s)."
            )
        witness = (
            f"def {fn_name}(acc: int, a: int, b: int) -> list[int]:\n"
            f"    mask = 0x{mask_w:X}\n"
            f"    sign = 1 << ({width} - 1)\n"
            f"    def sext(v: int) -> int:\n"
            f"        v &= mask\n"
            f"        return v - (1 << {width}) if (v & sign) else v\n"
            f"    prod = sext(a) * sext(b)\n"
            f"    F = {frac}\n"
            f"    half = 1 << (F - 1)\n"
            f"    if {rmode!r} == 'floor':\n"
            f"        scaled = prod >> F\n"
            f"    elif {rmode!r} == 'trunc_zero':\n"
            f"        scaled = prod >> F if prod >= 0 else -((-prod) >> F)\n"
            f"    elif {rmode!r} == 'round_half_up':\n"
            f"        scaled = (prod + half) >> F\n"
            f"    else:\n"
            f"        q = prod >> F\n"
            f"        rem = prod & ((1 << F) - 1)\n"
            f"        scaled = q + 1 if (rem > half or (rem == half and (q & 1) == 1)) else q\n"
            f"    total = sext(acc) + scaled\n"
            f"    ovf = 0\n"
            f"    if total > {max_s}:\n"
            f"        total, ovf = {max_s}, 1\n"
            f"    elif total < {min_s}:\n"
            f"        total, ovf = {min_s}, 1\n"
            f"    return [total & mask, ovf]\n"
        )
    elif variant == 1:
        fn_name = "fixed_point_affine" if is_eval else "qformat_linear_comb_sat"
        c1 = rng.choice([-7, -5, -3, 3, 5, 7, 9])
        c2 = rng.choice([-6, -4, -3, 2, 4, 6, 8])
        bias = rng.randint(-64, 64)
        lo_bound = rng.randint(min_s, min_s // 2)
        hi_bound = rng.randint(max_s // 2, max_s)

        def ref_lin(x: int, y: int) -> list[int]:
            xs = _sign_extend(x, width)
            ys = _sign_extend(y, width)
            raw = _round_shift_signed(c1 * xs + c2 * ys, frac, rmode) + bias
            under = 1 if raw < lo_bound else 0
            over = 1 if raw > hi_bound else 0
            clamped = max(lo_bound, min(hi_bound, raw))
            neg = 1 if clamped < 0 else 0
            zero = 1 if clamped == 0 else 0
            status = under | (over << 1) | (neg << 2) | (zero << 3)
            return [clamped & mask_w, status]

        sign_u = 1 << (width - 1)
        pairs = [
            (0, 0),
            (sign_u, sign_u),
            (max_s, max_s),
            (sign_u, max_s),
            (max_s, sign_u),
            (mask_w, mask_w),
            (1, 0),
            (0, 1),
            (1 << (frac - 1), 0),
            (0, 1 << (frac - 1)),
            (mask_w, 1),
            (1, mask_w),
        ]
        while len(pairs) < NUM_VECTORS:
            pairs.append((rng.getrandbits(width), rng.getrandbits(width)))
        tests = [{"args": [x, y], "expected": ref_lin(x, y)} for x, y in pairs[:NUM_VECTORS]]
        if is_eval:
            prompt = (
                f"Target signature: `def {fn_name}(lhs: int, rhs: int) -> list[int]`\n"
                f"DSP unit: {width}b signed affine combiner with asymmetric clamp (mask=`0x{mask_w:X}`).\n"
                f"Operations:\n"
                f"* Sign-extend `lhs`, `rhs` from {width}b 2s-complement -> `lx, ly`.\n"
                f"* `val = ({c1}) * lx + ({c2}) * ly`; rescale right by `sh = {frac}` via {rmode_eval}; add `{bias}` -> `raw`.\n"
                f"* Clip `raw` into `[{lo_bound}, {hi_bound}]` -> `res`.\n"
                f"* Flags bitmask: b0=`raw < {lo_bound}`, b1=`raw > {hi_bound}`, b2=`res < 0`, b3=`res == 0`.\n"
                f"* Return `[res & 0x{mask_w:X}, flags]`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(x: int, y: int) -> list[int]` for a {width}-bit Q-format asymmetric saturating ALU.\n\n"
                f"Specification:\n"
                f"1. Interpret `x` and `y` as {width}-bit two's-complement bit patterns (mask `& 0x{mask_w:X}`, sign-extend from bit {width - 1}).\n"
                f"2. Compute `acc = ({c1}) * x_s + ({c2}) * y_s`, scale by `2^-{frac}` (`F = {frac}`) using `{rmode}` ({rmode_desc}), then add bias `{bias}` to get `raw`.\n"
                f"3. Clamp `raw` to asymmetric bounds `[{lo_bound}, {hi_bound}]` to get `clamped`.\n"
                f"4. Build a 4-bit status mask: bit 0 = `1` if `raw < {lo_bound}`, bit 1 = `1` if `raw > {hi_bound}`, "
                f"bit 2 = `1` if `clamped < 0`, bit 3 = `1` if `clamped == 0`.\n"
                f"5. Return `[clamped & 0x{mask_w:X}, status]`."
            )
        witness = (
            f"def {fn_name}(x: int, y: int) -> list[int]:\n"
            f"    mask = 0x{mask_w:X}\n"
            f"    sign = 1 << ({width} - 1)\n"
            f"    def sext(v: int) -> int:\n"
            f"        v &= mask\n"
            f"        return v - (1 << {width}) if (v & sign) else v\n"
            f"    acc = ({c1}) * sext(x) + ({c2}) * sext(y)\n"
            f"    F = {frac}\n"
            f"    half = 1 << (F - 1)\n"
            f"    if {rmode!r} == 'floor':\n"
            f"        scaled = acc >> F\n"
            f"    elif {rmode!r} == 'trunc_zero':\n"
            f"        scaled = acc >> F if acc >= 0 else -((-acc) >> F)\n"
            f"    elif {rmode!r} == 'round_half_up':\n"
            f"        scaled = (acc + half) >> F\n"
            f"    else:\n"
            f"        q = acc >> F\n"
            f"        rem = acc & ((1 << F) - 1)\n"
            f"        scaled = q + 1 if (rem > half or (rem == half and (q & 1) == 1)) else q\n"
            f"    raw = scaled + ({bias})\n"
            f"    under = 1 if raw < {lo_bound} else 0\n"
            f"    over = 1 if raw > {hi_bound} else 0\n"
            f"    clamped = max({lo_bound}, min({hi_bound}, raw))\n"
            f"    status = under | (over << 1) | ((1 if clamped < 0 else 0) << 2) | ((1 if clamped == 0 else 0) << 3)\n"
            f"    return [clamped & mask, status]\n"
        )
    else:
        fn_name = "fixed_point_absdelta" if is_eval else "qformat_abs_diff_shift"
        shift_s = rng.randint(1, 6)
        hi_cap = rng.randint((1 << (width - 3)), max_s)

        def ref_abs(x: int, y: int) -> list[int]:
            xs = _sign_extend(x, width)
            ys = _sign_extend(y, width)
            diff = abs(xs - ys)
            scaled = _round_shift_signed(diff, shift_s, rmode)
            sat = 1 if scaled > hi_cap else 0
            clamped = min(hi_cap, scaled)
            return [clamped, sat]

        sign_u = 1 << (width - 1)
        pairs = [
            (0, 0),
            (sign_u, max_s),
            (max_s, sign_u),
            (sign_u, sign_u),
            (max_s, max_s),
            (mask_w, 0),
            (0, mask_w),
            (1 << (shift_s - 1), 0),
            ((1 << shift_s) + (1 << (shift_s - 1)), 0),
            (0, (1 << shift_s) + (1 << (shift_s - 1))),
        ]
        while len(pairs) < NUM_VECTORS:
            pairs.append((rng.getrandbits(width), rng.getrandbits(width)))
        tests = [{"args": [x, y], "expected": ref_abs(x, y)} for x, y in pairs[:NUM_VECTORS]]
        if is_eval:
            prompt = (
                f"Target signature: `def {fn_name}(lhs: int, rhs: int) -> list[int]`\n"
                f"DSP unit: {width}b signed magnitude-difference shifter (mask=`0x{mask_w:X}`).\n"
                f"Operations:\n"
                f"* Sign-extend `lhs`, `rhs` from {width}b 2s-complement -> `lx, ly`.\n"
                f"* `val = abs(lx - ly)` in wide exact integer arithmetic.\n"
                f"* Rescale right by `sh = {shift_s}` via {rmode_eval}.\n"
                f"* Cap at `{hi_cap}`: if `scaled > {hi_cap}` return `[{hi_cap}, 1]`, else `[scaled, 0]`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(x: int, y: int) -> list[int]` for a {width}-bit signed absolute-difference Q-format unit.\n\n"
                f"Specification:\n"
                f"1. Interpret `x`, `y` as {width}-bit two's-complement bit patterns (mask `& 0x{mask_w:X}`, sign-extend from bit {width - 1}).\n"
                f"2. Compute exact non-negative `diff = abs(x_s - y_s)` in arbitrary precision (no overflow on `INT_MIN - INT_MAX`).\n"
                f"3. Scale `diff` right by `F = {shift_s}` bits using `{rmode}` ({rmode_desc}).\n"
                f"4. Saturate the result to `[0, {hi_cap}]`; set `sat = 1` if clamping occurred, else `0`.\n"
                f"5. Return `[clamped, sat]`."
            )
        witness = (
            f"def {fn_name}(x: int, y: int) -> list[int]:\n"
            f"    mask = 0x{mask_w:X}\n"
            f"    sign = 1 << ({width} - 1)\n"
            f"    def sext(v: int) -> int:\n"
            f"        v &= mask\n"
            f"        return v - (1 << {width}) if (v & sign) else v\n"
            f"    diff = abs(sext(x) - sext(y))\n"
            f"    F = {shift_s}\n"
            f"    half = 1 << (F - 1)\n"
            f"    if {rmode!r} in ('floor', 'trunc_zero'):\n"
            f"        scaled = diff >> F\n"
            f"    elif {rmode!r} == 'round_half_up':\n"
            f"        scaled = (diff + half) >> F\n"
            f"    else:\n"
            f"        q = diff >> F\n"
            f"        rem = diff & ((1 << F) - 1)\n"
            f"        scaled = q + 1 if (rem > half or (rem == half and (q & 1) == 1)) else q\n"
            f"    if scaled > {hi_cap}:\n"
            f"        return [{hi_cap}, 1]\n"
            f"    return [scaled, 0]\n"
        )

    return {
        "id": f"sb-{split}-qalu-{idx:04d}",
        "split": split,
        "family": "twos_complement_qformat_saturating_alu",
        "prompt": _make_prompt(prompt, split),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# ID Family 4: crc_hamming_frame_codec
# ---------------------------------------------------------------------------
def _hamming_secded_encode_ref(data: int, data_bits: int, odd_overall: bool) -> int:
    # Bit positions 1..total_pos follow standard Hamming (powers of 2 are parity),
    # bit position 0 is overall SECDED parity over positions 1..total_pos.
    data &= (1 << data_bits) - 1
    p_positions = [1, 2, 4] if data_bits == 4 else [1, 2, 4, 8]
    total_pos = 7 if data_bits == 4 else 12
    cw = 0
    d_idx = 0
    for pos in range(1, total_pos + 1):
        if pos not in p_positions:
            if (data >> d_idx) & 1:
                cw |= 1 << pos
            d_idx += 1
    for p in p_positions:
        par = 0
        for pos in range(1, total_pos + 1):
            if (pos & p) and ((cw >> pos) & 1):
                par ^= 1
        if par:
            cw |= 1 << p
    overall = (cw >> 1).bit_count() & 1
    if odd_overall:
        overall ^= 1
    cw |= overall
    return cw


def _hamming_secded_decode_ref(codeword: int, data_bits: int, odd_overall: bool) -> list[int]:
    p_positions = [1, 2, 4] if data_bits == 4 else [1, 2, 4, 8]
    total_pos = 7 if data_bits == 4 else 12
    mask = (1 << (total_pos + 1)) - 1
    cw = codeword & mask
    syn = 0
    for p in p_positions:
        par = 0
        for pos in range(1, total_pos + 1):
            if (pos & p) and ((cw >> pos) & 1):
                par ^= 1
        if par:
            syn |= p
    expected_p0 = ((cw >> 1).bit_count() & 1) ^ (1 if odd_overall else 0)
    p_err = 1 if (cw & 1) != expected_p0 else 0

    def extract(word: int) -> int:
        out = 0
        d_idx = 0
        for pos in range(1, total_pos + 1):
            if pos not in p_positions:
                if (word >> pos) & 1:
                    out |= 1 << d_idx
                d_idx += 1
        return out

    if syn == 0 and p_err == 0:
        return [extract(cw), 0]
    if syn == 0 and p_err == 1:
        return [extract(cw), 1]
    if 1 <= syn <= total_pos and p_err == 1:
        fixed = cw ^ (1 << syn)
        return [extract(fixed), 1]
    return [0, 2]


def _gen_crc_hamming_frame_codec(idx: int, rng: random.Random, split: str) -> dict[str, Any]:
    variant = idx % 3
    is_eval = split != "train"

    if variant == 0:
        fn_name = "crc_digest_bytes" if is_eval else "compute_crc_frame"
        width = rng.choice([8, 16])
        mask_w = (1 << width) - 1
        poly = (rng.getrandbits(width - 1) << 1) | 1  # odd polynomial
        init_v = rng.choice([0, mask_w, rng.getrandbits(width)])
        xorout = rng.choice([0, mask_w, rng.getrandbits(width)])
        refin = rng.choice([True, False])
        refout = rng.choice([True, False])

        def ref_crc(data: list[int]) -> int:
            crc = init_v & mask_w
            top = 1 << (width - 1)
            for b in data:
                byte = b & 0xFF
                if refin:
                    byte = _bit_reverse(byte, 8)
                crc ^= byte << (width - 8)
                for _ in range(8):
                    crc = (((crc << 1) ^ poly) if (crc & top) else (crc << 1)) & mask_w
            if refout:
                crc = _bit_reverse(crc, width)
            return (crc ^ xorout) & mask_w

        byte_vecs: list[list[int]] = [
            [],
            [0],
            [1],
            [0xFF],
            [0x80],
            [0x55, 0xAA],
            [0x00, 0x00, 0x00, 0x00],
            [0xFF, 0xFF, 0xFF, 0xFF],
            list(b"123456789"),
            [0xDE, 0xAD, 0xBE, 0xEF],
        ]
        while len(byte_vecs) < NUM_VECTORS:
            ln = rng.randint(1, 12)
            byte_vecs.append([rng.randint(0, 255) for _ in range(ln)])
        tests = [{"args": [bv], "expected": ref_crc(bv)} for bv in byte_vecs[:NUM_VECTORS]]
        if is_eval:
            prompt = (
                f"Target signature: `def {fn_name}(octets: list[int]) -> int`\n"
                f"Compute a {width}b cyclic redundancy digest (`mask = 0x{mask_w:X}`):\n"
                f"* poly = `0x{poly:X}` (MSB-first, top term `x^{width}` implicit)\n"
                f"* seed = `0x{init_v:X}` | final_xor = `0x{xorout:X}`\n"
                f"* reflect_in = `{refin}` (if True, reverse 8b of each `b & 0xFF` before shifting into upper byte)\n"
                f"* reflect_out = `{refout}` (if True, reverse all {width}b of digest before `final_xor`)\n"
                f"Output the unsigned {width}b integer."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(data: list[int]) -> int` computing a parameterized CRC-{width} checksum.\n\n"
                f"Parameters:\n"
                f"  - Width: `{width}` bits (mask `0x{mask_w:X}`)\n"
                f"  - Generator polynomial (MSB-first, implicit leading `x^{width}`): `0x{poly:X}`\n"
                f"  - Initial register value (`init`): `0x{init_v:X}`\n"
                f"  - Reflect input bytes (`refin`): `{refin}` (if True, reverse the 8 bits of each input byte `b & 0xFF` before XORing into top 8 bits of CRC)\n"
                f"  - Reflect final CRC (`refout`): `{refout}` (if True, reverse all {width} bits of CRC before final XOR)\n"
                f"  - Final XOR (`xorout`): `0x{xorout:X}`\n\n"
                f"Return the {width}-bit unsigned integer checksum."
            )
        witness = (
            f"def {fn_name}(data: list[int]) -> int:\n"
            f"    def rev(v: int, bits: int) -> int:\n"
            f"        r = 0\n"
            f"        for _ in range(bits):\n"
            f"            r = (r << 1) | (v & 1)\n"
            f"            v >>= 1\n"
            f"        return r\n"
            f"    crc = 0x{init_v:X}\n"
            f"    mask = 0x{mask_w:X}\n"
            f"    top = 1 << ({width} - 1)\n"
            f"    for b in data:\n"
            f"        byte = b & 0xFF\n"
            f"        if {refin!r}:\n"
            f"            byte = rev(byte, 8)\n"
            f"        crc ^= byte << ({width} - 8)\n"
            f"        for _ in range(8):\n"
            f"            crc = (((crc << 1) ^ 0x{poly:X}) if (crc & top) else (crc << 1)) & mask\n"
            f"    if {refout!r}:\n"
            f"        crc = rev(crc, {width})\n"
            f"    return (crc ^ 0x{xorout:X}) & mask\n"
        )
    elif variant == 1:
        fn_name = "secded_encode_word" if is_eval else "hamming_secded_encode"
        data_bits = rng.choice([4, 8])
        odd_overall = rng.choice([True, False])
        total_pos = 7 if data_bits == 4 else 12
        p_pos = [1, 2, 4] if data_bits == 4 else [1, 2, 4, 8]
        d_pos = [pos for pos in range(1, total_pos + 1) if pos not in p_pos]
        cw_mask = (1 << (total_pos + 1)) - 1
        post_xor = rng.randint(1, cw_mask)

        def ref_henc(d: int) -> int:
            return (_hamming_secded_encode_ref(d, data_bits, odd_overall) ^ post_xor) & cw_mask

        if data_bits == 4:
            vecs = list(range(16)) + [v + 16 * (i + 1) for i, v in enumerate(range(16))]
        else:
            vecs = _edge_uint_vectors(8, rng, NUM_VECTORS)
        tests = [{"args": [v], "expected": ref_henc(v)} for v in vecs[:NUM_VECTORS]]
        if is_eval:
            ov_kind = "odd" if odd_overall else "even"
            max_pow = 2 if data_bits == 4 else 3
            prompt = (
                f"Target signature: `def {fn_name}(payload: int) -> int`\n"
                f"Build a {total_pos + 1}b SECDED ECC codeword from `{data_bits}b` `payload & 0x{(1 << data_bits) - 1:X}`:\n"
                f"* Place payload bits `0..{data_bits - 1}` (LSB->MSB) in ascending non-power-of-two slots within `1..{total_pos}`.\n"
                f"* For every power-of-two slot `s = 2^e` (`e=0..{max_pow}`), assign slot `s` = XOR of all other slots `k` in `1..{total_pos}` where `k & s` is nonzero.\n"
                f"* Assign slot `0` to the {ov_kind} global check over slots `1..{total_pos}` (`(cw >> 1).bit_count() % 2{' ^ 1' if odd_overall else ''}`).\n"
                f"* Finalize: `(cw ^ 0x{post_xor:X}) & 0x{cw_mask:X}`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(data: int) -> int` implementing SECDED Hamming({total_pos + 1}, {data_bits}) encoding.\n\n"
                f"Specification:\n"
                f"1. Mask `data` to {data_bits} bits (`data & 0x{(1 << data_bits) - 1:X}`).\n"
                f"2. Place data bits `0..{data_bits - 1}` (LSB-first) into codeword bit positions `{d_pos}`.\n"
                f"3. For each Hamming parity position `p` in `{p_pos}`, set bit `p` to the even parity (XOR) of all bits at positions `pos` in `1..{total_pos}` where `(pos & p) != 0` and `pos != p`.\n"
                f"4. Set bit `0` (overall SECDED parity) to the {'odd' if odd_overall else 'even'} parity of bits `1..{total_pos}` "
                f"(i.e., `(cw >> 1).bit_count() & 1{' ^ 1' if odd_overall else ''}`).\n"
                f"5. XOR the resulting {total_pos + 1}-bit codeword with `0x{post_xor:X}` and return the unsigned `int`."
            )
        witness = (
            f"def {fn_name}(data: int) -> int:\n"
            f"    data &= 0x{(1 << data_bits) - 1:X}\n"
            f"    p_pos = {p_pos!r}\n"
            f"    cw = 0\n"
            f"    d_idx = 0\n"
            f"    for pos in range(1, {total_pos + 1}):\n"
            f"        if pos not in p_pos:\n"
            f"            if (data >> d_idx) & 1:\n"
            f"                cw |= 1 << pos\n"
            f"            d_idx += 1\n"
            f"    for p in p_pos:\n"
            f"        par = 0\n"
            f"        for pos in range(1, {total_pos + 1}):\n"
            f"            if (pos & p) and ((cw >> pos) & 1):\n"
            f"                par ^= 1\n"
            f"        if par:\n"
            f"            cw |= 1 << p\n"
            f"    ov = ((cw >> 1).bit_count() & 1) ^ {1 if odd_overall else 0}\n"
            f"    cw |= ov\n"
            f"    return (cw ^ 0x{post_xor:X}) & 0x{cw_mask:X}\n"
        )
    else:
        fn_name = "secded_correct_word" if is_eval else "hamming_secded_decode"
        data_bits = rng.choice([4, 8])
        odd_overall = rng.choice([True, False])
        total_pos = 7 if data_bits == 4 else 12
        p_pos = [1, 2, 4] if data_bits == 4 else [1, 2, 4, 8]
        d_pos = [pos for pos in range(1, total_pos + 1) if pos not in p_pos]
        cw_mask = (1 << (total_pos + 1)) - 1
        in_xor = rng.randint(1, cw_mask)

        def ref_hdec(cw: int) -> list[int]:
            return _hamming_secded_decode_ref((cw ^ in_xor) & cw_mask, data_bits, odd_overall)

        # Construct 32 thorough vectors: clean codewords, single-bit flips at every position, double-bit flips
        cw_vecs: list[int] = [0, cw_mask]
        for _ in range(6):
            d = rng.getrandbits(data_bits)
            cw_vecs.append(_hamming_secded_encode_ref(d, data_bits, odd_overall) ^ in_xor)
        for bit_flip in range(total_pos + 1):
            d = rng.getrandbits(data_bits)
            cw_vecs.append((_hamming_secded_encode_ref(d, data_bits, odd_overall) ^ (1 << bit_flip)) ^ in_xor)
        while len(cw_vecs) < NUM_VECTORS:
            d = rng.getrandbits(data_bits)
            b1, b2 = rng.sample(range(total_pos + 1), 2)
            cw_vecs.append((_hamming_secded_encode_ref(d, data_bits, odd_overall) ^ (1 << b1) ^ (1 << b2)) ^ in_xor)
        tests = [{"args": [c], "expected": ref_hdec(c)} for c in cw_vecs[:NUM_VECTORS]]
        if is_eval:
            ov_kind = "odd" if odd_overall else "even"
            max_pow = 2 if data_bits == 4 else 3
            prompt = (
                f"Target signature: `def {fn_name}(cw_in: int) -> list[int]`\n"
                f"Decode & correct a {total_pos + 1}b scrambled SECDED ECC frame (`{data_bits}b` payload):\n"
                f"* Unmask: `cw = (cw_in & 0x{cw_mask:X}) ^ 0x{in_xor:X}`.\n"
                f"* Syndrome bits: for each `s = 2^e` (`e=0..{max_pow}`), XOR slots `k` in `1..{total_pos}` with `k & s != 0`; payload occupies ascending non-power-of-two slots in `1..{total_pos}`.\n"
                f"* Global slot-0 check: {ov_kind} parity across slots `1..{total_pos}` (`ov_bad = 1` on mismatch else `0`).\n"
                f"* Return `[payload, err_code]`:\n"
                f"  - `syn == 0, ov_bad == 0` -> `[extract(cw), 0]`\n"
                f"  - `syn == 0, ov_bad == 1` -> `[extract(cw), 1]`\n"
                f"  - `1 <= syn <= {total_pos}, ov_bad == 1` -> flip slot `syn`, return `[extract(cw ^ (1 << syn)), 1]`\n"
                f"  - otherwise (uncorrectable) -> `[0, 2]`."
            )
        else:
            prompt = (
                f"Implement `{fn_name}(codeword: int) -> list[int]` decoding a scrambled SECDED Hamming({total_pos + 1}, {data_bits}) codeword.\n\n"
                f"Layout:\n"
                f"  - Mask `codeword` to {total_pos + 1} bits (`& 0x{cw_mask:X}`) and XOR with descramble mask `0x{in_xor:X}` to obtain `cw`.\n"
                f"  - Parity positions: `{p_pos}` (even parity over positions `pos` in `1..{total_pos}` with `pos & p != 0`).\n"
                f"  - Data positions (LSB-first): `{d_pos}`.\n"
                f"  - Bit `0` is overall {'odd' if odd_overall else 'even'} parity over bits `1..{total_pos}`.\n\n"
                f"Decoding rules (return `[data, status]`):\n"
                f"  - Let `syn` be the OR of all `p` in `{p_pos}` whose parity check is 1; let `p_err = 1` if bit `0` disagrees with overall parity of bits `1..{total_pos}`, else `0`.\n"
                f"  - If `syn == 0` and `p_err == 0`: no error -> return `[extracted_data, 0]`.\n"
                f"  - If `syn == 0` and `p_err == 1`: overall parity bit error -> return `[extracted_data, 1]`.\n"
                f"  - If `1 <= syn <= {total_pos}` and `p_err == 1`: single-bit error at position `syn` -> flip bit `syn`, extract data, return `[corrected_data, 1]`.\n"
                f"  - Otherwise: uncorrectable multi-bit error -> return `[0, 2]`."
            )
        witness = (
            f"def {fn_name}(codeword: int) -> list[int]:\n"
            f"    p_pos = {p_pos!r}\n"
            f"    cw = (codeword & 0x{cw_mask:X}) ^ 0x{in_xor:X}\n"
            f"    syn = 0\n"
            f"    for p in p_pos:\n"
            f"        par = 0\n"
            f"        for pos in range(1, {total_pos + 1}):\n"
            f"            if (pos & p) and ((cw >> pos) & 1):\n"
            f"                par ^= 1\n"
            f"        if par:\n"
            f"            syn |= p\n"
            f"    exp_p0 = ((cw >> 1).bit_count() & 1) ^ {1 if odd_overall else 0}\n"
            f"    p_err = 1 if (cw & 1) != exp_p0 else 0\n"
            f"    def extract(w: int) -> int:\n"
            f"        out = 0\n"
            f"        di = 0\n"
            f"        for pos in range(1, {total_pos + 1}):\n"
            f"            if pos not in p_pos:\n"
            f"                if (w >> pos) & 1:\n"
            f"                    out |= 1 << di\n"
            f"                di += 1\n"
            f"        return out\n"
            f"    if syn == 0 and p_err == 0:\n"
            f"        return [extract(cw), 0]\n"
            f"    if syn == 0 and p_err == 1:\n"
            f"        return [extract(cw), 1]\n"
            f"    if 1 <= syn <= {total_pos} and p_err == 1:\n"
            f"        return [extract(cw ^ (1 << syn)), 1]\n"
            f"    return [0, 2]\n"
        )

    return {
        "id": f"sb-{split}-crc-{idx:04d}",
        "split": split,
        "family": "crc_hamming_frame_codec",
        "prompt": _make_prompt(prompt, split),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# OOD Family 1 (Held-Out): leb128_zigzag_stream_transcoder
# ---------------------------------------------------------------------------
def _gen_leb128_zigzag_stream(idx: int, rng: random.Random, split: str) -> dict[str, Any]:
    variant = idx % 2
    width = rng.choice([32, 64])
    max_bytes = 5 if width == 32 else 10
    mask_w = (1 << width) - 1
    min_s = -(1 << (width - 1))
    max_s = (1 << (width - 1)) - 1

    if variant == 0:
        fn_name = "decode_zigzag_leb128_stream"
        use_delta = rng.choice([True, False])
        in_xor = rng.randint(0, 255)

        def _enc_one(val_s: int) -> list[int]:
            zz = ((val_s << 1) ^ (val_s >> (width - 1))) & mask_w
            out = []
            while True:
                b = zz & 0x7F
                zz >>= 7
                if zz:
                    out.append((b | 0x80) ^ in_xor)
                else:
                    out.append(b ^ in_xor)
                    break
            return out

        def ref_dec(raw_bytes: list[int]) -> dict[str, Any]:
            values: list[int] = []
            i = 0
            n = len(raw_bytes)
            prev = 0
            while i < n:
                u = 0
                shift = 0
                count = 0
                done = False
                while i < n:
                    b = (raw_bytes[i] & 0xFF) ^ in_xor
                    i += 1
                    count += 1
                    if count > max_bytes:
                        return {"values": values, "status": 2}
                    payload = b & 0x7F
                    if count == max_bytes:
                        rem_bits = width - shift
                        if payload >= (1 << rem_bits):
                            return {"values": values, "status": 2}
                    u |= payload << shift
                    if (b & 0x80) == 0:
                        done = True
                        break
                    shift += 7
                if not done:
                    return {"values": values, "status": 1}
                s_val = (u >> 1) ^ -(u & 1)
                if use_delta:
                    prev = _sign_extend(prev + s_val, width)
                    values.append(prev)
                else:
                    values.append(s_val)
            return {"values": values, "status": 0}

        streams: list[list[int]] = [
            [],
            [0x00 ^ in_xor],
            [0x01 ^ in_xor],
            [0x02 ^ in_xor],
            [0x80 ^ in_xor],  # truncated
            [0x80 ^ in_xor, 0x80 ^ in_xor],  # truncated
            [0x80 ^ in_xor] * max_bytes + [0x01 ^ in_xor],  # too many bytes -> overflow
            [0x80 ^ in_xor] * (max_bytes - 1) + [0x7F ^ in_xor],  # overflow in final byte
            _enc_one(0) + _enc_one(-1) + _enc_one(1),
            _enc_one(min_s) + _enc_one(max_s),
            _enc_one(63) + _enc_one(64) + _enc_one(-64) + _enc_one(-65),
            _enc_one(12345) + [0x81 ^ in_xor],  # valid then truncated
            _enc_one(-77) + [0xFF ^ in_xor] * max_bytes,  # valid then overflow
        ]
        while len(streams) < NUM_VECTORS:
            k = rng.randint(1, 5)
            s_bytes: list[int] = []
            for _ in range(k):
                v = rng.choice([0, -1, 1, min_s, max_s, rng.randint(-100000, 100000)])
                s_bytes.extend(_enc_one(v))
            if rng.random() < 0.2:
                s_bytes.append((0x80 | rng.randint(0, 127)) ^ in_xor)
            streams.append(s_bytes)
        tests = [{"args": [st], "expected": ref_dec(st)} for st in streams[:NUM_VECTORS]]
        delta_desc = (
            f"4. Delta-reconstruct running signed {width}-bit values: start with `prev = 0`; "
            f"for each decoded signed delta `d`, set `prev = sign_extend(prev + d, {width})` and append `prev`.\n"
            if use_delta
            else "4. Append each ZigZag-decoded signed integer directly to `values`.\n"
        )
        prompt = (
            f"Implement `{fn_name}(raw_bytes: list[int]) -> dict` decoding a stream of "
            f"{width}-bit ZigZag-encoded ULEB128 varints.\n\n"
            f"Specification:\n"
            f"1. Unmask each input byte via `b = (raw_byte & 0xFF) ^ 0x{in_xor:X}`, then read ULEB128 varints sequentially (7 payload bits LSB-first, bit 7 = continuation).\n"
            f"2. Each varint may use at most `{max_bytes}` bytes; if a varint needs more than `{max_bytes}` bytes OR "
            f"on byte #{max_bytes} the 7-bit payload is `>= 2^{width - 7 * (max_bytes - 1)}`, stop immediately and return `{{'values': values, 'status': 2}}` (overflow).\n"
            f"3. If the byte stream ends while a varint still has its continuation bit set, stop and return `{{'values': values, 'status': 1}}` (truncated).\n"
            f"   ZigZag decode each unsigned `u` via `s = (u >> 1) ^ -(u & 1)`.\n"
            f"{delta_desc}"
            f"5. If all bytes are consumed cleanly, return `{{'values': values, 'status': 0}}`."
        )
        witness = (
            f"def {fn_name}(raw_bytes: list[int]) -> dict:\n"
            f"    values = []\n"
            f"    i = 0\n"
            f"    n = len(raw_bytes)\n"
            f"    prev = 0\n"
            f"    mask = 0x{mask_w:X}\n"
            f"    sign = 1 << ({width} - 1)\n"
            f"    while i < n:\n"
            f"        u = 0\n"
            f"        shift = 0\n"
            f"        cnt = 0\n"
            f"        done = False\n"
            f"        while i < n:\n"
            f"            b = (raw_bytes[i] & 0xFF) ^ 0x{in_xor:X}\n"
            f"            i += 1\n"
            f"            cnt += 1\n"
            f"            if cnt > {max_bytes}:\n"
            f"                return {{'values': values, 'status': 2}}\n"
            f"            p = b & 0x7F\n"
            f"            if cnt == {max_bytes} and p >= (1 << ({width} - shift)):\n"
            f"                return {{'values': values, 'status': 2}}\n"
            f"            u |= p << shift\n"
            f"            if (b & 0x80) == 0:\n"
            f"                done = True\n"
            f"                break\n"
            f"            shift += 7\n"
            f"        if not done:\n"
            f"            return {{'values': values, 'status': 1}}\n"
            f"        s = (u >> 1) ^ -(u & 1)\n"
            f"        if {use_delta!r}:\n"
            f"            v = (prev + s) & mask\n"
            f"            prev = v - (1 << {width}) if (v & sign) else v\n"
            f"            values.append(prev)\n"
            f"        else:\n"
            f"            values.append(s)\n"
            f"    return {{'values': values, 'status': 0}}\n"
        )
    else:
        fn_name = "encode_delta_zigzag_leb128"
        xor_mask = rng.choice([0, 0x55, 0xAA, rng.randint(1, 255)])

        def ref_enc(values: list[int]) -> list[int]:
            out: list[int] = []
            prev = 0
            for v in values:
                vs = _sign_extend(v, width)
                delta = _sign_extend(vs - prev, width)
                prev = vs
                zz = ((delta << 1) ^ (delta >> (width - 1))) & mask_w
                while True:
                    b = zz & 0x7F
                    zz >>= 7
                    if zz:
                        out.append((b | 0x80) ^ xor_mask)
                    else:
                        out.append(b ^ xor_mask)
                        break
            return out

        val_lists: list[list[int]] = [
            [],
            [0],
            [-1],
            [1],
            [min_s],
            [max_s],
            [min_s, max_s],
            [max_s, min_s],
            [0, 63, 64, -64, -65, 0],
            [100, 100, 100],
            [-1, -2, -3, -4],
        ]
        while len(val_lists) < NUM_VECTORS:
            ln = rng.randint(1, 8)
            val_lists.append(
                [rng.choice([0, -1, 1, min_s, max_s, rng.randint(-50000, 50000)]) for _ in range(ln)]
            )
        tests = [{"args": [vl], "expected": ref_enc(vl)} for vl in val_lists[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(values: list[int]) -> list[int]` encoding a list of signed {width}-bit integers "
            f"using wrapping delta + ZigZag + ULEB128 + byte XOR framing.\n\n"
            f"Specification:\n"
            f"1. Start with `prev = 0`. For each `v` in `values`, normalize `vs = sign_extend(v & 0x{mask_w:X}, {width})`.\n"
            f"2. Compute wrapping signed {width}-bit delta `d = sign_extend((vs - prev) & 0x{mask_w:X}, {width})`, then update `prev = vs`.\n"
            f"3. ZigZag-encode `d` to a {width}-bit unsigned integer: `zz = ((d << 1) ^ (d >> {width - 1})) & 0x{mask_w:X}`.\n"
            f"4. Encode `zz` as minimal ULEB128 bytes (7 bits LSB-first, bit 7 = 1 on all non-final bytes, 0 on final byte; `zz == 0` emits `[0x00]`).\n"
            f"5. XOR every emitted byte with `0x{xor_mask:X}` and return the concatenated `list[int]`."
        )
        witness = (
            f"def {fn_name}(values: list[int]) -> list[int]:\n"
            f"    mask = 0x{mask_w:X}\n"
            f"    sign = 1 << ({width} - 1)\n"
            f"    def sext(x: int) -> int:\n"
            f"        x &= mask\n"
            f"        return x - (1 << {width}) if (x & sign) else x\n"
            f"    out = []\n"
            f"    prev = 0\n"
            f"    for v in values:\n"
            f"        vs = sext(v)\n"
            f"        d = sext(vs - prev)\n"
            f"        prev = vs\n"
            f"        zz = ((d << 1) ^ (d >> ({width} - 1))) & mask\n"
            f"        while True:\n"
            f"            b = zz & 0x7F\n"
            f"            zz >>= 7\n"
            f"            if zz:\n"
            f"                out.append((b | 0x80) ^ 0x{xor_mask:X})\n"
            f"            else:\n"
            f"                out.append(b ^ 0x{xor_mask:X})\n"
            f"                break\n"
            f"    return out\n"
        )

    return {
        "id": f"sb-{split}-leb-{idx:04d}",
        "split": split,
        "family": "leb128_zigzag_stream_transcoder",
        "prompt": _make_prompt(prompt, split),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# OOD Family 2 (Held-Out): endian_bitstream_state_machine
# ---------------------------------------------------------------------------
def _gen_endian_bitstream_sm(idx: int, rng: random.Random, split: str) -> dict[str, Any]:
    variant = idx % 2
    bit_order = rng.choice(["msb_first", "lsb_first"])

    if variant == 0:
        fn_name = "parse_bitstream_packets"
        val_bits = rng.choice([8, 12, 16])
        rev_xor_const = rng.randint(1, (1 << val_bits) - 1)

        def ref_parse(data: list[int]) -> list[int]:
            bits: list[int] = []
            for b in data:
                byte = b & 0xFF
                if bit_order == "msb_first":
                    for k in range(7, -1, -1):
                        bits.append((byte >> k) & 1)
                else:
                    for k in range(8):
                        bits.append((byte >> k) & 1)
            pos = 0
            n = len(bits)

            def read_u(k: int) -> int | None:
                nonlocal pos
                if pos + k > n:
                    return None
                v = 0
                if bit_order == "msb_first":
                    for _ in range(k):
                        v = (v << 1) | bits[pos]
                        pos += 1
                else:
                    for i in range(k):
                        v |= bits[pos] << i
                        pos += 1
                return v

            out: list[int] = []
            while True:
                op = read_u(2)
                if op is None or op == 0:
                    break
                if op == 1:
                    v = read_u(val_bits)
                    if v is None:
                        break
                    out.append(v)
                elif op == 2:
                    cnt = read_u(3)
                    v = read_u(val_bits)
                    if cnt is None or v is None:
                        break
                    out.extend([v] * (cnt + 1))
                else:
                    v = read_u(val_bits)
                    if v is None:
                        break
                    rev_v = _bit_reverse(v, val_bits)
                    prev = out[-1] if out else 0
                    out.append(rev_v ^ prev ^ rev_xor_const)
            return out

        byte_streams: list[list[int]] = [
            [],
            [0x00],
            [0xFF],
            [0x55],
            [0xAA],
            [0x00, 0xFF, 0x00],
            [0xFF, 0xFF, 0xFF, 0xFF],
        ]
        while len(byte_streams) < NUM_VECTORS:
            ln = rng.randint(1, 10)
            byte_streams.append([rng.randint(0, 255) for _ in range(ln)])
        tests = [{"args": [bs], "expected": ref_parse(bs)} for bs in byte_streams[:NUM_VECTORS]]
        order_desc = (
            "MSB-first: bits of each byte are read from bit 7 down to bit 0, and each `k`-bit unsigned field is assembled MSB-first"
            if bit_order == "msb_first"
            else "LSB-first: bits of each byte are read from bit 0 up to bit 7, and each `k`-bit unsigned field is assembled LSB-first"
        )
        prompt = (
            f"Implement `{fn_name}(data: list[int]) -> list[int]` implementing a `{bit_order}` bitstream packet state machine.\n\n"
            f"Bit ordering: {order_desc}.\n\n"
            f"Packet loop (repeat until STOP or insufficient bits remain for the next opcode or its payload):\n"
            f"1. Read a 2-bit unsigned `opcode`:\n"
            f"   - `0` (STOP): halt and return all emitted values.\n"
            f"   - `1` (LITERAL): read a {val_bits}-bit unsigned value `v`; append `v`.\n"
            f"   - `2` (REPEAT): read a 3-bit unsigned `cnt`, then a {val_bits}-bit unsigned `v`; append `v` repeated `cnt + 1` times.\n"
            f"   - `3` (REV_XOR): read a {val_bits}-bit unsigned `v`, reverse its {val_bits} bits to get `rev_v`, "
            f"XOR with the last emitted value (or `0` if none yet) and with constant `0x{rev_xor_const:X}`, and append the result.\n"
            f"2. If a read runs past the end of `data`, halt cleanly without emitting a partial packet and return the list so far."
        )
        witness = (
            f"def {fn_name}(data: list[int]) -> list[int]:\n"
            f"    bits = []\n"
            f"    for b in data:\n"
            f"        byte = b & 0xFF\n"
            f"        if {bit_order!r} == 'msb_first':\n"
            f"            for k in range(7, -1, -1):\n"
            f"                bits.append((byte >> k) & 1)\n"
            f"        else:\n"
            f"            for k in range(8):\n"
            f"                bits.append((byte >> k) & 1)\n"
            f"    pos = 0\n"
            f"    n = len(bits)\n"
            f"    out = []\n"
            f"    while True:\n"
            f"        if pos + 2 > n:\n"
            f"            break\n"
            f"        if {bit_order!r} == 'msb_first':\n"
            f"            op = (bits[pos] << 1) | bits[pos + 1]\n"
            f"        else:\n"
            f"            op = bits[pos] | (bits[pos + 1] << 1)\n"
            f"        pos += 2\n"
            f"        if op == 0:\n"
            f"            break\n"
            f"        if op == 1:\n"
            f"            if pos + {val_bits} > n:\n"
            f"                break\n"
            f"            v = 0\n"
            f"            if {bit_order!r} == 'msb_first':\n"
            f"                for _ in range({val_bits}):\n"
            f"                    v = (v << 1) | bits[pos]\n"
            f"                    pos += 1\n"
            f"            else:\n"
            f"                for i in range({val_bits}):\n"
            f"                    v |= bits[pos] << i\n"
            f"                    pos += 1\n"
            f"            out.append(v)\n"
            f"        elif op == 2:\n"
            f"            if pos + 3 + {val_bits} > n:\n"
            f"                break\n"
            f"            cnt = 0\n"
            f"            if {bit_order!r} == 'msb_first':\n"
            f"                for _ in range(3):\n"
            f"                    cnt = (cnt << 1) | bits[pos]\n"
            f"                    pos += 1\n"
            f"                v = 0\n"
            f"                for _ in range({val_bits}):\n"
            f"                    v = (v << 1) | bits[pos]\n"
            f"                    pos += 1\n"
            f"            else:\n"
            f"                for i in range(3):\n"
            f"                    cnt |= bits[pos] << i\n"
            f"                    pos += 1\n"
            f"                v = 0\n"
            f"                for i in range({val_bits}):\n"
            f"                    v |= bits[pos] << i\n"
            f"                    pos += 1\n"
            f"            out.extend([v] * (cnt + 1))\n"
            f"        else:\n"
            f"            if pos + {val_bits} > n:\n"
            f"                break\n"
            f"            v = 0\n"
            f"            if {bit_order!r} == 'msb_first':\n"
            f"                for _ in range({val_bits}):\n"
            f"                    v = (v << 1) | bits[pos]\n"
            f"                    pos += 1\n"
            f"            else:\n"
            f"                for i in range({val_bits}):\n"
            f"                    v |= bits[pos] << i\n"
            f"                    pos += 1\n"
            f"            rv = 0\n"
            f"            tmp = v\n"
            f"            for _ in range({val_bits}):\n"
            f"                rv = (rv << 1) | (tmp & 1)\n"
            f"                tmp >>= 1\n"
            f"            out.append(rv ^ (out[-1] if out else 0) ^ 0x{rev_xor_const:X})\n"
            f"    return out\n"
        )
    else:
        fn_name = "pack_mixed_endian_records"
        val_bytes = rng.choice([2, 4])
        val_bits = val_bytes * 8
        val_mask = (1 << val_bits) - 1
        pad_bit = rng.choice([0, 1])
        byte_xor = rng.randint(1, 255)

        def _bswap(v: int) -> int:
            out = 0
            for i in range(val_bytes):
                out = (out << 8) | ((v >> (8 * i)) & 0xFF)
            return out

        def ref_pack(records: list[list[int]]) -> list[int]:
            bits: list[int] = []

            def emit(v: int, k: int) -> None:
                if bit_order == "msb_first":
                    for i in range(k - 1, -1, -1):
                        bits.append((v >> i) & 1)
                else:
                    for i in range(k):
                        bits.append((v >> i) & 1)

            for rec in records:
                tag = rec[0] & 0x3
                val = rec[1] & val_mask
                if tag & 1:
                    val = _bswap(val)
                emit(tag, 2)
                emit(val, val_bits)

            while len(bits) % 8 != 0:
                bits.append(pad_bit)

            out: list[int] = []
            for start in range(0, len(bits), 8):
                chunk = bits[start : start + 8]
                byte = 0
                if bit_order == "msb_first":
                    for b in chunk:
                        byte = (byte << 1) | b
                else:
                    for i, b in enumerate(chunk):
                        byte |= b << i
                out.append(byte ^ byte_xor)
            return out

        rec_lists: list[list[list[int]]] = [
            [],
            [[0, 0]],
            [[1, 0]],
            [[0, val_mask]],
            [[1, val_mask]],
            [[1, 0x0102 if val_bytes == 2 else 0x01020304]],
            [[2, 0x80FF if val_bytes == 2 else 0x80FF00AA], [3, 0x1234 if val_bytes == 2 else 0x12345678]],
            [[0, 1], [1, 1], [2, 1], [3, 1]],
        ]
        while len(rec_lists) < NUM_VECTORS:
            ln = rng.randint(1, 5)
            rec_lists.append([[rng.randint(0, 3), rng.getrandbits(val_bits)] for _ in range(ln)])
        tests = [{"args": [rl], "expected": ref_pack(rl)} for rl in rec_lists[:NUM_VECTORS]]
        order_desc = (
            "MSB-first (emit fields from MSB to LSB; pack each group of 8 bits into a byte with first bit at bit 7)"
            if bit_order == "msb_first"
            else "LSB-first (emit fields from LSB to MSB; pack each group of 8 bits into a byte with first bit at bit 0)"
        )
        prompt = (
            f"Implement `{fn_name}(records: list[list[int]]) -> list[int]` packing mixed-endian tagged records into a `{bit_order}` bitstream.\n\n"
            f"Specification:\n"
            f"1. Bit order: {order_desc}.\n"
            f"2. Each record is `[tag, value]`. Mask `tag` to 2 bits (`& 3`) and `value` to {val_bits} bits (`& 0x{val_mask:X}`).\n"
            f"3. If `tag & 1 == 1`, byte-swap the {val_bytes}-byte `value` (reverse the order of its {val_bytes} bytes).\n"
            f"4. Emit the 2-bit `tag` followed immediately by the {val_bits}-bit (possibly byte-swapped) `value` into the continuous bit buffer.\n"
            f"5. If the total bit count is not a multiple of 8, pad the end of the bit buffer with `{pad_bit}`-bits to the next byte boundary.\n"
            f"6. Convert the padded bit buffer into `list[int]` of bytes (`0..255`), XOR each byte with `0x{byte_xor:X}`, and return it (empty input returns `[]`)."
        )
        witness = (
            f"def {fn_name}(records: list[list[int]]) -> list[int]:\n"
            f"    bits = []\n"
            f"    def emit(v: int, k: int) -> None:\n"
            f"        if {bit_order!r} == 'msb_first':\n"
            f"            for i in range(k - 1, -1, -1):\n"
            f"                bits.append((v >> i) & 1)\n"
            f"        else:\n"
            f"            for i in range(k):\n"
            f"                bits.append((v >> i) & 1)\n"
            f"    for rec in records:\n"
            f"        tag = rec[0] & 3\n"
            f"        val = rec[1] & 0x{val_mask:X}\n"
            f"        if tag & 1:\n"
            f"            sw = 0\n"
            f"            for i in range({val_bytes}):\n"
            f"                sw = (sw << 8) | ((val >> (8 * i)) & 0xFF)\n"
            f"            val = sw\n"
            f"        emit(tag, 2)\n"
            f"        emit(val, {val_bits})\n"
            f"    while len(bits) % 8 != 0:\n"
            f"        bits.append({pad_bit})\n"
            f"    out = []\n"
            f"    for s in range(0, len(bits), 8):\n"
            f"        ch = bits[s : s + 8]\n"
            f"        byte = 0\n"
            f"        if {bit_order!r} == 'msb_first':\n"
            f"            for b in ch:\n"
            f"                byte = (byte << 1) | b\n"
            f"        else:\n"
            f"            for i, b in enumerate(ch):\n"
            f"                byte |= b << i\n"
            f"        out.append(byte ^ 0x{byte_xor:X})\n"
            f"    return out\n"
        )

    return {
        "id": f"sb-{split}-bsm-{idx:04d}",
        "split": split,
        "family": "endian_bitstream_state_machine",
        "prompt": _make_prompt(prompt, split),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# General Anchor Family (40 held-out eval items: 20 coding + 20 discrete math)
# ---------------------------------------------------------------------------
def _gen_general_anchor(idx: int, rng: random.Random) -> dict[str, Any]:
    kind = idx % 8

    if kind == 0:
        # Interval union total covered length with optional gap merge threshold
        fn_name = "merged_interval_coverage"
        gap_tol = rng.randint(0, 15)

        def ref_iv(intervals: list[list[int]]) -> int:
            clean = sorted((min(a, b), max(a, b)) for a, b in intervals if a != b)
            if not clean:
                return 0
            cur_l, cur_r = clean[0]
            total = 0
            for lo, hi in clean[1:]:
                if lo <= cur_r + gap_tol:
                    cur_r = max(cur_r, hi)
                else:
                    total += cur_r - cur_l
                    cur_l, cur_r = lo, hi
            return total + (cur_r - cur_l)

        cases: list[list[list[int]]] = [
            [],
            [[5, 5]],
            [[0, 10]],
            [[10, 0]],
            [[0, 5], [5, 10]],
            [[0, 5], [5 + gap_tol, 10]],
            [[0, 5], [5 + gap_tol + 1, 10]],
            [[-10, -2], [-5, 3], [10, 12]],
        ]
        while len(cases) < NUM_VECTORS:
            ln = rng.randint(1, 8)
            cases.append([[rng.randint(-50, 50), rng.randint(-50, 50)] for _ in range(ln)])
        tests = [{"args": [c], "expected": ref_iv(c)} for c in cases[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(intervals: list[list[int]]) -> int`.\n\n"
            f"Each element `[a, b]` represents the half-open interval `[min(a, b), max(a, b))` (ignore empty intervals where `a == b`). "
            f"Merge any two intervals whose gap is at most `{gap_tol}` (i.e., `next_start <= cur_end + {gap_tol}`), "
            f"and return the total length covered by the merged intervals."
        )
        witness = (
            f"def {fn_name}(intervals: list[list[int]]) -> int:\n"
            f"    clean = sorted((min(a, b), max(a, b)) for a, b in intervals if a != b)\n"
            f"    if not clean:\n"
            f"        return 0\n"
            f"    cl, cr = clean[0]\n"
            f"    tot = 0\n"
            f"    for lo, hi in clean[1:]:\n"
            f"        if lo <= cr + {gap_tol}:\n"
            f"            if hi > cr:\n"
            f"                cr = hi\n"
            f"        else:\n"
            f"            tot += cr - cl\n"
            f"            cl, cr = lo, hi\n"
            f"    return tot + (cr - cl)\n"
        )
    elif kind == 1:
        # Sliding window maximums with fixed window size k
        fn_name = "sliding_window_max"
        win_k = rng.randint(2, 9)

        def ref_swm(nums: list[int]) -> list[int]:
            if not nums or win_k <= 0 or len(nums) < win_k:
                return []
            return [max(nums[i : i + win_k]) for i in range(len(nums) - win_k + 1)]

        cases_1: list[list[int]] = [
            [],
            [1],
            [5] * (win_k - 1),
            [5] * win_k,
            list(range(10)),
            list(range(10, 0, -1)),
            [-10, -2, -5, -1, -20, -3],
        ]
        while len(cases_1) < NUM_VECTORS:
            ln = rng.randint(0, 16)
            cases_1.append([rng.randint(-100, 100) for _ in range(ln)])
        tests = [{"args": [c], "expected": ref_swm(c)} for c in cases_1[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(nums: list[int]) -> list[int]` returning the maximum of every contiguous "
            f"subarray of length `{win_k}` in `nums` (return `[]` if `len(nums) < {win_k}`)."
        )
        witness = (
            f"def {fn_name}(nums: list[int]) -> list[int]:\n"
            f"    if len(nums) < {win_k}:\n"
            f"        return []\n"
            f"    return [max(nums[i : i + {win_k}]) for i in range(len(nums) - {win_k} + 1)]\n"
        )
    elif kind == 2:
        # Weighted edit distance (insert/delete/substitute costs)
        fn_name = "weighted_edit_distance"
        c_ins = rng.randint(1, 3)
        c_del = rng.randint(1, 3)
        c_sub = rng.randint(2, 5)

        def ref_ed(a: str, b: str) -> int:
            m, n = len(a), len(b)
            dp = [j * c_ins for j in range(n + 1)]
            for i in range(1, m + 1):
                prev_diag = dp[0]
                dp[0] = i * c_del
                for j in range(1, n + 1):
                    saved = dp[j]
                    sub_cost = prev_diag + (0 if a[i - 1] == b[j - 1] else c_sub)
                    dp[j] = min(dp[j] + c_del, dp[j - 1] + c_ins, sub_cost)
                    prev_diag = saved
            return dp[n]

        alphabet = "abcd"
        str_pairs = [("", ""), ("", "abc"), ("abc", ""), ("aaa", "aaa"), ("abcd", "dcba"), ("ab", "ba")]
        while len(str_pairs) < NUM_VECTORS:
            s1 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
            s2 = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
            str_pairs.append((s1, s2))
        tests = [{"args": [a, b], "expected": ref_ed(a, b)} for a, b in str_pairs[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(a: str, b: str) -> int` computing the minimum cost to transform string `a` into string `b` "
            f"using character insertion (cost `{c_ins}`), deletion (cost `{c_del}`), and substitution of different characters (cost `{c_sub}`)."
        )
        witness = (
            f"def {fn_name}(a: str, b: str) -> int:\n"
            f"    m, n = len(a), len(b)\n"
            f"    dp = [j * {c_ins} for j in range(n + 1)]\n"
            f"    for i in range(1, m + 1):\n"
            f"        pd = dp[0]\n"
            f"        dp[0] = i * {c_del}\n"
            f"        for j in range(1, n + 1):\n"
            f"            sv = dp[j]\n"
            f"            dp[j] = min(dp[j] + {c_del}, dp[j - 1] + {c_ins}, pd + (0 if a[i - 1] == b[j - 1] else {c_sub}))\n"
            f"            pd = sv\n"
            f"    return dp[n]\n"
        )
    elif kind == 3:
        # Next greater element distance sum with threshold delta
        fn_name = "next_greater_distance_sum"
        delta = rng.randint(1, 8)

        def ref_nge(nums: list[int]) -> int:
            total = 0
            n = len(nums)
            for i in range(n):
                for j in range(i + 1, n):
                    if nums[j] >= nums[i] + delta:
                        total += j - i
                        break
            return total

        cases_3: list[list[int]] = [[], [1], [0, delta, 2 * delta], [4, 3, 2, 1], [2, 2, 2], [3, 1, 2, 3 + delta]]
        while len(cases_3) < NUM_VECTORS:
            cases_3.append([rng.randint(-20, 20) for _ in range(rng.randint(1, 14))])
        tests = [{"args": [c], "expected": ref_nge(c)} for c in cases_3[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(nums: list[int]) -> int`. "
            f"For each index `i`, let `d[i] = j - i` where `j > i` is the smallest index with `nums[j] >= nums[i] + {delta}`, "
            f"or `0` if no such `j` exists. Return `sum(d)`."
        )
        witness = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    tot = 0\n"
            f"    n = len(nums)\n"
            f"    for i in range(n):\n"
            f"        for j in range(i + 1, n):\n"
            f"            if nums[j] >= nums[i] + {delta}:\n"
            f"                tot += j - i\n"
            f"                break\n"
            f"    return tot\n"
        )
    elif kind == 4:
        # Discrete math: linear recurrence mod prime
        fn_name = "linear_recurrence_mod"
        mod_p = rng.choice([1000000007, 998244353, 1000003])
        ca = rng.randint(2, 9)
        cb = rng.randint(1, 9)
        x0 = rng.randint(0, 5)
        x1 = rng.randint(1, 7)

        def ref_rec(n: int) -> int:
            if n == 0:
                return x0 % mod_p
            if n == 1:
                return x1 % mod_p
            a, b = x0 % mod_p, x1 % mod_p
            for _ in range(2, n + 1):
                a, b = b, (ca * b + cb * a) % mod_p
            return b

        ns = [0, 1, 2, 3, 4, 5, 10, 25, 50, 100] + [rng.randint(0, 250) for _ in range(NUM_VECTORS - 10)]
        tests = [{"args": [n], "expected": ref_rec(n)} for n in ns[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(n: int) -> int` computing `x_n mod {mod_p}` for `n >= 0`, "
            f"where `x_0 = {x0}`, `x_1 = {x1}`, and `x_k = ({ca} * x_{{k-1}} + {cb} * x_{{k-2}}) mod {mod_p}` for `k >= 2`."
        )
        witness = (
            f"def {fn_name}(n: int) -> int:\n"
            f"    p = {mod_p}\n"
            f"    if n == 0:\n"
            f"        return {x0} % p\n"
            f"    if n == 1:\n"
            f"        return {x1} % p\n"
            f"    a, b = {x0} % p, {x1} % p\n"
            f"    for _ in range(2, n + 1):\n"
            f"        a, b = b, ({ca} * b + {cb} * a) % p\n"
            f"    return b\n"
        )
    elif kind == 5:
        # Discrete math: modular inverse or -1 if not coprime
        fn_name = "safe_mod_inverse"
        mod_m = rng.choice([256, 360, 1000, 1009, 4096, 65521])

        def ref_inv(a: int) -> int:
            a %= mod_m
            try:
                return pow(a, -1, mod_m)
            except ValueError:
                return -1

        vals = [0, 1, -1, 2, mod_m, mod_m - 1, mod_m + 1, -mod_m + 1] + [
            rng.randint(-5000, 5000) for _ in range(NUM_VECTORS - 8)
        ]
        tests = [{"args": [v], "expected": ref_inv(v)} for v in vals[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(a: int) -> int` returning the unique integer `x` in `0..{mod_m - 1}` "
            f"such that `(a * x) % {mod_m} == 1`, or `-1` if `gcd(a, {mod_m}) != 1`."
        )
        witness = (
            f"def {fn_name}(a: int) -> int:\n"
            f"    try:\n"
            f"        return pow(a % {mod_m}, -1, {mod_m})\n"
            f"    except ValueError:\n"
            f"        return -1\n"
        )
    elif kind == 6:
        # Discrete math: Euler's totient window sum
        fn_name = "euler_totient_window"
        span = rng.randint(1, 10)

        def _phi(x: int) -> int:
            if x <= 0:
                return 0
            res = x
            tmp = x
            d = 2
            while d * d <= tmp:
                if tmp % d == 0:
                    while tmp % d == 0:
                        tmp //= d
                    res -= res // d
                d += 1
            if tmp > 1:
                res -= res // tmp
            return res

        def ref_phi(n: int) -> int:
            if n <= 0:
                return 0
            return sum(_phi(k) for k in range(max(1, n - span + 1), n + 1))

        vals = [0, -5, 1, 2, 3, 4, 6, 12, 17, 36, 97, 100, 1024] + [
            rng.randint(1, 5000) for _ in range(NUM_VECTORS - 13)
        ]
        tests = [{"args": [v], "expected": ref_phi(v)} for v in vals[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(n: int) -> int` returning `sum(phi(k) for k in range(max(1, n - {span - 1}), n + 1))` "
            f"where `phi(k)` is Euler's totient function, or `0` if `n <= 0`."
        )
        witness = (
            f"def {fn_name}(n: int) -> int:\n"
            f"    if n <= 0:\n"
            f"        return 0\n"
            f"    def phi(x: int) -> int:\n"
            f"        res, tmp, d = x, x, 2\n"
            f"        while d * d <= tmp:\n"
            f"            if tmp % d == 0:\n"
            f"                while tmp % d == 0:\n"
            f"                    tmp //= d\n"
            f"                res -= res // d\n"
            f"            d += 1\n"
            f"        if tmp > 1:\n"
            f"            res -= res // tmp\n"
            f"        return res\n"
            f"    return sum(phi(k) for k in range(max(1, n - {span - 1}), n + 1))\n"
        )
    else:
        # Discrete math: Horner polynomial eval mod p
        fn_name = "poly_eval_mod"
        mod_p = rng.choice([1000000007, 998244353, 65521, 1000003, 10007, 999983, 104729, 524287])

        def ref_poly(coeffs: list[int], x: int) -> int:
            acc = 0
            xv = x % mod_p
            for c in reversed(coeffs):
                acc = (acc * xv + c) % mod_p
            return acc

        poly_cases: list[tuple[list[int], int]] = [
            ([], 0),
            ([], 5),
            ([7], 0),
            ([1, 2, 3], 0),
            ([1, 2, 3], 1),
            ([1, 2, 3], -1),
            ([-5, 0, 1], 10),
        ]
        while len(poly_cases) < NUM_VECTORS:
            deg = rng.randint(1, 8)
            poly_cases.append(([rng.randint(-1000, 1000) for _ in range(deg)], rng.randint(-1000, 1000)))
        tests = [{"args": [c, x], "expected": ref_poly(c, x)} for c, x in poly_cases[:NUM_VECTORS]]
        prompt = (
            f"Implement `{fn_name}(coeffs: list[int], x: int) -> int` evaluating the polynomial "
            f"`sum(coeffs[i] * x^i for i in range(len(coeffs))) mod {mod_p}` (returning `0` for an empty list, "
            f"and always returning a canonical value in `0..{mod_p - 1}`)."
        )
        witness = (
            f"def {fn_name}(coeffs: list[int], x: int) -> int:\n"
            f"    acc = 0\n"
            f"    xv = x % {mod_p}\n"
            f"    for c in reversed(coeffs):\n"
            f"        acc = (acc * xv + c) % {mod_p}\n"
            f"    return acc\n"
        )

    return {
        "id": f"sb-general_anchor-{idx:04d}",
        "split": "general_anchor",
        "family": "general_anchor",
        "prompt": _make_prompt(prompt, "general_anchor"),
        "verifier_spec": {"fn_name": fn_name, "tests": tests},
        "witness": witness,
    }


def _max_5gram_jaccard(train_texts: list[str], eval_texts: list[str]) -> float:
    def _ngrams(s: str) -> set[tuple[str, ...]]:
        toks = s.lower().split()
        if len(toks) < 5:
            return {tuple(toks)} if toks else set()
        return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}

    train_sets = [_ngrams(t) for t in train_texts]
    best = 0.0
    for et in eval_texts:
        es = _ngrams(et)
        if not es:
            continue
        for ts in train_sets:
            inter = len(es & ts)
            if inter:
                j = inter / len(es | ts)
                if j > best:
                    best = j
    return best


def build_datasets(
    train_out: Path,
    eval_out: Path,
    *,
    train_per_id_family: int = 140,
    eval_per_id_family: int = 30,
    eval_per_ood_family: int = 40,
    eval_general_anchors: int = 40,
    train_seed: int = 20261214,
    eval_seed: int = 20269999,
    workers: int = 16,
) -> dict[str, Any]:
    """Generate, 32/32 witness-verify, strip witnesses, and save train + eval JSONLs."""
    rng_train = random.Random(train_seed)
    rng_eval = random.Random(eval_seed)

    id_generators = [
        _gen_packed_wire_header_codec,
        _gen_branchless_bitmask_transform,
        _gen_qformat_alu,
        _gen_crc_hamming_frame_codec,
    ]
    ood_generators = [
        _gen_leb128_zigzag_stream,
        _gen_endian_bitstream_sm,
    ]

    seen_hashes: set[str] = set()

    def _next_unique(gen_fn: Any, base_idx: int, rng_obj: random.Random, split_name: str | None) -> dict[str, Any]:
        for _attempt in range(64):
            cand = gen_fn(base_idx, rng_obj, split_name) if split_name is not None else gen_fn(base_idx, rng_obj)
            h = hashlib.sha256(cand["prompt"][1]["content"].encode("utf-8")).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                return cand
        raise RuntimeError(f"Failed to generate unique prompt for {gen_fn.__name__} idx={base_idx}")

    train_items: list[dict[str, Any]] = []
    for gen in id_generators:
        for i in range(train_per_id_family):
            train_items.append(_next_unique(gen, i, rng_train, "train"))

    eval_items: list[dict[str, Any]] = []
    for gen in id_generators:
        for i in range(eval_per_id_family):
            eval_items.append(_next_unique(gen, 1000 + i, rng_eval, "id_bit"))
    for gen in ood_generators:
        for i in range(eval_per_ood_family):
            eval_items.append(_next_unique(gen, 2000 + i, rng_eval, "ood_bit"))
    for i in range(eval_general_anchors):
        eval_items.append(_next_unique(_gen_general_anchor, 3000 + i, rng_eval, None))

    # Assert exact 32 vectors per item and disjoint prompts between train & eval
    all_items = train_items + eval_items
    for it in all_items:
        n_tests = len(it["verifier_spec"]["tests"])
        if n_tests != NUM_VECTORS:
            raise AssertionError(f"{it['id']} has {n_tests} vectors, expected {NUM_VECTORS}")

    train_hashes = {hashlib.sha256(it["prompt"][1]["content"].encode("utf-8")).hexdigest() for it in train_items}
    eval_hashes = {hashlib.sha256(it["prompt"][1]["content"].encode("utf-8")).hexdigest() for it in eval_items}
    overlap = train_hashes & eval_hashes
    if overlap:
        raise AssertionError(f"Train/eval prompt overlap detected: {len(overlap)} colliding prompts")

    max_jacc_full = _max_5gram_jaccard(
        [f"{it['prompt'][0]['content']} {it['prompt'][1]['content']}" for it in train_items],
        [f"{it['prompt'][0]['content']} {it['prompt'][1]['content']}" for it in eval_items],
    )
    max_jacc_user = _max_5gram_jaccard(
        [it["prompt"][1]["content"] for it in train_items],
        [it["prompt"][1]["content"] for it in eval_items],
    )
    if max_jacc_full >= 0.05 or max_jacc_user >= 0.05:
        raise AssertionError(
            f"Train/eval 5-gram Jaccard too high: full={max_jacc_full:.4f}, user={max_jacc_user:.4f} (must be < 0.05)"
        )

    # Verify all reference witnesses pass 32/32 inside the hardened verifier subprocess
    witness_responses = [f"```python\n{it['witness']}\n```" for it in all_items]
    verifications = verify_batch(all_items, witness_responses, max_workers=workers)
    failures = [
        (it["id"], v)
        for it, v in zip(all_items, verifications, strict=True)
        if v["strict_pass"] != 1 or v["passed_vectors"] != NUM_VECTORS
    ]
    if failures:
        first_id, first_ver = failures[0]
        raise RuntimeError(f"{len(failures)} witness verification failure(s); first={first_id}: {first_ver}")

    # Strip witnesses strictly before saving
    def _strip_and_write(items: list[dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for it in items:
                clean = {k: v for k, v in it.items() if k != "witness"}
                assert "witness" not in clean
                fh.write(json.dumps(clean) + "\n")

    _strip_and_write(train_items, train_out)
    _strip_and_write(eval_items, eval_out)

    by_family_train: dict[str, int] = {}
    for it in train_items:
        by_family_train[it["family"]] = by_family_train.get(it["family"], 0) + 1
    by_split_eval: dict[str, int] = {}
    by_family_eval: dict[str, int] = {}
    for it in eval_items:
        by_split_eval[it["split"]] = by_split_eval.get(it["split"], 0) + 1
        by_family_eval[it["family"]] = by_family_eval.get(it["family"], 0) + 1

    return {
        "train_count": len(train_items),
        "eval_count": len(eval_items),
        "vectors_per_item": NUM_VECTORS,
        "witness_verified_32_of_32": len(all_items),
        "train_eval_overlap": 0,
        "max_5gram_jaccard_full": round(max_jacc_full, 6),
        "max_5gram_jaccard_user": round(max_jacc_user, 6),
        "train_by_family": by_family_train,
        "eval_by_split": by_split_eval,
        "eval_by_family": by_family_eval,
        "train_out": str(train_out),
        "eval_out": str(eval_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SiliconBit-Bench train and held-out eval JSONL datasets.")
    parser.add_argument("--train-out", type=Path, default=Path("/tmp/siliconbit_train.jsonl"))
    parser.add_argument("--eval-out", type=Path, default=Path("/tmp/siliconbit_eval.jsonl"))
    parser.add_argument("--train-per-id-family", type=int, default=140)
    parser.add_argument("--eval-per-id-family", type=int, default=30)
    parser.add_argument("--eval-per-ood-family", type=int, default=40)
    parser.add_argument("--eval-general-anchors", type=int, default=40)
    parser.add_argument("--train-seed", type=int, default=20261214)
    parser.add_argument("--eval-seed", type=int, default=20269999)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    summary = build_datasets(
        args.train_out,
        args.eval_out,
        train_per_id_family=args.train_per_id_family,
        eval_per_id_family=args.eval_per_id_family,
        eval_per_ood_family=args.eval_per_ood_family,
        eval_general_anchors=args.eval_general_anchors,
        train_seed=args.train_seed,
        eval_seed=args.eval_seed,
        workers=args.workers,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
