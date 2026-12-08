#!/usr/bin/env python3
"""llm-vram-offload: plan how to run a local LLM that is bigger than your VRAM.

Splits a model between GPU VRAM, system RAM and disk, prints llama.cpp and
Ollama commands, swap commands and an honest tokens/s estimate.

Python 3.9+, standard library only. The same calculation is implemented in
src/calc.js for the web calculator; tests/vectors.json keeps both in sync.

Subcommands:
  plan       compute a placement and print the commands
  detect     read GPUs (nvidia-smi), RAM (/proc/meminfo) and free disk
  gguf-info  parse a GGUF header (works on a partial download too)
  swap       print (or --apply) the commands to add a Linux swap file
  models     list the built-in model catalogue
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

__version__ = "1.0.0"

GIB = 1024 ** 3
MIB = 1024 ** 2
GB = 1000 ** 3

HERE = Path(__file__).resolve().parent
PROJECT_URL = "https://github.com/acl-cloud/llm-vram-offload"
WEB_URL = "https://acl-cloud.github.io/llm-vram-offload/"
SERVER_URL = "https://aclclouds.com/en/vps/llm?utm_source=github&utm_campaign=llm-vram-offload"

# ---------------------------------------------------------------------------
# Hardware constants. This dict must stay identical to data/hardware.json
# (checked by tests/test_offload.py). The web calculator reads the JSON file.
# ---------------------------------------------------------------------------
HARDWARE: Dict[str, Any] = {
    "version": 1,
    "gpu_margin_gib": 1.0,
    "os_reserve_gib": 2.0,
    "ubatch": 512,
    "kv_bytes_per_elem": {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625},
    "efficiency": {"gpu": [0.55, 0.8], "ram": [0.5, 0.75]},
    "disk_gbs": {"nvme": [1.5, 5.0], "sata": [0.3, 0.5], "hdd": [0.05, 0.15]},
    "ram_types": [
        {"id": "ddr4-2ch", "label": "DDR4-3200, dual channel", "gbs": 51.2},
        {"id": "ddr5-2ch", "label": "DDR5-5600, dual channel", "gbs": 89.6},
        {"id": "ddr5-6400-2ch", "label": "DDR5-6400, dual channel", "gbs": 102.4},
        {"id": "ddr4-4ch", "label": "DDR4-3200, quad channel", "gbs": 102.4},
        {"id": "ddr5-4ch", "label": "DDR5-5600, quad channel", "gbs": 179.2},
        {"id": "ddr5-8ch", "label": "DDR5-4800, 8 channels (server)", "gbs": 307.2},
        {"id": "ddr5-12ch", "label": "DDR5-4800, 12 channels (server)", "gbs": 460.8},
    ],
    "gpus": [
        {"id": "rtx3060-12", "label": "GeForce RTX 3060 12 GB", "vram_gib": 12, "gbs": 360},
        {"id": "rtx3080-10", "label": "GeForce RTX 3080 10 GB", "vram_gib": 10, "gbs": 760},
        {"id": "rtx3090", "label": "GeForce RTX 3090 24 GB", "vram_gib": 24, "gbs": 936},
        {"id": "rtx4060", "label": "GeForce RTX 4060 8 GB", "vram_gib": 8, "gbs": 272},
        {"id": "rtx4060ti-16", "label": "GeForce RTX 4060 Ti 16 GB", "vram_gib": 16, "gbs": 288},
        {"id": "rtx4070", "label": "GeForce RTX 4070 12 GB", "vram_gib": 12, "gbs": 504},
        {"id": "rtx4070tis", "label": "GeForce RTX 4070 Ti SUPER 16 GB", "vram_gib": 16, "gbs": 672},
        {"id": "rtx4080", "label": "GeForce RTX 4080 16 GB", "vram_gib": 16, "gbs": 717},
        {"id": "rtx4090", "label": "GeForce RTX 4090 24 GB", "vram_gib": 24, "gbs": 1008},
        {"id": "rtx5060ti-16", "label": "GeForce RTX 5060 Ti 16 GB", "vram_gib": 16, "gbs": 448},
        {"id": "rtx5070", "label": "GeForce RTX 5070 12 GB", "vram_gib": 12, "gbs": 672},
        {"id": "rtx5070ti", "label": "GeForce RTX 5070 Ti 16 GB", "vram_gib": 16, "gbs": 896},
        {"id": "rtx5080", "label": "GeForce RTX 5080 16 GB", "vram_gib": 16, "gbs": 960},
        {"id": "rtx5090", "label": "GeForce RTX 5090 32 GB", "vram_gib": 32, "gbs": 1792},
        {"id": "rtxa6000", "label": "RTX A6000 48 GB", "vram_gib": 48, "gbs": 768},
        {"id": "rtx6000ada", "label": "RTX 6000 Ada 48 GB", "vram_gib": 48, "gbs": 960},
        {"id": "rtxpro6000", "label": "RTX PRO 6000 Blackwell 96 GB", "vram_gib": 96, "gbs": 1792},
        {"id": "rx7900xtx", "label": "Radeon RX 7900 XTX 24 GB", "vram_gib": 24, "gbs": 960},
        {"id": "rx9070xt", "label": "Radeon RX 9070 XT 16 GB", "vram_gib": 16, "gbs": 640},
    ],
    "quant_bpw": {
        "Q2_K": 3.17, "Q3_K_M": 4.0, "Q4_0": 4.64, "IQ4_XS": 4.25, "MXFP4": 4.25,
        "Q4_K_M": 4.9, "Q5_K_M": 5.7, "Q6_K": 6.57, "Q8_0": 8.51, "F16": 16.0, "BF16": 16.0,
    },
}

KV_TYPES = ("f16", "q8_0", "q4_0")
DISK_TYPES = ("nvme", "sata", "hdd")

# ---------------------------------------------------------------------------
# GGUF parsing
# ---------------------------------------------------------------------------
# ggml type id -> (name, block size, bytes per block). From ggml/include/ggml.h
# and ggml/src/ggml-common.h in ggml-org/llama.cpp.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}

# GGUF metadata value types
_SCALARS = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
    6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_T_STRING, _T_ARRAY = 8, 9
# arrays longer than this are summarised (tokenizer vocabularies, merges...)
_ARRAY_KEEP = 4096


class GGUFError(Exception):
    pass


class ArraySummary:
    """Stands for a long array that was skipped (e.g. tokenizer.ggml.tokens)."""

    def __init__(self, length: int, elem_type: int):
        self.length = length
        self.elem_type = elem_type

    def __len__(self) -> int:
        return self.length

    def __repr__(self) -> str:
        return f"<array of {self.length}>"


class _Reader:
    def __init__(self, f: BinaryIO):
        self.f = f
        self.pos = 0

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError(
                f"unexpected end of file at byte {self.pos + len(b)} "
                "(truncated header? download more of the file)")
        self.pos += n
        return b

    def skip(self, n: int) -> None:
        # read rather than seek so that truncation is detected
        while n > 0:
            chunk = min(n, 1 << 20)
            self.read(chunk)
            n -= chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 30:
            raise GGUFError(f"implausible string length {n} at byte {self.pos}")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype: int) -> Any:
        if vtype in _SCALARS:
            fmt, size = _SCALARS[vtype]
            return struct.unpack(fmt, self.read(size))[0]
        if vtype == _T_STRING:
            return self.string()
        if vtype == _T_ARRAY:
            etype = self.u32()
            n = self.u64()
            if n > _ARRAY_KEEP:
                if etype in _SCALARS:
                    self.skip(n * _SCALARS[etype][1])
                elif etype == _T_STRING:
                    for _ in range(n):
                        self.skip(self.u64())
                else:
                    for _ in range(n):
                        self.value(etype)
                return ArraySummary(n, etype)
            return [self.value(etype) for _ in range(n)]
        raise GGUFError(f"unknown metadata value type {vtype} at byte {self.pos}")


def tensor_nbytes(ggml_type: int, dims: List[int]) -> Optional[int]:
    """Size in bytes of a tensor, or None for an unknown ggml type."""
    if ggml_type not in GGML_TYPES:
        return None
    _, blck, tsize = GGML_TYPES[ggml_type]
    n = 1
    for d in dims:
        n *= d
    if dims and dims[0] % blck:
        raise GGUFError(f"row size {dims[0]} is not a multiple of block size {blck}")
    return n // blck * tsize


def read_gguf(path_or_file: Any, file_size: Optional[int] = None) -> Dict[str, Any]:
    """Parse the GGUF header: metadata and tensor infos (not the tensor data).

    Works on a partial file as long as the header is complete. `file_size`
    (the full size of the model file) improves the size of tensors whose
    ggml type is unknown to this script.
    """
    if isinstance(path_or_file, (str, os.PathLike)):
        size = os.path.getsize(path_or_file)
        with open(path_or_file, "rb") as f:
            return read_gguf(f, file_size or size)
    r = _Reader(path_or_file)
    if r.read(4) != b"GGUF":
        raise GGUFError("not a GGUF file (bad magic)")
    version = r.u32()
    if version not in (2, 3):
        raise GGUFError(f"unsupported GGUF version {version} (expected 2 or 3)")
    n_tensors = r.u64()
    n_kv = r.u64()
    if n_tensors > 1 << 24 or n_kv > 1 << 20:
        raise GGUFError("implausible tensor or metadata count; file is corrupt")
    meta: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = r.string()
        meta[key] = r.value(r.u32())
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        if n_dims > 8:
            raise GGUFError(f"tensor {name}: implausible n_dims {n_dims}")
        dims = [r.u64() for _ in range(n_dims)]
        ttype = r.u32()
        offset = r.u64()
        tensors.append({
            "name": name, "dims": dims, "type": ttype,
            "type_name": GGML_TYPES.get(ttype, (f"type{ttype}",))[0],
            "offset": offset, "size": tensor_nbytes(ttype, dims),
        })
    alignment = int(meta.get("general.alignment", 32))
    data_offset = (r.pos + alignment - 1) // alignment * alignment
    # unknown types: derive the size from the next tensor's offset
    if any(t["size"] is None for t in tensors):
        by_off = sorted(tensors, key=lambda t: t["offset"])
        for i, t in enumerate(by_off):
            if t["size"] is None:
                if i + 1 < len(by_off):
                    t["size"] = by_off[i + 1]["offset"] - t["offset"]
                elif file_size:
                    t["size"] = file_size - data_offset - t["offset"]
                else:
                    raise GGUFError(f"tensor {t['name']}: unknown ggml type {t['type']}")
    return {"version": version, "metadata": meta, "tensors": tensors,
            "alignment": alignment, "data_offset": data_offset, "file_size": file_size}


_EXPERT_RE = re.compile(r"\.ffn_[a-z_]*_exps\.")
_BLK_RE = re.compile(r"^blk\.(\d+)\.")


def _meta(md: Dict[str, Any], arch: str, key: str, default: Any = None) -> Any:
    return md.get(f"{arch}.{key}", default)


def _per_layer(v: Any, il: int, default: int = 0) -> int:
    if isinstance(v, list):
        return int(v[il]) if il < len(v) else default
    return int(v) if v is not None else default


def _swa_layers(md: Dict[str, Any], arch: str, n_layer: int) -> List[bool]:
    """Which layers use sliding-window attention, following llama.cpp."""
    if not _meta(md, arch, "attention.sliding_window"):
        return [False] * n_layer
    pat = _meta(md, arch, "attention.sliding_window_pattern")
    if isinstance(pat, list):
        return [bool(pat[i]) if i < len(pat) else False for i in range(n_layer)]
    n = int(pat) if pat is not None else {"gpt-oss": 2, "gemma3": 6, "gemma2": 2}.get(arch, 0)
    if n == 0:
        return [True] * n_layer
    # llama_hparams::set_swa_pattern(n, dense_first=false)
    return [il % n < (n - 1) for il in range(n_layer)]


def spec_from_gguf(info: Dict[str, Any], name: Optional[str] = None) -> Dict[str, Any]:
    """Build a model spec (same schema as data/models.json) from a parsed GGUF."""
    md = info["metadata"]
    arch = md.get("general.architecture")
    if not arch:
        raise GGUFError("general.architecture missing")
    n_layer = int(_meta(md, arch, "block_count", 0))
    if n_layer <= 0:
        raise GGUFError(f"{arch}.block_count missing")
    by_name = {t["name"]: t for t in info["tensors"]}
    b = {"embd": 0, "output": 0, "layers": 0, "experts": 0, "other": 0}
    for t in info["tensors"]:
        n = t["name"]
        if n.startswith("blk."):
            b["layers"] += t["size"]
            if _EXPERT_RE.search(n):
                b["experts"] += t["size"]
        elif n == "token_embd.weight":
            b["embd"] += t["size"]
        elif n == "output.weight":
            b["output"] += t["size"]
        else:
            b["other"] += t["size"]
    tied = "output.weight" not in by_name
    if tied:
        b["output"] = b["embd"]  # llama.cpp duplicates token_embd for the output layer

    # KV cache per layer, read from the attention tensors themselves
    n_head_kv = _meta(md, arch, "attention.head_count_kv")
    n_head = _meta(md, arch, "attention.head_count")
    n_embd = int(_meta(md, arch, "embedding_length", 0))
    swa = _swa_layers(md, arch, n_layer)
    full_k = full_v = swa_k = swa_v = 0
    full_layers = swa_layers = 0
    recurrent_layers = 0
    recurrent = {m.group(0) for m in (_BLK_RE.match(n) for n in by_name if ".ssm_" in n) if m}
    for il in range(n_layer):
        p = f"blk.{il}."
        k = v = 0
        if p in recurrent:  # linear-attention / SSM layer: fixed-size state, no KV cache
            recurrent_layers += 1
            continue
        if p + "attn_kv_a_mqa.weight" in by_name:  # MLA (DeepSeek): latent only, no V cache
            k = by_name[p + "attn_kv_a_mqa.weight"]["dims"][1]
        elif p + "attn_k.weight" in by_name:
            k = by_name[p + "attn_k.weight"]["dims"][1]
            v = by_name[p + "attn_v.weight"]["dims"][1] if p + "attn_v.weight" in by_name else k
        elif p + "attn_qkv.weight" in by_name:
            hk = _per_layer(n_head_kv, il)
            dk = int(_meta(md, arch, "attention.key_length", 0)) or (n_embd // max(1, _per_layer(n_head, il, 1)))
            dv = int(_meta(md, arch, "attention.value_length", 0)) or dk
            k, v = hk * dk, hk * dv
        if not k:
            continue
        if swa[il]:
            swa_layers += 1
            swa_k, swa_v = max(swa_k, k), max(swa_v, v)
        else:
            full_layers += 1
            full_k, full_v = max(full_k, k), max(full_v, v)
    state_bytes = 0
    if recurrent_layers:
        d_conv = int(_meta(md, arch, "ssm.conv_kernel", 0))
        d_inner = int(_meta(md, arch, "ssm.inner_size", 0))
        d_state = int(_meta(md, arch, "ssm.state_size", 0))
        n_group = int(_meta(md, arch, "ssm.group_count", 0))
        r = max(0, d_conv - 1) * (d_inner + 2 * n_group * d_state)
        s = d_state * d_inner
        state_bytes = recurrent_layers * (r + s) * 4  # f32 recurrent state

    experts = int(_meta(md, arch, "expert_count", 0) or 0)
    used = _meta(md, arch, "expert_used_count", 0) or 0
    used = int(max(used) if isinstance(used, list) else used)
    tokens = md.get("tokenizer.ggml.tokens")
    n_vocab = len(tokens) if tokens is not None else (
        by_name["token_embd.weight"]["dims"][1] if "token_embd.weight" in by_name else 0)
    total_params = 0
    for t in info["tensors"]:
        c = 1
        for d in t["dims"]:
            c *= d
        total_params += c
    expert_params = 0
    for t in info["tensors"]:
        if _EXPERT_RE.search(t["name"]):
            c = 1
            for d in t["dims"]:
                c *= d
            expert_params += c
    embd_params = 0
    if "token_embd.weight" in by_name and not tied:
        embd_params = 1
        for d in by_name["token_embd.weight"]["dims"]:
            embd_params *= d
    # active parameters per token: everything read for one token (the input
    # embedding is a lookup of one row, so it is left out, as model cards do)
    active = total_params - embd_params - expert_params + (expert_params * used / experts if experts else 0)
    weight_bytes = b["embd"] + b["layers"] + b["other"] + (0 if tied else b["output"])
    spec = {
        "id": name or md.get("general.name") or arch,
        "name": md.get("general.name") or name or arch,
        "arch": arch,
        "params_b": round(total_params / 1e9, 2),
        "active_b": round(active / 1e9, 2),
        "quant": _quant_name(md.get("general.file_type"), info["tensors"]),
        "file_bytes": info.get("file_size") or (info["data_offset"] + weight_bytes),
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "ctx_max": int(_meta(md, arch, "context_length", 0) or 0),
        "bytes": b,
        "output_tied": tied,
        "moe": {"experts": experts, "used": used} if experts and b["experts"] else None,
        "kv": {
            "full_layers": full_layers, "full_k": full_k, "full_v": full_v,
            "swa_layers": swa_layers, "swa_k": swa_k, "swa_v": swa_v,
            "swa_window": int(_meta(md, arch, "attention.sliding_window", 0) or 0) if swa_layers else 0,
        },
        "state_bytes": state_bytes,
    }
    return spec


# llama_ftype values (llama.h)
_FTYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4_MOE",
}


def _quant_name(ft: Any, tensors: List[Dict[str, Any]]) -> str:
    """llama.cpp file type name, or the type holding most bytes of the layers."""
    if ft is not None and int(ft) in _FTYPES:
        return _FTYPES[int(ft)]
    by_type: Dict[str, int] = {}
    for t in tensors:
        if t["name"].startswith("blk."):
            by_type[t["type_name"]] = by_type.get(t["type_name"], 0) + t["size"]
    return max(by_type, key=by_type.get) if by_type else "unknown"


# ---------------------------------------------------------------------------
# Custom models (no GGUF at hand): estimate a spec from a few numbers
# ---------------------------------------------------------------------------
def spec_from_params(params_b: float, quant: str = "Q4_K_M", n_layer: int = 32,
                     active_b: Optional[float] = None, experts: int = 0, used: int = 0,
                     kv_heads: int = 8, head_dim: int = 128, n_vocab: int = 151936,
                     n_embd: int = 4096, ctx_max: int = 131072) -> Dict[str, Any]:
    """Approximate spec from a parameter count. Mirrors customSpec() in src/calc.js."""
    bpw = HARDWARE["quant_bpw"].get(quant)
    if bpw is None:
        raise ValueError(f"unknown quant {quant}; use one of {', '.join(HARDWARE['quant_bpw'])}")
    total = params_b * 1e9
    embd_params = n_vocab * n_embd
    embd = embd_params * bpw / 8
    output = embd
    layers = max(0.0, total - 2 * embd_params) * bpw / 8
    exp_bytes = 0.0
    moe = None
    if experts and used and active_b is not None and active_b < params_b:
        # active counts everything read per token except the input embedding:
        # total - embd = N + E and active = N + E*used/experts
        # =>  E = (total - embd - active) / (1 - used/experts)
        exp_params = max(0.0, (params_b - active_b) * 1e9 - embd_params) / (1 - used / experts)
        exp_bytes = min(layers, exp_params * bpw / 8)
        moe = {"experts": experts, "used": used}
    kvw = kv_heads * head_dim
    return {
        "id": "custom", "name": "Custom model", "arch": "custom",
        "params_b": params_b, "active_b": active_b if moe else params_b,
        "quant": quant, "file_bytes": int(embd + output + layers),
        "n_layer": n_layer, "n_embd": n_embd, "n_vocab": n_vocab, "ctx_max": ctx_max,
        "bytes": {"embd": int(embd), "output": int(output), "layers": int(layers),
                  "experts": int(exp_bytes), "other": 0},
        "output_tied": False, "moe": moe,
        "kv": {"full_layers": n_layer, "full_k": kvw, "full_v": kvw,
               "swa_layers": 0, "swa_k": 0, "swa_v": 0, "swa_window": 0},
        "state_bytes": 0, "approximate": True,
    }


# ---------------------------------------------------------------------------
# The calculation. Keep in sync with src/calc.js (tests/vectors.json).
# ---------------------------------------------------------------------------
def _pad256(n: float) -> int:
    return int(math.ceil(n / 256.0)) * 256


def kv_bytes(spec: Dict[str, Any], ctx: int, kv_type: str, ubatch: int) -> float:
    """KV cache bytes for `ctx` tokens, plus recurrent state."""
    kv = spec["kv"]
    per = HARDWARE["kv_bytes_per_elem"][kv_type]
    cells = _pad256(ctx) if ctx > 0 else 0
    swa_cells = min(cells, _pad256(kv["swa_window"] + ubatch)) if kv["swa_layers"] and ctx > 0 else 0
    full = kv["full_layers"] * (kv["full_k"] + kv["full_v"]) * cells
    swa = kv["swa_layers"] * (kv["swa_k"] + kv["swa_v"]) * swa_cells
    return (full + swa) * per + spec.get("state_bytes", 0)


def compute_buffer_bytes(spec: Dict[str, Any], ubatch: int) -> float:
    """Rough size of one backend's compute buffer (logits + activations)."""
    return 4.0 * ubatch * (spec["n_vocab"] + 16 * spec["n_embd"]) + 128 * MIB


def _hw_defaults(hw: Dict[str, Any]) -> Dict[str, Any]:
    h = {
        "gpus": 0, "vram_gib": 0.0, "gpu_gbs": 0.0, "ram_gib": 16.0, "ram_gbs": 51.2,
        "os_reserve_gib": HARDWARE["os_reserve_gib"], "disk_free_gib": 100.0,
        "disk": "nvme", "ctx": 8192, "kv_type": "f16",
    }
    h.update({k: v for k, v in hw.items() if v is not None})
    h["ctx"] = max(256, int(h["ctx"]))
    if h["kv_type"] not in KV_TYPES:
        raise ValueError(f"kv_type must be one of {KV_TYPES}")
    if h["disk"] not in DISK_TYPES:
        raise ValueError(f"disk must be one of {DISK_TYPES}")
    if h["vram_gib"] <= 0 or h["gpus"] <= 0:
        h["gpus"], h["vram_gib"] = 0, 0.0
    elif h["gpu_gbs"] <= 0:
        raise ValueError("gpu_gbs (GPU memory bandwidth) must be > 0 when a GPU is set")
    if h["ram_gbs"] <= 0:
        raise ValueError("ram_gbs must be > 0")
    return h


def _placement(spec: Dict[str, Any], h: Dict[str, Any], mode: str,
               vram_usable: float, compute: float, kv_full: float, kv_empty: float
               ) -> Dict[str, Any]:
    """Place weights/KV for one strategy and estimate the speed."""
    L = spec["n_layer"]
    b = spec["bytes"]
    tied = spec.get("output_tied", False)
    moe = spec.get("moe")
    ratio = (moe["used"] / moe["experts"]) if moe else 1.0
    layer_w = b["layers"] / L
    layer_e = b["experts"] / L if moe else 0.0
    layer_n = layer_w - layer_e
    layer_kv = kv_full / L
    out_w = b["output"]
    has_gpu = h["gpus"] > 0

    gpu_layers = 0          # repeating layers whose attention/dense part is on GPU
    gpu_expert_layers = 0   # of those, layers whose experts are also on GPU
    out_on_gpu = False
    if has_gpu and vram_usable >= out_w:
        out_on_gpu = True
        free = vram_usable - out_w
        if mode == "moe":
            gpu_layers = min(L, math.floor(free / (layer_n + layer_kv)) if layer_n + layer_kv > 0 else L)
            if gpu_layers == L:
                free -= L * (layer_n + layer_kv)
                gpu_expert_layers = min(L, math.floor(free / layer_e)) if layer_e > 0 else L
        else:
            gpu_layers = min(L, math.floor(free / (layer_w + layer_kv)) if layer_w + layer_kv > 0 else L)
            gpu_expert_layers = gpu_layers
    ngl = gpu_layers + 1 if out_on_gpu else 0
    # --n-cpu-moe value: layers whose experts stay in RAM (L means --cpu-moe)
    n_cpu_moe: Optional[int] = L - gpu_expert_layers if mode == "moe" else None

    gpu_w = (out_w if out_on_gpu else 0) + gpu_layers * layer_n + gpu_expert_layers * layer_e
    total_w = b["embd"] + b["layers"] + b["other"] + (0 if tied else out_w)
    # a tied output is a GPU copy of token_embd: it does not shrink the CPU side
    cpu_w = total_w - gpu_w + (out_w if tied and out_on_gpu else 0)
    gpu_kv = gpu_layers * layer_kv
    cpu_kv = kv_full - gpu_kv
    compute_gpu = compute if has_gpu else 0.0
    full_gpu = out_on_gpu and gpu_layers == L and gpu_expert_layers == L
    ub = HARDWARE["ubatch"]
    compute_cpu = (16.0 * ub * spec["n_embd"] + 64 * MIB) if full_gpu else compute

    ram_avail = max(0.0, (h["ram_gib"] - h["os_reserve_gib"]) * GIB)
    anon = cpu_kv + compute_cpu
    anon_in_ram = min(anon, ram_avail)
    anon_swapped = anon - anon_in_ram
    # weights read while generating; the input embedding is only looked up (one row
    # per token), so its pages go cold, unless it also serves as the CPU output layer
    embd_cold = 0.0 if (tied and not out_on_gpu) else b["embd"]
    hot_w = max(0.0, cpu_w - embd_cold)
    hot_in_ram = min(hot_w, ram_avail - anon_in_ram)
    hot_on_disk = hot_w - hot_in_ram
    overflow = max(0.0, cpu_w + anon - ram_avail)
    disk_frac = hot_on_disk / hot_w if hot_w > 0 else 0.0
    swap_frac = anon_swapped / anon if anon > 0 else 0.0

    # bytes read per generated token, per tier
    gpu_read_w = (out_w if out_on_gpu else 0) + gpu_layers * layer_n + gpu_expert_layers * layer_e * ratio
    # "other" (norms, vision encoder of multimodal files) is not read per token
    cpu_read_w = ((0 if out_on_gpu else out_w) + (L - gpu_layers) * layer_n
                  + (L - gpu_expert_layers) * layer_e * ratio)
    gpu_frac_kv = gpu_layers / L

    def tps(kv_read: float, effg: float, effr: float, disk_gbs: float) -> float:
        g = gpu_read_w + kv_read * gpu_frac_kv
        c_kv = kv_read * (1 - gpu_frac_kv)
        r = cpu_read_w * (1 - disk_frac) + c_kv * (1 - swap_frac)
        d = cpu_read_w * disk_frac + c_kv * swap_frac
        t = 0.0
        if g > 0:
            t += g / (h["gpu_gbs"] * GB * effg)
        if r > 0:
            t += r / (h["ram_gbs"] * GB * effr)
        if d > 0:
            t += d / (disk_gbs * GB)
        return 1.0 / t if t > 0 else 0.0

    eg, er = HARDWARE["efficiency"]["gpu"], HARDWARE["efficiency"]["ram"]
    dlo, dhi = HARDWARE["disk_gbs"][h["disk"]]
    return {
        "mode": mode,
        "ngl": ngl,
        "n_cpu_moe": n_cpu_moe,
        "gpu_layers": gpu_layers,
        "gpu_expert_layers": gpu_expert_layers,
        "output_on_gpu": out_on_gpu,
        "full_gpu": full_gpu,
        "gpu_weight_bytes": gpu_w,
        "gpu_kv_bytes": gpu_kv,
        "gpu_compute_bytes": compute_gpu,
        "cpu_weight_bytes": cpu_w,
        "cpu_kv_bytes": cpu_kv,
        "cpu_compute_bytes": compute_cpu,
        "ram_need_bytes": cpu_w + anon,
        "overflow_bytes": overflow,
        "disk_weight_bytes": hot_on_disk,
        "swap_mmap_bytes": anon_swapped,
        "read_gpu_bytes": gpu_read_w,
        "read_cpu_bytes": cpu_read_w,
        "disk_frac": disk_frac,
        "tps_low": tps(kv_full, eg[0], er[0], dlo),
        "tps_high": tps(kv_empty, eg[1], er[1], dhi),
    }


def plan(spec: Dict[str, Any], hw: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the placement for a model spec and a machine.

    hw keys: gpus, vram_gib (per GPU), gpu_gbs, ram_gib, ram_gbs, os_reserve_gib,
    disk_free_gib, disk ("nvme"|"sata"|"hdd"), ctx, kv_type ("f16"|"q8_0"|"q4_0").
    All byte values in the result are bytes; speeds are tokens per second.
    """
    h = _hw_defaults(hw)
    ub = HARDWARE["ubatch"]
    ctx = int(h["ctx"])
    kv_full = kv_bytes(spec, ctx, h["kv_type"], ub)
    kv_empty = kv_bytes(spec, 0, h["kv_type"], ub)
    compute = compute_buffer_bytes(spec, ub)
    vram_usable = 0.0
    if h["gpus"] > 0:
        vram_usable = max(0.0, h["gpus"] * (h["vram_gib"] - HARDWARE["gpu_margin_gib"]) * GIB - compute)
    dense = _placement(spec, h, "dense", vram_usable, compute, kv_full, kv_empty)
    moe = _placement(spec, h, "moe", vram_usable, compute, kv_full, kv_empty) \
        if spec.get("moe") and h["gpus"] > 0 else None
    best = moe if (moe is not None and moe["tps_low"] > dense["tps_low"]) else dense
    overflow = best["overflow_bytes"]
    swap_gib = int(math.ceil(overflow * 1.1 / GIB)) if overflow > 0 else 0
    b = spec["bytes"]
    weights = b["embd"] + b["layers"] + b["other"] + (0 if spec.get("output_tied") else b["output"])
    warnings = []
    if spec.get("ctx_max") and ctx > spec["ctx_max"]:
        warnings.append("ctx_above_max")
    if best["swap_mmap_bytes"] > 0:
        warnings.append("kv_in_swap")
    if overflow > 0:
        warnings.append("disk_paging")
    if swap_gib > h["disk_free_gib"]:
        warnings.append("disk_too_small")
    if h["kv_type"] != "f16":
        warnings.append("kv_quant_needs_fa")
    return {
        "weights_bytes": weights,
        "kv_bytes": kv_full,
        "compute_bytes": compute,
        "vram_total_bytes": h["gpus"] * h["vram_gib"] * GIB,
        "vram_usable_bytes": vram_usable,
        "ram_avail_bytes": max(0.0, (h["ram_gib"] - h["os_reserve_gib"]) * GIB),
        "dense": dense,
        "moe": moe,
        "best": best["mode"],
        "swap_suggest_gib": swap_gib,
        "disk_ok": swap_gib <= h["disk_free_gib"],
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Commands. Keep in sync with src/calc.js.
# ---------------------------------------------------------------------------
def _layer_regex(n: int) -> str:
    return "blk\\.(" + "|".join(str(i) for i in range(n)) + ")\\.ffn_.*_exps\\.=CPU"


def llama_args(spec: Dict[str, Any], result: Dict[str, Any], hw: Dict[str, Any],
               model_path: str = "model.gguf") -> List[str]:
    h = _hw_defaults(hw)
    p = result[result["best"]]
    L = spec["n_layer"]
    args = ["llama-server", "-m", model_path, "-c", str(int(h["ctx"]))]
    if h["gpus"] == 0:
        args += ["-ngl", "0"]
    elif p["mode"] == "moe":
        args += ["-ngl", "all" if p["ngl"] == L + 1 else str(p["ngl"])]
        if p["n_cpu_moe"] == L:
            args += ["--cpu-moe"]
        elif p["n_cpu_moe"]:
            args += ["--n-cpu-moe", str(p["n_cpu_moe"])]
    else:
        args += ["-ngl", "all" if p["ngl"] == L + 1 else str(p["ngl"])]
    args += ["-fa", "on"]
    if h["kv_type"] != "f16":
        args += ["-ctk", h["kv_type"], "-ctv", h["kv_type"]]
    args += ["--host", "127.0.0.1", "--port", "8080"]
    return args


def ot_equivalent(spec: Dict[str, Any], result: Dict[str, Any]) -> Optional[str]:
    """The -ot (override-tensor) form of the MoE flags, for older builds."""
    p = result[result["best"]]
    if p["mode"] != "moe":
        return None
    if p["n_cpu_moe"] == spec["n_layer"]:
        return "\\.ffn_.*_exps\\.=CPU"
    if p["n_cpu_moe"]:
        return _layer_regex(p["n_cpu_moe"])
    return None


def ollama_num_gpu(spec: Dict[str, Any], result: Dict[str, Any]) -> int:
    d = result["dense"]
    return 999 if d["ngl"] == spec["n_layer"] + 1 else d["ngl"]


def shell_join(args: List[str]) -> str:
    out = []
    for a in args:
        if re.fullmatch(r"[A-Za-z0-9_./:=+,@%-]+", a):
            out.append(a)
        else:
            out.append("'" + a.replace("'", "'\\''") + "'")
    return " ".join(out)


def ollama_modelfile(spec: Dict[str, Any], result: Dict[str, Any], hw: Dict[str, Any]) -> str:
    h = _hw_defaults(hw)
    base = spec.get("ollama") or "your-model:tag"
    return (f"FROM {base}\n"
            f"PARAMETER num_ctx {int(h['ctx'])}\n"
            f"PARAMETER num_gpu {ollama_num_gpu(spec, result)}\n")


def linux_swap_commands(size_gib: int, path: str = "/swapfile") -> List[str]:
    return [
        f"sudo fallocate -l {size_gib}G {path}   # or: sudo dd if=/dev/zero of={path} bs=1M count={size_gib * 1024} status=progress",
        f"sudo chmod 600 {path}",
        f"sudo mkswap {path}",
        f"sudo swapon {path}",
        f"echo '{path} none swap sw 0 0' | sudo tee -a /etc/fstab",
        "sudo sysctl vm.swappiness=10",
        "echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-swappiness.conf",
    ]


def windows_pagefile_ps(size_gib: int) -> str:
    mb = size_gib * 1024
    return (
        "# Run in PowerShell as Administrator, then reboot\n"
        "$cs = Get-CimInstance Win32_ComputerSystem\n"
        "Set-CimInstance -InputObject $cs -Property @{AutomaticManagedPagefile=$false}\n"
        "$pf = Get-CimInstance Win32_PageFileSetting | Where-Object { $_.Name -like 'C:*' }\n"
        f"if ($pf) {{ Set-CimInstance -InputObject $pf -Property @{{InitialSize=[uint32]{mb}; MaximumSize=[uint32]{mb}}} }}\n"
        f"else {{ New-CimInstance -ClassName Win32_PageFileSetting -Property @{{Name='C:\\pagefile.sys'; InitialSize=[uint32]{mb}; MaximumSize=[uint32]{mb}}} }}\n"
        "Restart-Computer"
    )


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------
def load_catalogue() -> Dict[str, Any]:
    for p in (HERE / "data" / "models.json", HERE / "models.json"):
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(
        "data/models.json not found next to offload.py; clone the repository or download "
        f"it from {PROJECT_URL}/blob/main/data/models.json")


def find_model(cat: Dict[str, Any], key: str) -> Dict[str, Any]:
    k = key.lower()
    for m in cat["models"]:
        if k in (m["id"].lower(), (m.get("ollama") or "").lower()):
            return m
    raise KeyError(f"unknown model {key!r}; run `offload.py models` for the list")


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def detect_gpus() -> List[Dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return parse_nvidia_smi(out)


def parse_nvidia_smi(out: str) -> List[Dict[str, Any]]:
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpus.append({"name": parts[0], "vram_gib": int(parts[1]) / 1024.0,
                         "free_gib": int(parts[2]) / 1024.0})
        except ValueError:
            continue
    return gpus


def parse_meminfo(text: str) -> Dict[str, float]:
    vals = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if m:
            vals[m.group(1)] = int(m.group(2)) * 1024 / GIB
    return {"ram_gib": vals.get("MemTotal", 0.0), "available_gib": vals.get("MemAvailable", 0.0),
            "swap_total_gib": vals.get("SwapTotal", 0.0), "swap_free_gib": vals.get("SwapFree", 0.0)}


def detect_memory() -> Dict[str, float]:
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return parse_meminfo(f.read())
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=5, check=True).stdout
            return {"ram_gib": int(out.strip()) / GIB}
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
    return {}


def detect_disk_type(path: str) -> Optional[str]:
    """nvme/sata/hdd for the block device holding `path` (Linux only, best effort)."""
    try:
        dev = os.stat(path).st_dev
        sys_path = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}").resolve()
    except (OSError, AttributeError):
        return None
    for p in [sys_path] + list(sys_path.parents):
        rot = p / "queue" / "rotational"
        if rot.exists():
            if "nvme" in p.name:
                return "nvme"
            try:
                return "hdd" if rot.read_text().strip() == "1" else "sata"
            except OSError:
                return None
    return None


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def gib(n: float) -> str:
    return f"{n / GIB:.1f} GiB"


def fmt_tps(x: float) -> str:
    if x >= 10:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.1f}"
    return f"{x:.2f}"


def parse_size_gib(s: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([gGtT]?)(?:i?[bB])?\s*", s)
    if not m:
        raise argparse.ArgumentTypeError(f"size like 32G expected, got {s!r}")
    n = int(m.group(1))
    return n * 1024 if m.group(2).lower() == "t" else n


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _hw_from_args(a: argparse.Namespace) -> Dict[str, Any]:
    gpu_gbs = a.gpu_bandwidth
    vram = a.vram
    if a.gpu:
        preset = next((g for g in HARDWARE["gpus"] if g["id"] == a.gpu), None)
        if not preset:
            raise SystemExit(f"unknown --gpu {a.gpu}; known: {', '.join(g['id'] for g in HARDWARE['gpus'])}")
        vram = vram or preset["vram_gib"]
        gpu_gbs = gpu_gbs or preset["gbs"]
    ram_gbs = a.ram_bandwidth
    if not ram_gbs:
        rt = next((r for r in HARDWARE["ram_types"] if r["id"] == a.ram_type), None)
        if not rt:
            raise SystemExit(f"unknown --ram-type {a.ram_type}")
        ram_gbs = rt["gbs"]
    gpus = a.gpus if vram else 0
    if gpus and not gpu_gbs:
        gpu_gbs = 500.0
    return {"gpus": gpus, "vram_gib": vram or 0.0, "gpu_gbs": gpu_gbs or 0.0,
            "ram_gib": a.ram, "ram_gbs": ram_gbs, "os_reserve_gib": a.os_reserve,
            "disk_free_gib": a.disk_free, "disk": a.disk, "ctx": a.ctx, "kv_type": a.kv}


def cmd_plan(a: argparse.Namespace) -> int:
    if a.gguf:
        info = read_gguf(a.gguf)
        spec = spec_from_gguf(info, name=Path(a.gguf).stem)
        model_path = a.gguf
    elif a.model:
        spec = find_model(load_catalogue(), a.model)
        model_path = a.model_path or f"/path/to/{spec['id']}.gguf"
    elif a.params:
        spec = spec_from_params(a.params, a.quant, a.layers, a.active, a.experts, a.experts_used,
                                a.kv_heads, a.head_dim)
        model_path = a.model_path or "/path/to/model.gguf"
    else:
        raise SystemExit("give --model, --gguf or --params")
    if a.model_path:
        model_path = a.model_path
    hw = _hw_from_args(a)
    res = plan(spec, hw)
    if a.json:
        print(json.dumps({"spec": spec, "hardware": _hw_defaults(hw), "plan": res,
                          "llama_server": llama_args(spec, res, hw, model_path)}, indent=2))
        return 0
    p = res[res["best"]]
    print(f"Model      {spec['name']}  ({spec.get('quant', '?')}, {spec['params_b']}B params"
          + (f", {spec['active_b']}B active, MoE {spec['moe']['used']}/{spec['moe']['experts']} experts" if spec.get("moe") else "")
          + ")")
    print(f"Weights    {gib(res['weights_bytes'])}   KV cache {gib(res['kv_bytes'])} at {a.ctx} tokens ({a.kv})"
          f"   compute buffers ~{gib(res['compute_bytes'])}")
    if hw["gpus"]:
        print(f"VRAM       {gib(p['gpu_weight_bytes'] + p['gpu_kv_bytes'] + p['gpu_compute_bytes'])} used"
              f" of {gib(res['vram_total_bytes'])} ({HARDWARE['gpu_margin_gib']:.0f} GiB margin per GPU kept free)")
    print(f"RAM        {gib(p['ram_need_bytes'])} needed, {gib(res['ram_avail_bytes'])} available"
          f" after {a.os_reserve:g} GiB for the OS")
    if p["overflow_bytes"] > 0:
        print(f"Disk       {gib(p['overflow_bytes'])} does not fit in RAM and will be paged from disk"
              f" ({a.disk}). This is slow.")
        print(f"Swap       suggested {res['swap_suggest_gib']} GiB"
              + ("" if res["disk_ok"] else f"  -- NOT ENOUGH free disk ({a.disk_free:g} GiB)"))
    if p["mode"] == "moe":
        print(f"Strategy   MoE expert offload: attention and shared weights on GPU, "
              f"experts of {p['n_cpu_moe']} of {spec['n_layer']} layers in RAM")
    else:
        print(f"Strategy   {p['gpu_layers']} of {spec['n_layer']} layers on GPU"
              + (" + output layer" if p["output_on_gpu"] else ""))
    print(f"Speed      ~{fmt_tps(p['tps_low'])} to {fmt_tps(p['tps_high'])} tokens/s generation"
          " (estimate from memory bandwidth, not a benchmark)")
    print()
    print("# llama.cpp")
    print(shell_join(llama_args(spec, res, hw, model_path)))
    ot = ot_equivalent(spec, res)
    if ot:
        print(f"# older builds without --n-cpu-moe: replace it with  -ot '{ot}'")
    print()
    print("# Ollama (whole layers only: Ollama has no expert-offload option)")
    print("cat > Modelfile <<'EOF'")
    print(ollama_modelfile(spec, res, hw), end="")
    print("EOF")
    print(f"ollama create {spec['id']}-offload -f Modelfile")
    print("# server environment: OLLAMA_FLASH_ATTENTION=1"
          + (f" OLLAMA_KV_CACHE_TYPE={a.kv}" if a.kv != "f16" else ""))
    if res["swap_suggest_gib"]:
        print()
        print(f"# Linux swap ({res['swap_suggest_gib']} GiB): offload.py swap --size {res['swap_suggest_gib']}G")
        for c in linux_swap_commands(res["swap_suggest_gib"]):
            print(c)
    return 0


def cmd_detect(a: argparse.Namespace) -> int:
    gpus = detect_gpus()
    mem = detect_memory()
    path = a.path
    du = shutil.disk_usage(path)
    disk = detect_disk_type(path)
    data = {"gpus": gpus, "memory": mem, "disk": {"path": path, "free_gib": du.free / GIB,
                                                  "type": disk}, "platform": platform.platform()}
    if a.json:
        print(json.dumps(data, indent=2))
        return 0
    if gpus:
        for i, g in enumerate(gpus):
            print(f"GPU {i}      {g['name']}: {g['vram_gib']:.1f} GiB ({g['free_gib']:.1f} GiB free)")
    else:
        print("GPU        none found with nvidia-smi (AMD/Intel/Apple: pass --vram by hand)")
    if mem:
        print(f"RAM        {mem['ram_gib']:.1f} GiB"
              + (f" ({mem['available_gib']:.1f} GiB available)" if "available_gib" in mem else ""))
        if "swap_total_gib" in mem:
            print(f"Swap       {mem['swap_total_gib']:.1f} GiB")
    print(f"Disk       {du.free / GIB:.1f} GiB free on {path}" + (f" ({disk})" if disk else ""))
    hint = ["offload.py plan --model MODEL"]
    if gpus:
        hint.append(f"--vram {math.floor(gpus[0]['vram_gib'])} --gpus {len(gpus)}")
    if mem:
        hint.append(f"--ram {math.floor(mem['ram_gib'])}")
    hint.append(f"--disk-free {math.floor(du.free / GIB)}")
    if disk:
        hint.append(f"--disk {disk}")
    print("\nNext:  " + " ".join(hint))
    return 0


def cmd_gguf_info(a: argparse.Namespace) -> int:
    info = read_gguf(a.file)
    spec = spec_from_gguf(info, name=Path(a.file).stem)
    if a.json:
        out = {"spec": spec, "metadata": {k: (v if not isinstance(v, ArraySummary) else repr(v))
                                          for k, v in info["metadata"].items()}}
        if a.tensors:
            out["tensors"] = info["tensors"]
        print(json.dumps(out, indent=2, default=str))
        return 0
    md = info["metadata"]
    arch = spec["arch"]
    print(f"File           {a.file}  (GGUF v{info['version']}, {len(info['tensors'])} tensors)")
    print(f"Name           {md.get('general.name', '-')}")
    print(f"Architecture   {arch}   quant {spec['quant']}")
    print(f"Parameters     {spec['params_b']}B" + (f"   active {spec['active_b']}B" if spec["moe"] else ""))
    print(f"Layers         {spec['n_layer']}   context {spec['ctx_max']}   vocab {spec['n_vocab']}")
    if spec["moe"]:
        print(f"Experts        {spec['moe']['experts']} total, {spec['moe']['used']} used per token")
    b = spec["bytes"]
    print(f"Weights        embeddings {gib(b['embd'])}, output {gib(b['output'])}"
          + (" (tied)" if spec["output_tied"] else "")
          + f", layers {gib(b['layers'])}" + (f" of which experts {gib(b['experts'])}" if b["experts"] else ""))
    kv = spec["kv"]
    print(f"Attention      {kv['full_layers']} full layers (K {kv['full_k']}, V {kv['full_v']} per token)"
          + (f", {kv['swa_layers']} sliding-window layers (window {kv['swa_window']})" if kv["swa_layers"] else ""))
    if spec["state_bytes"]:
        print(f"Recurrent      {spec['state_bytes'] / MIB:.0f} MiB of state")
    if a.tensors:
        print()
        for t in info["tensors"]:
            print(f"{t['name']:<40} {t['type_name']:<8} {'x'.join(map(str, t['dims'])):<22} {t['size'] / MIB:10.2f} MiB")
    return 0


def _existing_swap() -> List[str]:
    try:
        with open("/proc/swaps", encoding="ascii") as f:
            return [ln.split()[0] for ln in f.read().splitlines()[1:] if ln.strip()]
    except OSError:
        return []


def cmd_swap(a: argparse.Namespace) -> int:
    size = a.size
    path = a.path
    if os.path.exists(path):
        i = 2
        while os.path.exists(f"{path}{i}"):
            i += 1
        print(f"# {path} already exists and will not be touched; using {path}{i}")
        path = f"{path}{i}"
    cmds = linux_swap_commands(size, path)
    existing = _existing_swap()
    if existing:
        print(f"# existing swap (left as is): {', '.join(existing)}")
    for c in cmds:
        print(c)
    if not a.apply:
        print("\n# dry run. Add --apply to run these commands (asks first, uses sudo).")
        return 0
    if not sys.platform.startswith("linux"):
        print("--apply only works on Linux. Windows: set the page file in System settings; "
              "macOS manages swap by itself.", file=sys.stderr)
        return 2
    free = shutil.disk_usage(os.path.dirname(path) or "/").free / GIB
    if free < size + 1:
        print(f"Not enough free disk on {os.path.dirname(path) or '/'}: {free:.1f} GiB free, "
              f"{size} GiB swap + 1 GiB headroom needed.", file=sys.stderr)
        return 2
    if not a.yes:
        ans = input(f"Create a {size} GiB swap file at {path} and add it to /etc/fstab? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            return 1
    steps = [
        ["sudo", "fallocate", "-l", f"{size}G", path],
        ["sudo", "chmod", "600", path],
        ["sudo", "mkswap", path],
        ["sudo", "swapon", path],
    ]
    for i, st in enumerate(steps):
        print("+", " ".join(st))
        r = subprocess.run(st)
        if r.returncode != 0 and i == 0:
            print("fallocate failed (btrfs, zfs or old filesystem?); trying dd", file=sys.stderr)
            subprocess.run(["sudo", "rm", "-f", path])
            st = ["sudo", "dd", "if=/dev/zero", f"of={path}", "bs=1M", f"count={size * 1024}", "status=progress"]
            print("+", " ".join(st))
            r = subprocess.run(st)
        if r.returncode != 0:
            print(f"step failed: {' '.join(st)}", file=sys.stderr)
            return r.returncode
    line = f"{path} none swap sw 0 0\n"
    with open("/etc/fstab", encoding="utf-8") as f:
        has = any(ln.split()[:1] == [path] for ln in f.read().splitlines())
    if not has:
        subprocess.run(["sudo", "tee", "-a", "/etc/fstab"], input=line, text=True,
                       stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["sudo", "sysctl", "vm.swappiness=10"], check=False)
    print(f"Done: {size} GiB swap active at {path}.")
    return 0


def cmd_models(a: argparse.Namespace) -> int:
    cat = load_catalogue()
    if a.json:
        print(json.dumps(cat, indent=2))
        return 0
    print(f"Catalogue updated {cat['updated']}")
    for m in cat["models"]:
        moe = f"MoE {m['active_b']}B active" if m.get("moe") else "dense"
        print(f"  {m['ollama']:<22} {m['quant']:<9} {m['file_bytes'] / GB:6.1f} GB  "
              f"{m['params_b']:>6}B  {moe}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    epilog = (f"Web calculator: {WEB_URL}\n"
              f"Not enough hardware? Run it on a server: {SERVER_URL}")
    p = argparse.ArgumentParser(
        prog="offload.py", description="Plan a GPU / RAM / disk split for a local LLM.",
        epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="compute the split and print commands", epilog=epilog,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = pl.add_argument_group("model (one of)")
    src.add_argument("--model", help="catalogue id or Ollama tag, e.g. gpt-oss:120b")
    src.add_argument("--gguf", help="local GGUF file: exact tensor sizes are used")
    src.add_argument("--params", type=float, help="custom model: total parameters, in billions")
    cu = pl.add_argument_group("custom model")
    cu.add_argument("--quant", default="Q4_K_M", choices=sorted(HARDWARE["quant_bpw"]))
    cu.add_argument("--layers", type=int, default=32)
    cu.add_argument("--active", type=float, help="active parameters per token (MoE), billions")
    cu.add_argument("--experts", type=int, default=0)
    cu.add_argument("--experts-used", type=int, default=0)
    cu.add_argument("--kv-heads", type=int, default=8)
    cu.add_argument("--head-dim", type=int, default=128)
    hwg = pl.add_argument_group("machine")
    hwg.add_argument("--gpu", help="GPU preset id (sets VRAM and bandwidth), see data/hardware.json")
    hwg.add_argument("--vram", type=float, help="VRAM per GPU in GiB (0 or omitted = no GPU)")
    hwg.add_argument("--gpus", type=int, default=1, help="number of identical GPUs")
    hwg.add_argument("--gpu-bandwidth", type=float, help="GPU memory bandwidth, GB/s")
    hwg.add_argument("--ram", type=float, default=32, help="system RAM in GiB (default 32)")
    hwg.add_argument("--ram-type", default="ddr5-2ch", choices=[r["id"] for r in HARDWARE["ram_types"]])
    hwg.add_argument("--ram-bandwidth", type=float, help="RAM bandwidth in GB/s (overrides --ram-type)")
    hwg.add_argument("--os-reserve", type=float, default=HARDWARE["os_reserve_gib"],
                     help="RAM kept for the OS and other apps, GiB (default 2)")
    hwg.add_argument("--disk-free", type=float, default=200, help="free disk in GiB (default 200)")
    hwg.add_argument("--disk", default="nvme", choices=DISK_TYPES)
    rn = pl.add_argument_group("run")
    rn.add_argument("--ctx", type=int, default=8192, help="context length in tokens (default 8192)")
    rn.add_argument("--kv", default="q8_0", choices=KV_TYPES, help="KV cache type (default q8_0)")
    rn.add_argument("--model-path", help="path to put in the llama-server command")
    rn.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_plan)

    de = sub.add_parser("detect", help="read GPU, RAM and free disk of this machine", epilog=epilog,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    de.add_argument("--path", default=".", help="where the model / swap file will live")
    de.add_argument("--json", action="store_true")
    de.set_defaults(func=cmd_detect)

    gi = sub.add_parser("gguf-info", help="parse a GGUF header (partial downloads work)", epilog=epilog,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    gi.add_argument("file")
    gi.add_argument("--tensors", action="store_true", help="list every tensor with its size")
    gi.add_argument("--json", action="store_true")
    gi.set_defaults(func=cmd_gguf_info)

    sw = sub.add_parser("swap", help="Linux swap file commands (--apply to run them)", epilog=epilog,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    sw.add_argument("--size", type=parse_size_gib, required=True, help="e.g. 32G")
    sw.add_argument("--path", default="/swapfile")
    sw.add_argument("--apply", action="store_true", help="run the commands with sudo after asking")
    sw.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    sw.set_defaults(func=cmd_swap)

    mo = sub.add_parser("models", help="list the model catalogue", epilog=epilog,
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    mo.add_argument("--json", action="store_true")
    mo.set_defaults(func=cmd_models)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (GGUFError, KeyError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
