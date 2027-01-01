"""
underPlumber-toki-pona-30k v1.2 — Official Sub-40KB GGUF Showcase Console (`showcase_cli.py`)
Author     : SeoPyeong (https://github.com/SeoPyeong/underplumber-project)
License    : Apache License 2.0 (Copyright 2026-2027 SeoPyeong)

Standalone interactive console for `underPlumber-toki-pona-30k` (`v1.2`):
  - Zero custom modeling layers (`LlamaForCausalLM`, `trust_remote_code=False`) and zero external grammar filters.
  - Immediately sets console title to `underPlumber-toki-pona-30k v1.2 | Sub-40KB GGUF Console`
    and never exposes local OS usernames, hostnames, or absolute filesystem paths.
  - Input normalization (`normalize_chat_turn`): ASCII `!` (`0x21`) -> `.` conversion and periodless turn closure.
  - Pinned `<BOS>` token (`ID 1`) + recent 14-turn sliding window (`--unlimited` or `/window off` for unlimited mode).
  - Clean hardware telemetry per turn (`Bytes / KiB`, latency `ms`, throughput `tok/s`, active `ctx` tokens)
    and `--save-log` plain-text transcript export for community sharing.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import inspect
import json
import os
import re
import struct
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

import numpy as np
import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM

transformers.logging.set_verbosity_error()

CONSOLE_TITLE = "underPlumber-toki-pona-30k v1.2 | Sub-40KB GGUF Console"
APP_ROOT = Path(__file__).resolve().parent
V_140 = 140
DEFAULT_SLIDING_TURNS = 14
SLIDING_TOKEN_HORIZON = 168

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8

CONTROL_AND_PUNCT_11: tuple[str, ...] = (
    "<PAD>",    # 0
    "<BOS>",    # 1
    "<EOS>",    # 2
    "<PROPN>",  # 3
    "<NUM>",    # 4
    ".",        # 5
    ",",        # 6
    ":",        # 7
    "?",        # 8
    "[",        # 9
    "]",        # 10
)

TOKI_LEXICON_129: tuple[str, ...] = (
    "li", "e", "la", "pi", "sama", "o", "en", "anu", "seme", "ala",
    "a", "akesi", "alasa", "ale", "anpa", "ante", "awen",
    "epiku", "esun",
    "ijo", "ike", "ilo", "insa",
    "jaki", "jan", "jelo", "jo",
    "kala", "kalama", "kama", "kasi", "ken", "kepeken", "kijetesantakalu", "kili", "kin", "kiwen", "ko", "kon", "kule", "kulupu", "kute",
    "lape", "laso", "lawa", "len", "lete", "lili", "linja", "lipu", "loje", "lon", "luka", "lukin", "lupa",
    "ma", "mama", "mani", "meli", "mi", "mije", "moku", "moli", "monsi", "monsuta", "mu", "mun", "musi", "mute",
    "n", "namako", "nanpa", "nasa", "nasin", "nena", "ni", "nimi", "noka",
    "oko", "olin", "ona", "open",
    "pakala", "pali", "palisa", "pan", "pana", "pilin", "pimeja", "pini", "pipi", "poka", "poki", "pona", "pu",
    "seli", "selo", "sewi", "sijelo", "sike", "sin", "sina", "sinpin", "sitelen", "soko", "sona", "soweli", "suli", "suno", "supa", "suwi",
    "tan", "taso", "tawa", "telo", "tenpo", "toki", "tomo", "tonsi", "tu",
    "unpa", "uta", "utala",
    "walo", "wan", "waso", "wawa", "weka", "wile",
)

VOCAB_140: tuple[str, ...] = CONTROL_AND_PUNCT_11 + TOKI_LEXICON_129
assert len(VOCAB_140) == V_140

TOKEN_TO_ID_140: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB_140)}
ID_TO_TOKEN_140: dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB_140)}

ORTHO_ALIASES: dict[str, str] = {
    "ali": "ale",
    "!": ".",
    ";": ".",
}

HARD_OPEN_TAILS = {"la", ",", ":", "li", "e", "pi", "tan", "kepeken", "en", "anu"}
PREP_OR_VERB_TAILS = {"lon", "tawa", "sama"}
ALLOWED_PROPN_HEAD_IDS_140 = frozenset(
    TOKEN_TO_ID_140[w] for w in ("jan", "ma", "tomo", "toki", "lipu", "kulupu", "nasin", "mun", "soweli", "ilo")
)
TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+|[.,:?\[\]!;]")
STRICT_CV_PROPN_RE = re.compile(r"^[A-Z][a-z]+$")
DRIVE_PATH_REDACT_RE = re.compile(r"[A-Za-z]:\\[^\s'\"<>|]+")


def sanitize_display_message(msg: str) -> str:
    return DRIVE_PATH_REDACT_RE.sub("<local-path>", msg)


def set_console_title(title: str = CONSOLE_TITLE) -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleTitleW(title)
        except Exception:
            pass
    if sys.stdout.isatty():
        try:
            sys.stdout.write(f"\033]0;{title}\007")
            sys.stdout.flush()
        except Exception:
            pass


def clear_terminal() -> None:
    if not sys.stdout.isatty():
        return
    if os.name == "nt":
        os.system("cls")
    else:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()


def replace_exclamation_marks(raw_text: str) -> str:
    """Replaces ASCII exclamation marks (`0x21`, `!`) and full-width punctuation cleanly into `.` or `?`."""
    s = (
        raw_text.replace("！", "!")
        .replace("？", "?")
        .replace("。", ".")
        .replace("，", ",")
        .replace("：", ":")
    )
    s = re.sub(r"[?!]*\?[?!]*", "?", s)
    s = re.sub(r"\x21+", ".", s)
    s = re.sub(r"\.{2,}", ".", s)
    return s.strip()


def normalize_chat_turn(user_text: str) -> str:
    """Replaces `!` (0x21) -> `.` and appends `?` or `.` when terminal punctuation is omitted."""
    s = replace_exclamation_marks(user_text)
    if len(s) == 0 or s[-1] in (".", "?", ":"):
        return s
    words = s.split()
    low_words = [w.lower().strip(",:") for w in words]
    if not low_words:
        return s
    last_w = low_words[-1]
    if last_w in HARD_OPEN_TAILS:
        return s
    if last_w in PREP_OR_VERB_TAILS:
        if len(low_words) == 1 or (
            len(low_words) >= 3 and low_words[-2] not in ("mi", "sina", "li", "o", "ala", "wile", "ken", "kama")
        ):
            return s
    has_x_ala_x = any(
        k >= 1 and k + 1 < len(low_words) and low_words[k] == "ala" and low_words[k - 1] == low_words[k + 1]
        for k in range(1, len(low_words) - 1)
    )
    if "seme" in low_words or has_x_ala_x:
        return s + "?"
    return s + "."


def tokenize_toki_140(text: str, allow_oov_fold: bool = True) -> list[int] | None:
    pre = replace_exclamation_marks(text)
    cleaned = re.sub(r'[“”"‘’\'«»„`]', " ", pre).strip()
    if not cleaned:
        return None
    raw_toks = TOKEN_SPLIT_RE.findall(cleaned)
    if not raw_toks:
        return None

    ids: list[int] = []
    for rt in raw_toks:
        mapped = ORTHO_ALIASES.get(rt, ORTHO_ALIASES.get(rt.lower(), rt))
        prev_is_propn_head = bool(ids and ids[-1] in ALLOWED_PROPN_HEAD_IDS_140)

        if rt[0].isupper() and prev_is_propn_head and STRICT_CV_PROPN_RE.match(rt):
            if ids[-1] != 3:
                ids.append(3)
            continue

        if mapped in TOKEN_TO_ID_140:
            ids.append(TOKEN_TO_ID_140[mapped])
        elif mapped.lower() in TOKEN_TO_ID_140:
            ids.append(TOKEN_TO_ID_140[mapped.lower()])
        elif rt.isdigit():
            if not ids or ids[-1] != 4:
                ids.append(4)
        elif STRICT_CV_PROPN_RE.match(rt) or allow_oov_fold:
            if not ids or ids[-1] != 3:
                ids.append(3)
        else:
            return None
    return ids


def format_toki_tokens(ids: list[int]) -> str:
    toks = [ID_TO_TOKEN_140[i] for i in ids if i >= 3]
    out: list[str] = []
    for t in toks:
        if t in (".", ",", ":", "?") and out:
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out)


def unpermute_llamacpp_rope_to_hf(w: np.ndarray, n_heads: int) -> np.ndarray:
    out_dim, in_dim = w.shape
    head_dim = out_dim // n_heads
    return w.reshape(n_heads, head_dim // 2, 2, in_dim).swapaxes(1, 2).reshape(out_dim, in_dim)


def load_gguf_v3_cartridge(gguf_path: Path) -> tuple[LlamaForCausalLM, dict[str, object]]:
    buf = gguf_path.read_bytes()
    if buf[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic in {gguf_path.name}")
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if ver != 3:
        raise ValueError(f"Unsupported GGUF version {ver}")
    ptr = 24

    def _r_str(p: int) -> tuple[str, int]:
        ln = struct.unpack_from("<Q", buf, p)[0]
        p += 8
        return buf[p : p + ln].decode("utf-8"), p + ln

    def _r_val(vt: int, p: int) -> tuple[object, int]:
        if vt in (0, 1, 7):
            return struct.unpack_from("<B", buf, p)[0], p + 1
        if vt in (2, 3):
            return struct.unpack_from("<H", buf, p)[0], p + 2
        if vt == 4:
            return struct.unpack_from("<I", buf, p)[0], p + 4
        if vt == 5:
            return struct.unpack_from("<i", buf, p)[0], p + 4
        if vt == 6:
            return struct.unpack_from("<f", buf, p)[0], p + 4
        if vt == 8:
            return _r_str(p)
        if vt == 9:
            at, al = struct.unpack_from("<IQ", buf, p)
            p += 12
            arr = []
            for _ in range(al):
                v_i, p = _r_val(at, p)
                arr.append(v_i)
            return arr, p
        if vt in (10, 11, 12):
            return struct.unpack_from("<Q", buf, p)[0], p + 8
        raise ValueError(f"Unsupported GGUF value type: {vt}")

    kvs: dict[str, object] = {}
    for _ in range(n_kv):
        k_s, ptr = _r_str(ptr)
        vt = struct.unpack_from("<I", buf, ptr)[0]
        ptr += 4
        kvs[k_s], ptr = _r_val(vt, ptr)

    t_infos = []
    qtypes_seen: set[int] = set()
    for _ in range(n_tensors):
        tn, ptr = _r_str(ptr)
        nd = struct.unpack_from("<I", buf, ptr)[0]
        ptr += 4
        dims = struct.unpack_from(f"<{nd}Q", buf, ptr)
        ptr += 8 * nd
        gt, off = struct.unpack_from("<IQ", buf, ptr)
        ptr += 12
        if nd == 2:
            qtypes_seen.add(int(gt))
        t_infos.append((tn, dims, gt, off))

    align = int(kvs.get("general.alignment", 32))  # type: ignore[arg-type]
    data_base = ((ptr + align - 1) // align) * align

    n_layers = int(kvs["llama.block_count"])  # type: ignore[arg-type]
    d = int(kvs["llama.embedding_length"])  # type: ignore[arg-type]
    d_ff = int(kvs["llama.feed_forward_length"])  # type: ignore[arg-type]
    n_heads = int(kvs["llama.attention.head_count"])  # type: ignore[arg-type]
    n_kv_heads = int(kvs["llama.attention.head_count_kv"])  # type: ignore[arg-type]

    cfg = LlamaConfig(
        vocab_size=V_140,
        hidden_size=d,
        intermediate_size=d_ff,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        max_position_embeddings=int(kvs.get("llama.context_length", 512)),  # type: ignore[arg-type]
        rms_norm_eps=float(kvs.get("llama.attention.layer_norm_rms_epsilon", 1e-5)),  # type: ignore[arg-type]
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    cfg._attn_implementation = "eager"

    gguf_to_hf = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}
    for li in range(n_layers):
        gguf_to_hf[f"blk.{li}.attn_norm.weight"] = f"model.layers.{li}.input_layernorm.weight"
        gguf_to_hf[f"blk.{li}.ffn_norm.weight"] = f"model.layers.{li}.post_attention_layernorm.weight"
        gguf_to_hf[f"blk.{li}.attn_q.weight"] = f"model.layers.{li}.self_attn.q_proj.weight"
        gguf_to_hf[f"blk.{li}.attn_k.weight"] = f"model.layers.{li}.self_attn.k_proj.weight"
        gguf_to_hf[f"blk.{li}.attn_v.weight"] = f"model.layers.{li}.self_attn.v_proj.weight"
        gguf_to_hf[f"blk.{li}.attn_output.weight"] = f"model.layers.{li}.self_attn.o_proj.weight"
        gguf_to_hf[f"blk.{li}.ffn_gate.weight"] = f"model.layers.{li}.mlp.gate_proj.weight"
        gguf_to_hf[f"blk.{li}.ffn_up.weight"] = f"model.layers.{li}.mlp.up_proj.weight"
        gguf_to_hf[f"blk.{li}.ffn_down.weight"] = f"model.layers.{li}.mlp.down_proj.weight"

    sd: dict[str, torch.Tensor] = {}
    for tn, dims, gt, off in t_infos:
        n_el = 1
        for dm in dims:
            n_el *= int(dm)
        p0 = data_base + int(off)
        if gt == GGML_TYPE_F32:
            arr = np.frombuffer(buf, dtype=np.float32, count=n_el, offset=p0).copy()
        elif gt == GGML_TYPE_F16:
            arr = np.frombuffer(buf, dtype=np.float16, count=n_el, offset=p0).astype(np.float32)
        elif gt == GGML_TYPE_Q8_0:
            n_blk = n_el // 32
            out = np.empty((n_blk, 32), dtype=np.float32)
            for bi in range(n_blk):
                bp = p0 + bi * 34
                sc = float(np.frombuffer(buf, dtype=np.float16, count=1, offset=bp)[0])
                qs = np.frombuffer(buf, dtype=np.int8, count=32, offset=bp + 2).astype(np.float32)
                out[bi] = sc * qs
            arr = out.reshape(-1)
        elif gt == GGML_TYPE_Q4_0:
            n_blk = n_el // 32
            out = np.empty((n_blk, 32), dtype=np.float32)
            for bi in range(n_blk):
                bp = p0 + bi * 18
                sc = float(np.frombuffer(buf, dtype=np.float16, count=1, offset=bp)[0])
                pk = np.frombuffer(buf, dtype=np.uint8, count=16, offset=bp + 2)
                lo = (pk & 0x0F).astype(np.int16) - 8
                hi = (pk >> 4).astype(np.int16) - 8
                out[bi, :16] = sc * lo.astype(np.float32)
                out[bi, 16:] = sc * hi.astype(np.float32)
            arr = out.reshape(-1)
        else:
            raise ValueError(f"Unsupported ggml tensor type {gt}")

        if len(dims) == 2:
            mat = arr.reshape((int(dims[1]), int(dims[0])))
            if tn.endswith(".attn_q.weight"):
                mat = unpermute_llamacpp_rope_to_hf(mat, n_heads)
            elif tn.endswith(".attn_k.weight"):
                mat = unpermute_llamacpp_rope_to_hf(mat, n_kv_heads)
            sd[gguf_to_hf[tn]] = torch.from_numpy(mat)
        else:
            sd[gguf_to_hf[tn]] = torch.from_numpy(arr)

    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    mdl = LlamaForCausalLM(cfg).eval()
    mdl.load_state_dict(sd, strict=True)
    mdl.tie_weights()

    if GGML_TYPE_Q4_0 in qtypes_seen:
        q_label = "GGUF Q4_0"
    elif GGML_TYPE_Q8_0 in qtypes_seen:
        q_label = "GGUF Q8_0"
    elif GGML_TYPE_F16 in qtypes_seen:
        q_label = "GGUF F16"
    else:
        q_label = "GGUF F32"

    f_bytes = gguf_path.stat().st_size
    info: dict[str, object] = {
        "file": gguf_path.name,
        "bytes": f_bytes,
        "kib": f_bytes / 1024.0,
        "format": q_label,
        "params": sum(p.numel() for n, p in mdl.named_parameters() if n != "lm_head.weight"),
        "layers": n_layers,
        "d": d,
        "ctx": int(cfg.max_position_embeddings),
    }
    _warmup_model(mdl)
    return mdl, info


@torch.no_grad()
def _forward_last_logits_cached(
    model: LlamaForCausalLM,
    input_ids: torch.Tensor,
    kv_state: object | None,
) -> tuple[torch.Tensor, object | None]:
    fwd_params = inspect.signature(model.forward).parameters
    kwargs: dict[str, object] = {"input_ids": input_ids, "use_cache": True}
    if "logits_to_keep" in fwd_params:
        kwargs["logits_to_keep"] = 1
    if kv_state is not None:
        if "cache" in fwd_params:
            kwargs["cache"] = kv_state
        else:
            kwargs["past_key_values"] = kv_state
    out = model(**kwargs)
    next_kv = getattr(out, "past_key_values", None)
    if next_kv is None:
        next_kv = getattr(out, "cache", None)
    return out.logits[0, -1].clone(), next_kv


@torch.no_grad()
def _warmup_model(model: LlamaForCausalLM) -> None:
    dev = next(model.parameters()).device
    dummy = torch.tensor([[1, TOKEN_TO_ID_140["toki"], 5]], dtype=torch.long, device=dev)
    step2 = torch.tensor([[TOKEN_TO_ID_140["pona"]]], dtype=torch.long, device=dev)
    for _ in range(2):
        _, kv = _forward_last_logits_cached(model, dummy, None)
        _, _ = _forward_last_logits_cached(model, step2, kv)


def _locate_cartridge_file(rel_candidates: list[str], extra_root: Path | None = None) -> Path:
    roots = [APP_ROOT, APP_ROOT.parent]
    if extra_root is not None:
        roots.insert(0, extra_root)
    for r in roots:
        for rel in rel_candidates:
            cand = r / rel
            if cand.exists():
                return cand
    raise FileNotFoundError(f"Cartridge file not found ({rel_candidates[0]})")


def _load_safetensors_pure_torch(st_path: Path) -> dict[str, torch.Tensor]:
    raw = st_path.read_bytes()
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    dtype_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    tensors: dict[str, torch.Tensor] = {}
    mv = memoryview(raw)
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        dt_str = str(meta["dtype"])
        s_off, e_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        shape = tuple(int(x) for x in meta["shape"])
        t = torch.frombuffer(bytearray(mv[base + s_off : base + e_off]), dtype=dtype_map[dt_str]).reshape(shape)
        tensors[name] = t.to(torch.float32).clone()
    return tensors


def load_showcase_variant(key: str, model_root: Path | None = None) -> tuple[LlamaForCausalLM, dict[str, object]]:
    k = key.lower().strip()
    if k.endswith(".gguf") and Path(k).exists():
        return load_gguf_v3_cartridge(Path(k))

    gguf_map: dict[str, str] = {
        "q8": "underPlumber-toki-pona-30k-4l-q8_0.gguf",
        "4l-q8": "underPlumber-toki-pona-30k-4l-q8_0.gguf",
        "q4": "underPlumber-toki-pona-30k-4l-q4_0.gguf",
        "4l": "underPlumber-toki-pona-30k-4l-q4_0.gguf",
        "4l-q4": "underPlumber-toki-pona-30k-4l-q4_0.gguf",
        "3l-q8": "underPlumber-toki-pona-30k-3l-q8_0.gguf",
        "3l": "underPlumber-toki-pona-30k-3l-q4_0.gguf",
        "3l-q4": "underPlumber-toki-pona-30k-3l-q4_0.gguf",
        "2l-q8": "underPlumber-toki-pona-30k-2l-q8_0.gguf",
        "2l": "underPlumber-toki-pona-30k-2l-q4_0.gguf",
        "2l-q4": "underPlumber-toki-pona-30k-2l-q4_0.gguf",
    }
    if k in gguf_map:
        fname = gguf_map[k]
        fp = _locate_cartridge_file(
            [f"gguf/{fname}", f"toki-pona-30k/gguf/{fname}", fname],
            extra_root=model_root,
        )
        return load_gguf_v3_cartridge(fp)

    if k in ("bf16", "4l-bf16", "3l-bf16", "2l-bf16", "safetensors"):
        sub = "3L" if k == "3l-bf16" else ("2L" if k == "2l-bf16" else "4L")
        st_path = _locate_cartridge_file(
            [f"weights/{sub}/model.safetensors", f"toki-pona-30k/weights/{sub}/model.safetensors"],
            extra_root=model_root,
        )
        w_dir = st_path.parent
        cfg = LlamaConfig.from_json_file(str(w_dir / "config.json"))
        cfg._attn_implementation = "eager"
        sd_hf = _load_safetensors_pure_torch(st_path)
        sd_hf["lm_head.weight"] = sd_hf["model.embed_tokens.weight"]
        mdl = LlamaForCausalLM(cfg).eval()
        mdl.load_state_dict(sd_hf, strict=True)
        mdl.tie_weights()
        f_bytes = st_path.stat().st_size
        info = {
            "file": f"{sub}/model.safetensors",
            "bytes": f_bytes,
            "kib": f_bytes / 1024.0,
            "format": "BF16 Safetensors",
            "params": sum(p.numel() for n, p in mdl.named_parameters() if n != "lm_head.weight"),
            "layers": int(cfg.num_hidden_layers),
            "d": int(cfg.hidden_size),
            "ctx": int(cfg.max_position_embeddings),
        }
        _warmup_model(mdl)
        return mdl, info

    raise ValueError("Supported keys: q8, q4, 3l-q8, 3l-q4, 2l-q8, 2l-q4, 4l-bf16")


def find_turn_boundary_cut(tokens: list[int], max_tail_len: int) -> list[int]:
    if len(tokens) <= max_tail_len:
        return list(tokens)
    tail = list(tokens[-max_tail_len:])
    for idx, tid in enumerate(tail[:-8]):
        if tid in (5, 8):
            return tail[idx + 1 :]
    return tail


def build_sliding_context(
    turn_history: list[list[int]],
    window_enabled: bool,
    window_turns: int,
    max_ctx_tokens: int,
) -> list[int]:
    selected = turn_history[-window_turns:] if (window_enabled and window_turns > 0) else turn_history
    flat: list[int] = []
    for t_ids in selected:
        flat.extend(t_ids)
    budget = min(SLIDING_TOKEN_HORIZON, max_ctx_tokens - 24) if window_enabled else max(128, max_ctx_tokens - 24)
    if len(flat) > budget:
        flat = find_turn_boundary_cut(flat, budget)
    return flat


@torch.no_grad()
def generate_chat_turn(
    model: LlamaForCausalLM,
    active_history_ids: list[int],
    raw_user_text: str,
    mode: str,
    temperature: float,
    rng: np.random.Generator,
    top_k: int = 8,
    top_p: float = 0.95,
    max_new_tokens: int = 32,
) -> dict[str, object] | None:
    norm_text = normalize_chat_turn(raw_user_text) if mode == "chat" else replace_exclamation_marks(raw_user_text)
    user_ids = tokenize_toki_140(norm_text, allow_oov_fold=True)
    if not user_ids:
        return None

    punct_set = {5, 6, 7, 8, 9, 10}
    u_norm: list[int] = []
    for tid in user_ids:
        if tid in punct_set and u_norm and u_norm[-1] in punct_set:
            if tid in (5, 8):
                u_norm[-1] = tid
            continue
        u_norm.append(tid)

    is_finished = bool(u_norm and u_norm[-1] in (5, 8))
    is_reply = (mode == "chat" and is_finished)

    max_ctx_lim = max(256, int(getattr(model.config, "max_position_embeddings", 512)))
    combined_ctx = list(active_history_ids) + u_norm
    if len(combined_ctx) > max_ctx_lim - (max_new_tokens + 2):
        combined_ctx = find_turn_boundary_cut(combined_ctx, max_ctx_lim - (max_new_tokens + 2))

    # Pin <BOS> (ID 1) permanently at position 0 ahead of the sliding turn window
    full_in = [1] + combined_ctx

    dev = next(model.parameters()).device
    inp_tensor = torch.tensor([full_in], dtype=torch.long, device=dev)

    t_start = time.perf_counter()
    logits, kv_state = _forward_last_logits_cached(model, inp_tensor, None)
    gen_ids: list[int] = []
    steps_evaluated = 0

    for step_i in range(max_new_tokens):
        logits[0] = -1e9
        logits[1] = -1e9
        if step_i == 0:
            logits[2] = -1e9

        if temperature <= 1e-4:
            nxt = int(torch.argmax(logits).item())
        else:
            k_eff = min(max(1, top_k), V_140)
            vals, idxs = torch.topk(logits / float(temperature), k=k_eff)
            probs = torch.softmax(vals, dim=-1)
            if 0.0 < top_p < 1.0 and k_eff > 1:
                csum = torch.cumsum(probs, dim=-1)
                keep = csum <= top_p
                keep[0] = True
                first_over = int(keep.sum().item())
                if first_over < k_eff:
                    keep[first_over] = True
                probs = torch.where(keep, probs, torch.zeros_like(probs))
            p_np = probs.detach().cpu().numpy().astype(np.float64)
            p_np /= p_np.sum()
            nxt = int(idxs[int(rng.choice(len(p_np), p=p_np))].item())

        steps_evaluated += 1
        if nxt == 2:
            break

        gen_ids.append(nxt)
        if mode in ("chat", "complete") and nxt in (5, 8):
            break

        if step_i + 1 < max_new_tokens:
            step_in = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            logits, kv_state = _forward_last_logits_cached(model, step_in, kv_state)

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    latency_ms = elapsed_s * 1000.0
    tok_per_sec = float(max(1, steps_evaluated)) / elapsed_s

    clean_gen = [t for t in gen_ids if t != 2]
    shown_ids = clean_gen if is_reply else (u_norm + clean_gen)
    turn_record_ids = u_norm + clean_gen
    active_ctx_count = min(max_ctx_lim, 1 + len(combined_ctx) + len(clean_gen))

    return {
        "is_reply": is_reply,
        "normalized_user": format_toki_tokens(u_norm),
        "display_text": format_toki_tokens(shown_ids),
        "turn_record_ids": turn_record_ids,
        "latency_ms": latency_ms,
        "tok_per_sec": tok_per_sec,
        "ctx_used": active_ctx_count,
        "ctx_max": max_ctx_lim,
    }


class TranscriptRecorder:
    """Plain-text transcript exporter (`--save-log`) with zero local paths or OS account info."""

    def __init__(self, target_path: Path | None) -> None:
        self.target_path = target_path
        self.entries: list[dict[str, object]] = []
        self.header: dict[str, object] = {}

    @property
    def display_name(self) -> str:
        if self.target_path is None:
            return "OFF"
        return self.target_path.name

    def set_header(self, info: dict[str, object], mode: str, temp: float, win_on: bool, win_turns: int) -> None:
        self.header = {
            "file": info["file"],
            "bytes": info["bytes"],
            "kib": info["kib"],
            "format": info["format"],
            "params": info["params"],
            "ctx": info["ctx"],
            "mode": mode,
            "temp": temp,
            "win": f"BOS + recent {win_turns} turns" if win_on else "BOS + unlimited (512-tok)",
        }
        self.flush()

    def add_turn(self, turn_no: int, user_s: str, reply_s: str, hw_s: str) -> None:
        self.entries.append({"type": "turn", "turn": turn_no, "user": user_s, "reply": reply_s, "hw": hw_s})
        self.flush()

    def add_marker(self, note: str) -> None:
        self.entries.append({"type": "note", "note": note})
        self.flush()

    def clear(self) -> None:
        self.entries.clear()
        self.flush()

    def flush(self) -> None:
        if self.target_path is None or not self.header:
            return
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        h = self.header
        lines = [
            "=" * 84,
            f"{CONSOLE_TITLE}",
            f"Model: {h['file']} ({h['bytes']:,} Bytes / {float(h['kib']):.1f} KiB | {int(h['params']):,} params | {h['format']})",
            f"Config: mode={h['mode']} | temp={float(h['temp']):.2f} | window={h['win']} | ctx_max={h['ctx']} tok",
            "=" * 84,
            "",
        ]
        for item in self.entries:
            if item["type"] == "note":
                lines.extend([f"--- [{item['note']}] ---", ""])
            else:
                t_no = int(item["turn"])  # type: ignore[arg-type]
                lines.extend(
                    [
                        f"[Turn {t_no:02d}] toki > {item['user']}",
                        f"          30k  > {item['reply']}",
                        f"                 {item['hw']}",
                        "",
                    ]
                )
        self.target_path.write_text("\n".join(lines), encoding="utf-8")


def print_banner(
    info: dict[str, object],
    mode: str,
    temp: float,
    win_on: bool,
    win_turns: int,
    recorder: TranscriptRecorder,
) -> None:
    win_desc = f"BOS + recent {win_turns}-turn sliding" if win_on else "BOS + unlimited (512 tokens)"
    log_desc = f"ON ({recorder.display_name})" if recorder.target_path is not None else "OFF (enable with --save-log)"
    print("=" * 90)
    print(f"  {CONSOLE_TITLE}")
    print("=" * 90)
    print(
        f"  * Model File : {info['file']} "
        f"({int(info['bytes']):,} Bytes / {float(info['kib']):.1f} KiB | {int(info['params']):,} params | {info['format']})"
    )
    print(f"  * Runtime    : mode={mode} | temp={temp:.2f} | window={win_desc} | log={log_desc}")
    print("  * Examples   :")
    print("      - Verse / Q&A    : mun pimeja li lukin e telo suli.  ->  mun pimeja li lukin e seme?")
    print("      - State / Recall : mi jo e kala suli!  ->  mi jo e seme?  ->  tenpo ni la mi jo e kili.")
    print("      - Negation / Cat : mi moku ala e pan. mi moku e kili. mi moku e seme? / laso li kule anu seme?")
    print("  * Commands   : /window [on|off|inf|14] | /model <q8|q4|3l-q8|3l-q4|2l-q8|2l-q4|4l-bf16>")
    print("                 /temp <0.0~1.2> | /mode <chat|complete|verse> | /clear | /reset | /vocab | /quit")
    print("=" * 90)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

    set_console_title(CONSOLE_TITLE)

    parser = argparse.ArgumentParser(prog="showcase_cli.py", add_help=True)
    parser.add_argument("--model", type=str, default="q8", help="Cartridge variant (default: q8, or q4, 3l-q8, 2l-q4, 4l-bf16)")
    parser.add_argument("--temp", type=float, default=0.72, help="Sampling temperature (0.0 = deterministic greedy)")
    parser.add_argument("--window", type=int, default=DEFAULT_SLIDING_TURNS, help="Recent N-turn sliding window (default: 14, 0 = unlimited)")
    parser.add_argument("--unlimited", action="store_true", help="Disable 14-turn sliding cap (accumulate up to 512 tokens)")
    parser.add_argument(
        "--save-log",
        nargs="?",
        const="showcase_transcript.txt",
        default=None,
        help="Save clean plain-text conversation transcript (optional filename; default: showcase_transcript.txt)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for deterministic reproduction")
    parser.add_argument("--no-cls", action="store_true", help="Skip initial terminal screen clear")
    args = parser.parse_args()

    if not args.no_cls:
        clear_terminal()
    set_console_title(CONSOLE_TITLE)

    try:
        model, model_info = load_showcase_variant(args.model)
    except Exception as exc:
        print(f"[Error] Failed to load cartridge: {sanitize_display_message(str(exc))}")
        sys.exit(1)

    mode = "chat"
    temp = max(0.0, min(1.5, float(args.temp)))
    window_enabled = (not args.unlimited) and (args.window > 0)
    window_turns = max(1, min(64, args.window)) if args.window > 0 else DEFAULT_SLIDING_TURNS
    rng = np.random.default_rng(args.seed)

    log_path: Path | None = None
    if args.save_log:
        raw_lp = Path(args.save_log)
        log_path = raw_lp if raw_lp.is_absolute() else (APP_ROOT / raw_lp)
    recorder = TranscriptRecorder(log_path)
    recorder.set_header(model_info, mode, temp, window_enabled, window_turns)

    turn_history: list[list[int]] = []
    turn_no = 0

    print_banner(model_info, mode, temp, window_enabled, window_turns, recorder)

    while True:
        win_tag = f"win={window_turns}" if window_enabled else "win=inf"
        try:
            raw_in = input(f"\n[Turn {turn_no + 1:02d} | {win_tag} | {mode}] toki > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\npona tawa sina!")
            break

        if not raw_in:
            continue

        if raw_in.startswith("/"):
            parts = raw_in.split()
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit", "/q"):
                print("tawa pona!")
                break

            if cmd in ("/clear", "/cls"):
                clear_terminal()
                set_console_title(CONSOLE_TITLE)
                print_banner(model_info, mode, temp, window_enabled, window_turns, recorder)
                continue

            if cmd == "/reset":
                turn_history.clear()
                turn_no = 0
                recorder.add_marker("session reset")
                print("  -> [Context Reset] Ready for new session (Turn 01).")
                continue

            if cmd in ("/window", "/win"):
                if len(parts) == 1:
                    window_enabled = not window_enabled
                else:
                    arg_w = parts[1].lower()
                    if arg_w in ("off", "inf", "unlimited", "0", "none"):
                        window_enabled = False
                    elif arg_w == "on":
                        window_enabled = True
                    else:
                        try:
                            nw = int(arg_w)
                            if nw <= 0:
                                window_enabled = False
                            else:
                                window_turns = max(1, min(64, nw))
                                window_enabled = True
                        except ValueError:
                            print("  -> Usage: /window [on|off|inf|14]")
                            continue
                recorder.set_header(model_info, mode, temp, window_enabled, window_turns)
                desc_w = f"ON (BOS + recent {window_turns}-turn sliding)" if window_enabled else "OFF (BOS + unlimited 512 tokens)"
                print(f"  -> [Sliding Window] {desc_w}")
                continue

            if cmd == "/mode" and len(parts) >= 2 and parts[1].lower() in ("chat", "complete", "verse"):
                mode = parts[1].lower()
                recorder.set_header(model_info, mode, temp, window_enabled, window_turns)
                print(f"  -> [Mode Updated] mode = {mode}")
                continue

            if cmd == "/temp" and len(parts) >= 2:
                try:
                    temp = max(0.0, min(1.5, float(parts[1])))
                    recorder.set_header(model_info, mode, temp, window_enabled, window_turns)
                    print(f"  -> [Temperature Updated] temp = {temp:.2f}")
                except ValueError:
                    print("  -> Enter a numeric value (e.g., /temp 0.0 or /temp 0.72)")
                continue

            if cmd in ("/model", "/quant") and len(parts) >= 2:
                try:
                    model, model_info = load_showcase_variant(parts[1])
                    turn_history.clear()
                    turn_no = 0
                    set_console_title(CONSOLE_TITLE)
                    recorder.add_marker(f"model -> {model_info['file']} ({int(model_info['bytes']):,} B / {float(model_info['kib']):.1f} KiB)")
                    recorder.set_header(model_info, mode, temp, window_enabled, window_turns)
                    print(
                        f"  -> [Model Loaded] {model_info['file']} "
                        f"({int(model_info['bytes']):,} Bytes / {float(model_info['kib']):.1f} KiB | {int(model_info['params']):,} params)"
                    )
                except Exception as exc:
                    print(f"  -> Model switch error: {sanitize_display_message(str(exc))}")
                continue

            if cmd == "/vocab":
                words = [ID_TO_TOKEN_140[i] for i in range(11, V_140)]
                print(f"  -> [V=140 Official Toki Pona Lexicon ({len(words)} words + 11 control/punctuation tokens)]:")
                for i in range(0, len(words), 15):
                    print("     " + " ".join(words[i : i + 15]))
                continue

            print("  -> Commands: /window [on|off|inf|14] | /model <q8|q4|3l-q8|3l-q4|2l-q8|2l-q4|4l-bf16> | /temp <val> | /mode <chat|complete|verse> | /clear | /reset | /vocab | /quit")
            continue

        max_ctx = int(model_info["ctx"])  # type: ignore[arg-type]
        active_ctx_ids = build_sliding_context(turn_history, window_enabled, window_turns, max_ctx)
        res = generate_chat_turn(
            model=model,
            active_history_ids=active_ctx_ids,
            raw_user_text=raw_in,
            mode=mode,
            temperature=temp,
            rng=rng,
        )
        if res is None:
            print("  -> Please enter valid Toki Pona words (e.g., toki! / mi jo e kala suli.).")
            continue

        turn_no += 1
        turn_history.append(list(res["turn_record_ids"]))  # type: ignore[arg-type]

        hw_line = (
            f"[{int(model_info['bytes']):,} B ({float(model_info['kib']):.1f} KiB) {model_info['format']} | "
            f"{float(res['latency_ms']):.1f} ms | "
            f"{float(res['tok_per_sec']):,.1f} tok/s | "
            f"ctx {int(res['ctx_used'])}/{int(res['ctx_max'])} tok]"
        )

        tag = "30k" if bool(res["is_reply"]) else "30k (complete)"
        print(f"  {tag} > {res['display_text']}")
        print(f"        {hw_line}")

        recorder.add_turn(
            turn_no=turn_no,
            user_s=str(res["normalized_user"]),
            reply_s=str(res["display_text"]),
            hw_s=hw_line,
        )


if __name__ == "__main__":
    main()
