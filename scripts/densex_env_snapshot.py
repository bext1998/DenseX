#!/usr/bin/env python3
"""DenseX env-default snapshot check.

Parses the two documented read points and fails when a DENSEX_* switch is added,
removed, or gets a different value when the environment is unset:

  ggml/src/ggml-cuda/ggml-cuda.cu   (CUDA backend)
  engine/src/llama-densex-env.cpp          (llama layer)

The check is deliberately narrow: it understands the current expression shapes and
reports "cannot parse" instead of guessing.  A legitimate default change updates
scripts/densex_env_defaults.json in the same commit, so the diff is visible.

No GPU, no build: pure source parsing.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA_REL = "ggml/src/ggml-cuda/ggml-cuda.cu"
LLAMA_REL = "engine/src/llama-densex-env.cpp"
SNAPSHOT = ROOT / "scripts/densex_env_defaults.json"

# field name in the struct -> source file (relative to the repo root)
SITES = {
    "DENSEX_FA_DECODE_MMA": ("ggml/src/ggml-cuda/ggml-cuda.cu", "fa_decode_mma"),
    # mmq.cu 用 static lambda 求值，沒有 e.<field> 指派；走 __return__ 形狀。
    "DENSEX_HPLQ_MMQ": ("ggml/src/ggml-cuda/mmq.cu", "__return__"),
    "DENSEX_FA_DECODE_MMA_ADA": ("ggml/src/ggml-cuda/ggml-cuda.cu", "fa_decode_mma_ada"),
    "DENSEX_MMQ_SLOTS": ("ggml/src/ggml-cuda/ggml-cuda.cu", "mmq_slots"),
    "DENSEX_MMVQ_MAX": ("ggml/src/ggml-cuda/ggml-cuda.cu", "mmvq_max"),
    "DENSEX_GRAPH_VERIFY": ("ggml/src/ggml-cuda/ggml-cuda.cu", "graph_verify"),
    "DENSEX_GDN_DEFERRED": ("engine/src/llama-densex-env.cpp", "gdn_deferred"),
    "DENSEX_DRAFT_VOCAB_ORDER": ("engine/src/llama-densex-env.cpp", "draft_vocab_order"),
    "DENSEX_DRAFT_VOCAB": ("engine/src/llama-densex-env.cpp", "draft_vocab"),
    "DENSEX_KV_VMM": ("engine/src/llama-densex-env.cpp", "kv_vmm"),
    "DENSEX_KV_LAZY": ("engine/src/llama-densex-env.cpp", "kv_lazy"),
    "DENSEX_KV_LAZY_CELLS": ("engine/src/llama-densex-env.cpp", "kv_lazy_cells"),
    "DENSEX_LOGITS_ARGMAX": ("tools/server/server-context.cpp", "__return__"),
    "DENSEX_LATE_SYSTEM": ("engine/common/chat.cpp", "late_system"),
}
SCAN_DIRS = ("engine/src", "ggml", "engine/common", "tools")
SCAN_SUFFIXES = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}


def _line(text, pat):
    for line in text.splitlines():
        if re.search(pat, line):
            return line.strip()
    return None


def _states(expr):
    """回傳 (未設定, =1, =0) 三種環境值下的結果，只支援現有表達式形狀。

    比對的是完整表達式（變數名用反向參照綁定），不是子字串：任何字元層級的改寫都
    解析失敗，而不是沿用舊的三態。解析不了就拋 ValueError，不猜。
    """
    e = " ".join(expr.split())
    for pattern, states in _STATE_PATTERNS:
        m = pattern.fullmatch(e)
        if m:
            unset, one, zero = states
            if unset is None:            # 常數由表達式本身決定（atoll 的第二個群組）
                unset = int(m.group(2))
            return (unset, one, zero)
    raise ValueError(f"cannot parse default expression: {expr!r}")


# 每個形狀的完整表達式；(?P<v>…) 讓同一個變數名在整串裡保持一致。
_ATOM = r"(?P<v>\w+)"
_STATE_PATTERNS = [
    # e.x = X == nullptr || atoi(X) != 0;           預設開，=0 關
    (re.compile(rf"{_ATOM} == nullptr \|\| atoi\((?P=v)\) != 0"), (True, True, False)),
    # e.x = X != nullptr && atoi(X) != 0[ ? 1 : 0]; 預設關
    (re.compile(rf"{_ATOM} != nullptr && atoi\((?P=v)\) != 0(?: \? 1 : 0)?"), (False, True, False)),
    # e.x = X == nullptr ? -1 : (atoi(X) != 0 ? 1 : 0)
    (re.compile(rf"{_ATOM} == nullptr \? -1 : \(atoi\((?P=v)\) != 0 \? 1 : 0\)"), (-1, 1, 0)),
    # e.x = X != nullptr ? atoi(X) : -1
    (re.compile(rf"{_ATOM} != nullptr \? atoi\((?P=v)\) : -1"), (-1, 1, 0)),
    # e.x = X != nullptr ? std::string(X) : std::string()
    (re.compile(rf"{_ATOM} != nullptr \? std::string\((?P=v)\) : std::string\(\)"), ("", "1", "0")),
    # e.x = X != nullptr ? (int64_t) atoll(X) : (int64_t) <constant>
    (re.compile(rf"{_ATOM} != nullptr \? \(int64_t\) atoll\((?P=v)\) : \(int64_t\) 0"), (0, 1, 0)),
    (re.compile(rf"{_ATOM} != nullptr \? \(int64_t\) atoll\((?P=v)\) : \(int64_t\) (\d+)"), (None, 1, 0)),
    # mmq.cu 的 static lambda：value 為 nullptr（未設定）或字串 "0" 才關閉。
    (re.compile(r"!\(value && value\[0\] == '0' && value\[1\] == '\\0'\)"), (True, True, False)),
]


def _default(expr):
    return _states(expr)[0]


def _site_expr(root, name, rel, field):
    """從來源檔讀出某個開關的預設值表達式。"""
    path = root / rel
    text = path.read_text(encoding="utf-8")
    if f'getenv("{name}")' not in text:
        raise ValueError(f"{name}: getenv not found in {rel}")
    if field == "__return__":
        m = re.search(rf'getenv\("{name}"\)[\s\S]{{0,400}}?^\s*return\s+(.+?);', text, re.MULTILINE)
        if not m:
            raise ValueError(f"{name}: return expression not found in {rel}")
        return m.group(1).strip()
    line = _line(text, rf"\be\.{re.escape(field)}\s*=")
    if line is None:
        raise ValueError(f"{name}: assignment e.{field} not found in {rel}")
    return line.split("=", 1)[1].strip().rstrip(";")


def read_defaults(root=ROOT):
    out = {}
    for name, (rel, field) in SITES.items():
        expr = _site_expr(root, name, rel, field)
        out[name] = {
            "default": _default(expr),
            "field": field,
            "file": rel,
            "expr": " ".join(expr.split()),
        }
    # every runtime DENSEX_* getenv in engine/src, ggml, engine/common, tools must be registered;
    # tests/ are app/test-only and intentionally excluded.
    found = set()
    for dirname in SCAN_DIRS:
        base = root / dirname
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.suffix.lower() not in SCAN_SUFFIXES:
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in ("tests", "test", "build", ".git") for part in rel_parts):
                continue
            found |= set(re.findall(r'getenv\("(DENSEX_[A-Z0-9_]+)"\)', path.read_text(encoding="utf-8", errors="replace")))
    if found != set(SITES):
        raise ValueError(f"switch set changed: missing={sorted(set(SITES) - found)} new={sorted(found - set(SITES))}")
    return out


def read_default_states(root=ROOT):
    """每個開關在未設定／=1／=0 三種環境值下的結果（供測試核對開關語意）。"""
    out = {}
    for name, (rel, field) in SITES.items():
        unset, one, zero = _states(_site_expr(root, name, rel, field))
        out[name] = {"unset": unset, "1": one, "0": zero}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--snapshot", default="")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--check", action="store_true", help="check the snapshot (default)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    snap_path = Path(args.snapshot) if args.snapshot else root / "scripts/densex_env_defaults.json"
    try:
        got = read_defaults(root)
    except (ValueError, OSError) as exc:
        print(f"DENSEX_ENV_DEFAULTS_ERROR: {exc}", file=sys.stderr)
        return 2
    if args.update:
        snap_path.write_text(json.dumps({"version": 1, "switches": got}, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {snap_path}")
        return 0
    if not snap_path.is_file():
        print(f"DENSEX_ENV_DEFAULTS_MISSING: {snap_path}", file=sys.stderr)
        return 2
    want = json.loads(snap_path.read_text(encoding="utf-8"))
    want_sw = want.get("switches", want)
    bad = []
    for name in sorted(set(got) | set(want_sw)):
        if name not in got:
            bad.append(f"{name}: removed")
            continue
        if name not in want_sw:
            bad.append(f"{name}: new (default {got[name]['default']!r})")
            continue
        if got[name]["default"] != want_sw[name]["default"]:
            bad.append(f"{name}: {want_sw[name]['default']!r} -> {got[name]['default']!r}")
    if bad:
        print("DENSEX_ENV_DEFAULTS_CHANGED", file=sys.stderr)
        for b in bad:
            print("  " + b, file=sys.stderr)
        return 1
    print(f"DENSEX_ENV_DEFAULTS_OK {len(got)} switches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
