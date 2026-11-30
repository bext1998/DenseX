"""Report text similarity between two e1_long runs (report-only, issue #83 C2).

usage: text_similarity.py [--depth D] [--logs DIR] [--validate] <reference run-id> <candidate run-id>

Prints character counts, sha prefixes, difflib ratio and the first difference.
Exit codes:
  0  both answers valid (the texts may still differ; the caller only reports the number)
  1  candidate invalid (missing log, status not ok, malformed JSON, bad field type, or empty answer)
  3  reference invalid (same conditions); candidate validity is still printed
  (argparse usage errors remain exit 2)
"""

import argparse
import difflib
import hashlib
import json
import os
import sys
from pathlib import Path

# 2026-12-01 (move prep): DENSEX_RESEARCH_ROOT overrides the research-workspace root; default unchanged.
ROOT = Path(os.environ['DENSEX_RESEARCH_ROOT']) if os.environ.get('DENSEX_RESEARCH_ROOT') else Path(__file__).resolve().parents[2]
LOGS = ROOT / 'LlamaCppKVMem_Swift27B' / 'logs'

ap = argparse.ArgumentParser()
ap.add_argument('--depth', type=int, default=4000)
ap.add_argument('--logs', type=Path, default=LOGS, help='directory containing densex-*.jsonl (default: LlamaCppKVMem_Swift27B/logs)')
ap.add_argument('--validate', action='store_true', help='validate both runs and exit without printing a similarity ratio')
ap.add_argument('reference')
ap.add_argument('candidate')
args = ap.parse_args()


def load(run):
    matches = list(args.logs.glob(f'densex-{run}-n*-p4-*-d{args.depth}.jsonl'))
    if len(matches) != 1:
        return False, None, None, f'expected 1 log at depth {args.depth} under {args.logs}, found {len(matches)}'
    path = matches[0]
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
        if not lines:
            return False, None, path, 'log is empty'
        rec = json.loads(lines[-1])
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return False, None, path, f'could not read {path.name}: {exc}'
    if not isinstance(rec, dict):
        return False, None, path, f'last JSON value is {type(rec).__name__}, expected object'
    if rec.get('status') != 'ok':
        return False, None, path, f'status {rec.get("status")} (error_type {rec.get("error_type")})'
    for field in ('reasoning_content', 'content'):
        val = rec.get(field)
        if val is not None and not isinstance(val, str):
            return False, None, path, f'{field} has type {type(val).__name__}, expected string or null'
    # 先檢查原始的 reasoning + content，再插入分隔字串；否則 '\n<content>\n' 會讓空答案永遠不空。
    answer = (rec.get('reasoning_content') or '') + (rec.get('content') or '')
    if not answer.strip():
        return False, None, path, 'empty answer'
    body = (rec.get('reasoning_content') or '') + '\n<content>\n' + (rec.get('content') or '')
    return True, body, path, ''


ref_ok, ref, ref_path, ref_msg = load(args.reference)
cand_ok, cand, cand_path, cand_msg = load(args.candidate)
print(f"reference_valid={str(ref_ok).lower()}" + (f" ({ref_msg})" if ref_msg else ''))
print(f"candidate_valid={str(cand_ok).lower()}" + (f" ({cand_msg})" if cand_msg else ''))
if not ref_ok:
    print(f'ERROR: reference (golden) invalid: {ref_msg}')
    if not cand_ok:
        print(f'ERROR: candidate invalid: {cand_msg}')
    sys.exit(3)
if not cand_ok:
    print(f'ERROR: candidate invalid: {cand_msg}')
    sys.exit(1)
if args.validate:
    sys.exit(0)

ratio = difflib.SequenceMatcher(None, ref, cand).ratio()
first = next((i for i, (a, b) in enumerate(zip(ref, cand)) if a != b), min(len(ref), len(cand)))
print(
    f'similarity {args.reference} -> {args.candidate}: '
    f'{len(ref)} vs {len(cand)} chars, '
    f'sha {hashlib.sha256(ref.encode()).hexdigest()[:12]} vs {hashlib.sha256(cand.encode()).hexdigest()[:12]}, '
    f'ratio {ratio:.4f}, first_diff {first}'
)
print(f'  reference log: {ref_path.name}')
print(f'  candidate log: {cand_path.name}')
