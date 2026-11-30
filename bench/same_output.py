"""Check that e1_long runs produced the same text. usage: same_output.py [--depth D] <run-id> <run-id> ...
Compares content + reasoning_content of the K4V4 sample at depth D (default 120000, any N) of each run against the
first; exit 1 if any differ. The drafter segment of the log label (m12, df7, ...) matches a wildcard because #73 made
DFlash2 (label df7) the formal config - a literal m12 matched nothing and crashed the regress comparison."""
import hashlib
import json
import os
import sys
from pathlib import Path

# 2026-12-01 (move prep): DENSEX_RESEARCH_ROOT overrides the research-workspace root; default unchanged.
_RESEARCH = Path(os.environ['DENSEX_RESEARCH_ROOT']) if os.environ.get('DENSEX_RESEARCH_ROOT') else Path(__file__).resolve().parents[2]
LOGS = _RESEARCH / 'LlamaCppKVMem_Swift27B' / 'logs'


args = sys.argv[1:]
depth = 120000
if args[0] == '--depth':
    depth, args = int(args[1]), args[2:]


def text(run):
    p, = LOGS.glob(f'densex-{run}-n*-p4-*-d{depth}.jsonl')
    r = json.loads(p.read_text(encoding='utf-8').splitlines()[-1])
    return (r.get('reasoning_content') or '') + '\n<content>\n' + (r.get('content') or '')


ref = text(args[0])
bad = 0
for run in args:
    t = text(run)
    same = t == ref
    bad += not same
    first = next((i for i, (a, b) in enumerate(zip(t, ref)) if a != b), min(len(t), len(ref)))
    print(f'{run}: {len(t)} chars sha {hashlib.sha256(t.encode()).hexdigest()[:12]} '
          f'{"same" if same else f"DIFFERS from {args[0]} at char {first}"}')
sys.exit(1 if bad else 0)
