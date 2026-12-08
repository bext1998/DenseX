"""DenseX E1: full attention at ctx 131072 on 12 GB with spread FFN offload + host weight prefetch.

IQ3_XXS-mtp, q8_0 KV, full attention, MTP-m, DenseX fork, stream path (--load-mode none + GGML_OP_OFFLOAD_MIN_BATCH=1),
GGML_SCHED_PREFETCH=slots, FFN of N layers spread evenly kept in host memory. One fresh server per sample (measure.py).
  screen : find which N fits ctx 131072 (depth 1000, quick)          --depths 1000
  curve  : speed vs depth for a chosen N                              --depths 32000,64000,96000,120000
Summary: generation tok/s, prefill tok/s, client TTFT, tokens per forward, VRAM peak, server Shared peak (spill check).

usage: python e1_long.py --run-id e1a --n 36,40,44,48 --depths 1000 [--slots 4] [--m 3]
Writes DenseX/bench/results/<run-id>/summary.md; last line of progress.log is E1_FINISHED or E1_FAILED.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 2026-12-01 (move prep): same DENSEX_* overrides as bench/common.ps1; defaults keep the current behaviour.
ROOT = Path(os.environ['DENSEX_RESEARCH_ROOT']) if os.environ.get('DENSEX_RESEARCH_ROOT') else HERE.parents[1]
BENCH = ROOT / 'LlamaCppKVMem_Swift27B' / 'bench'
LOGS = ROOT / 'LlamaCppKVMem_Swift27B' / 'logs'
MODELS = Path(os.environ['DENSEX_MODELS_DIR']) if os.environ.get('DENSEX_MODELS_DIR') else ROOT / 'DenseX' / 'models'
RESULTS = Path(os.environ['DENSEX_RESULTS_DIR']) if os.environ.get('DENSEX_RESULTS_DIR') else HERE / 'results'
# #72: regress layer 5 calls this without --model, so the default has to be the model under test.
MODEL = MODELS / 'ISTA-Qwen3.8-27B-GSQ-RCO' / 'Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf'
DENSEX_EXE = HERE.parent / 'build' / 'sm86' / 'bin' / 'llama-server.exe'

ap = argparse.ArgumentParser()
ap.add_argument('--run-id', required=True)
ap.add_argument('--exe', default=None, help='DenseX llama-server.exe (default build/sm86)')
ap.add_argument('--model', default=None, help='GGUF (default the IQ3_XXS-mtp)')
ap.add_argument('--n', required=True)
ap.add_argument('--depths', required=True)
ap.add_argument('--slots', type=int, default=4)
ap.add_argument('--m', type=int, default=3)
ap.add_argument('--context', type=int, default=131072)
ap.add_argument('--kv', default='q8_0')
ap.add_argument('--kv-v', default=None, help='V cache type if different from --kv')
ap.add_argument('--draft-kv', default=None, help='MTP draft KV type (K and V)')
ap.add_argument('--extra', default=None, help='extra server flags, e.g. "-lv 4"')
ap.add_argument('--spec-type', default=None, choices=('draft-mtp', 'draft-dflash'), help='drafter (default draft-mtp)')
ap.add_argument('--draft-model', default=None, help='drafter GGUF for draft-dflash')
ap.add_argument('--cuda-path', default=None, help='CUDA runtime directory (default: measure.py setting)')
ap.add_argument('--native-kv', type=int, default=None, help='GGML_CUDA_FA_NATIVE_KV (1 = in-place quantized K/V in MMA FA; omitted = engine default)')
ap.add_argument('--prefill-watch', action='store_true', help='Log extended GPU state and dmon clocks/PCIe throughput')
args = ap.parse_args()
if args.exe:
    DENSEX_EXE = Path(args.exe)
if args.model:
    MODEL = Path(args.model)
Ns = [int(x) for x in args.n.split(',')]
Ds = [int(x) for x in args.depths.split(',')]
out = RESULTS / args.run_id
out.mkdir(parents=True, exist_ok=True)
progress = out / 'progress.log'


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    with progress.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def spread(n):
    # n layers spread evenly over 64 (one per 64/n block, the last layer of each block)
    layers = sorted({min(63, int((k + 1) * 64 / n) - 1) for k in range(n)})
    assert len(layers) == n, layers
    return 'blk\\.(' + '|'.join(map(str, layers)) + ')\\.ffn_(gate|up|down)\\.weight=CPU'


def label(n, d):
    kv = args.kv + (('-' + args.kv_v) if args.kv_v else '')
    spec = 'df' if args.spec_type == 'draft-dflash' else 'm'
    return f'densex-{args.run_id}-n{n}-p{args.slots}-{spec}{args.m}-{kv}-d{d}'


def load(n, d):
    lab = label(n, d)
    p = LOGS / (lab + '.jsonl')
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding='utf-8').splitlines()[-1])
    t = rec.get('timings') or {}
    rp = LOGS / (lab + '.resources.jsonl')
    res = [json.loads(l) for l in rp.read_text(encoding='utf-8-sig').splitlines() if l.strip()] if rp.exists() else []
    base_shared = res[0].get('server_shared_mib') if res else None
    pn, acc = t.get('predicted_n'), t.get('draft_n_accepted')
    console = LOGS / (lab + '.console.log')
    errs = [l.strip()[-140:] for l in console.read_text(encoding='utf-8', errors='replace').splitlines()
            if any(k in l for k in ('out of memory', 'failed to allocate', 'cudaMalloc', 'error'))] if console.exists() else []
    return {'status': rec.get('status'), 'error_type': rec.get('error_type'), 'tps': rec.get('server_native_tps'),
            'prefill_tps': t.get('prompt_per_second'), 'ttft_s': rec.get('client_ttft_s'),
            'tokens_per_forward': pn / (pn - acc) if pn and acc is not None and pn > acc else None,
            'vram_peak_mib': max((float(r['gpu_csv'].split(',')[0]) for r in res if r.get('gpu_csv')), default=None),
            'shared_first_mib': base_shared,
            'shared_peak_mib': max((r.get('server_shared_mib') or 0 for r in res), default=None),
            'errors': errs[:3]}


try:
    log(f'start run={args.run_id} N={Ns} depths={Ds} slots={args.slots} m={args.m} ctx={args.context}')
    for n in Ns:
        for d in Ds:
            lab = label(n, d)
            if (LOGS / (lab + '.jsonl')).exists():
                log(f'skip existing {lab}')
                continue
            cmd = [sys.executable, '-I', str(BENCH / 'measure.py'), '--arm', 'stock', '--model', str(MODEL), '--kv', args.kv,
                   '--depth', str(d), '--context', str(args.context), '--mtp', str(args.m), '--label', lab,
                   '--execute', '--resources-released', '--override-tensor', spread(n), '--load-mode', 'none',
                   '--op-offload-min-batch', '1', '--server-exe', str(DENSEX_EXE), '--prefetch', str(args.slots)]
            if args.kv_v:
                cmd += ['--kv-v', args.kv_v]
            if args.draft_kv:
                cmd += ['--draft-kv', args.draft_kv]
            if args.extra:
                cmd += ['--server-extra', args.extra]
            if args.native_kv is not None:
                cmd += ['--native-kv', str(args.native_kv)]
            if args.spec_type:
                cmd += ['--spec-type', args.spec_type]
            if args.draft_model:
                cmd += ['--draft-model', args.draft_model]
            if args.cuda_path:
                cmd += ['--cuda-path', args.cuda_path]
            if args.prefill_watch:
                cmd += ['--prefill-watch']
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            log(f'{lab} rc={r.returncode} {time.time() - t0:.0f}s {r.stdout.strip()[-160:]} {r.stderr.strip()[-200:]}')

    rows = {(n, d): load(n, d) for n in Ns for d in Ds}
    (out / 'rows.json').write_text(json.dumps({f'{n},{d}': v for (n, d), v in rows.items()}, ensure_ascii=False, indent=1), encoding='utf-8')
    L = [f'# E1：128K 完整注意力＋權重預取（{args.run_id}）', '',
         f'DenseX fork、`{MODEL.name}`、KV K={args.kv} V={args.kv_v or args.kv}、草稿 KV {args.draft_kv or "預設"}、ctx {args.context}、{"DFlash" if args.spec_type == "draft-dflash" else "MTP"}-{args.m}、`GGML_SCHED_PREFETCH={args.slots}`、原地讀量化 KV `GGML_CUDA_FA_NATIVE_KV={"未設（引擎預設）" if args.native_kv is None else args.native_kv}`、FFN 平均分散移出 N 層、生成 512、溫度 0、每組 1 次。', '',
         '| N | 深度 | 狀態 | 生成 tok/s | 讀入 tok/s | TTFT s | 每次前向 token | VRAM 峰值 MiB | Shared 起始→峰值 MiB | 錯誤訊息 |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for (n, d), v in rows.items():
        if not v:
            L.append(f'| {n} | {d} | 無紀錄 | | | | | | | |')
            continue
        f = lambda x, p=1: '—' if x is None else f'{x:.{p}f}'
        L.append(f"| {n} | {d} | {v['status']}{'（' + v['error_type'] + '）' if v['error_type'] else ''} | {f(v['tps'])} | {f(v['prefill_tps'], 0)} | "
                 f"{f(v['ttft_s'], 0)} | {f(v['tokens_per_forward'], 2)} | {f(v['vram_peak_mib'], 0)} | {v['shared_first_mib']}→{v['shared_peak_mib']} | "
                 f"{' ／ '.join(v['errors']) or ''} |")
    (out / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    log('E1_FINISHED')
except Exception as e:
    log(f'ERROR {type(e).__name__}: {e}')
    log('E1_FAILED')
    sys.exit(1)
