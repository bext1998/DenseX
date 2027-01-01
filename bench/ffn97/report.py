"""DenseX FFN CPU sampling controls and P0-B planning inputs."""
import argparse
import csv
import json
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import ffn_group_budget as budget

MODEL = "63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262"
GROUPS = (1, 2, 4, 8, 16, 24, 68)
WIDTHS = (1, 8, 13, 128)
ARMS = (0, -1, 8, 4, 2, 1)
STAGES = ("qin", "gate_up", "swiglu", "qhidden", "down", "total")
NMSE = 5e-4
PROTOCOL = dict(
    threads=6, warmup=3, rounds=2, samples=30, ram_mib=2048, llc_mib=32,
    cpu_gate="rotating width 8, 2..24 groups, same tile wins both rounds against both controls by more than control MAD and median drift",
    vram_mib=[12287.5, 11775.5], safe_mib=300, align_bytes=256, staging_slots=2,
    arms=["manual N=22", "auto", "grouped"], context=131072,
    draft="DFlash2-7", main_kv="Q4_0/Q4_0", draft_kv="Q8_0/Q8_0",
    temperature=0, depths=[4096, 32768, 122880], tokens=512, cold_rounds=3,
    arm_order=["ABC", "BCA", "CAB"], max_median_slowdown=0.03,
    metrics=["TTFT", "generation_ms", "peak_VRAM", "H2D_bytes", "exposed_wait",
             "tokens_per_forward", "graph_rebuilds", "accepted_length"],
)

def require(condition, error):
    if not condition:
        raise ValueError(error)


def placement(rows):
    from dataclasses import asdict, replace

    parts = {}
    for r in rows:
        key = int(r["layer"]), r["name"]
        require(key not in parts, "duplicate tensor")
        parts[key] = r
    require(len(parts) == 192, "expected three tensors for each trunk layer")
    layers = []
    for i in range(64):
        names = ("gate", "up", "down")
        tensors = [parts[i, name] for name in names]
        layer = budget.LayerFFNSpec(i, 5120, 17408, *(r["type"].upper() for r in tensors))
        for name, r in zip(names, tensors):
            quant = budget.QUANT_TYPES[r["type"].upper()]
            shape = (17408, 5120) if name == "down" else (5120, 17408)
            require((int(r["columns"]), int(r["rows"])) == shape, "bad dimensions")
            require((int(r["block"]), int(r["block_bytes"])) ==
                    (quant.blck_size, quant.type_size), "bad block")
            require(int(r["bytes"]) == layer.tensor_bytes()[name], "byte mismatch")
        splits = budget.slice_layer_channel_groups(layer)
        require(len(splits) == 68 and sum(g.physical_bytes for g in splits) == layer.total_bytes(),
                "group byte mismatch")
        if i in (25, 38, 50):
            require((layer.gate_type, layer.up_type, layer.down_type) ==
                    ("IQ3_XXS", "IQ3_XXS", "IQ3_S"), "wrong comparison layer")
        layers.append(layer)
    model = replace(budget.make_qwen38_27b_synthetic(), ffn_layers=tuple(layers))
    plans = {}
    for mib in PROTOCOL["vram_mib"]:
        env = budget.BudgetEnv(vram_total_mib=mib, m_safe_mib=PROTOCOL["safe_mib"],
                               n_ctx=PROTOCOL["context"], prefetch_slots=PROTOCOL["staging_slots"],
                               buffer_align_bytes=PROTOCOL["align_bytes"])
        plans[mib] = {s: asdict(budget.find_min_offload(model, env, s))
                      for s in ("whole_layer", "whole_tensor", "channel_group")}
        plans[mib]["manual22"] = asdict(budget.evaluate_whole_layer(model, env, 22))
    return dict(measured_ffn_bytes=model.w_trunk_ffn_bytes, estimated_plans=plans,
                assumptions="Non-FFN, draft, KV and scratch use #109 planning values, not GPU measurements.")


RECHECK = {(2, 128, 1), (4, 128, 1), (68, 128, 0)}


def read_runs(rows, recheck=False):
    runs = defaultdict(dict)
    for r in rows:
        g, n, rotate, arm, rep, sample = (int(r[k]) for k in
                                          ("groups", "tokens", "rotating", "arm", "pass", "sample"))
        require(g in GROUPS and n in WIDTHS and rotate in (0, 1) and arm in ARMS
                and rep in (0, 1) and 0 <= sample < 30, "out of grid")
        if recheck:
            require((g, n, rotate) in RECHECK and arm in (0, -1, 2), "outside recheck")
        count = min(30, 3*(68//g))
        index = sample % count if rotate else 0
        require(int(r["layer"]) == (25, 38, 50)[index % 3] and int(r["first"]) == index//3*g,
                "unpaired weight slice")
        require(int(r["bytes"]) == g*1566720 and int(r["set_bytes"]) == count*g*1566720
                and int(r["set_bytes"]) > 32*2**20, "working set mismatch")
        series = runs[g, n, rotate, arm]
        require((rep, sample) not in series, "duplicate sample")
        row = {k: float(r[k]) for k in (*STAGES, "nmse")}
        require(all(math.isfinite(v) and v >= 0 for v in row.values())
                and row["total"] > 0 and row["nmse"] <= NMSE, "invalid measurement")
        series[rep, sample] = row
    expected = len(RECHECK)*3 if recheck else len(GROUPS)*len(WIDTHS)*2*len(ARMS)
    require(len(runs) == expected
            and all(len(s) == 60 for s in runs.values()), "incomplete benchmark")
    return runs


def mad(values):
    m = stats.median(values)
    return stats.median(abs(v-m) for v in values)


def compare(run, controls):
    def values(series, rep):
        return [series[rep, i]["total"] for i in range(30)]

    wins = True
    margin = math.inf
    for control in controls:
        base = [values(control, rep) for rep in range(2)]
        drift = abs(stats.median(base[0])-stats.median(base[1]))
        for rep in range(2):
            candidate = values(run, rep)
            gain = stats.median(base[rep])-stats.median(candidate)
            paired = stats.median(a-b for a, b in zip(base[rep], candidate))
            margin = min(margin, min(gain, paired)-max(mad(base[rep]), drift))
            wins &= margin > 0
    return wins, margin


def summarize(runs):
    for (g, n, rotate, arm), run in sorted(runs.items()):
        controls = [runs[g, n, rotate, a] for a in (0, -1)]
        ref = min(controls, key=lambda c: stats.median(v["total"] for v in c.values()))
        paired = [ref[k]["total"]-v["total"] for k, v in run.items()]
        total = sorted(v["total"] for v in run.values())
        m = stats.median(total)
        win, margin = compare(run, controls)
        yield dict(groups=g, tokens=n, cache="rotating" if rotate else "hot", arm=arm,
                   threads=6, samples=len(run), median_us=m, p95_us=total[56],
                   mad_us=mad(total), us_per_token=m/n,
                   control=0 if ref is controls[0] else -1,
                   speedup=stats.median(v["total"] for v in ref.values())/m,
                   paired_gain_us=stats.median(paired), paired_mad_us=mad(paired),
                   min_margin_us=margin, repeatable=win,
                   cpu_candidate=bool(win and rotate and n == 8 and 2 <= g <= 24),
                   worst_nmse=max(v["nmse"] for v in run.values()),
                   **{k+"_us": stats.median(v[k] for v in run.values()) for k in STAGES[:-1]})


def check_published(rows):
    # DenseX: regression check for the recorded run only, never a future performance gate.
    expected = {(g, tile) for g in (2, 4, 8, 16, 24) for tile in (2, 4, 8)}
    observed = [(r["groups"], r["arm"]) for r in rows if r["cpu_candidate"]]
    require(len(observed) == 15 and set(observed) == expected, "published candidate mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check-published", action="store_true")
    mode.add_argument("--recheck128", action="store_true")
    args = ap.parse_args()
    with open(args.prefix+"-layout.csv", newline="") as f:
        plan = placement(csv.DictReader(f))
    with open(args.prefix+"-raw.csv", newline="") as f:
        rows = list(summarize(read_runs(csv.DictReader(f), args.recheck128)))
    if args.check_published:
        check_published(rows)
    with open(args.prefix+"-summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with open(args.prefix+"-plan.json", "w") as f:
        json.dump(dict(required_model_sha256=MODEL, protocol=PROTOCOL, **plan), f, indent=2)
    print("CPU candidates (groups, tile):",
          [(r["groups"], r["arm"]) for r in rows if r["cpu_candidate"]])


if __name__ == "__main__":
    main()
