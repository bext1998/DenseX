# Multi-token IQ3 FFN kernel benchmark

Standalone CPU experiment for [#97](https://github.com/bext1998/DenseX/issues/97).
No change to engine sources, dispatch, weight format, GPU placement or defaults.
No CUDA runtime is required. The CPU tests wrapper serializes builds using the repository lock.

## Reproduce on Windows

Use PowerShell 7, VS 2022 Build Tools (x64 C++), CMake, Ninja and Python 3.10+.
Run from the repository root on an AVX2/FMA/F16C CPU with six physical cores.
Keep the CPU idle otherwise. Use an unpublished run name for each execution.

```powershell
pwsh -NoProfile -File bench/run_cpu_tests.ps1 -Src $PWD -Name ffn97 -List tests/densex-ci-tests.txt
pwsh -NoProfile -File bench/ffn97/build.ps1
python -B bench/ffn97/test_report.py
python -B scripts/test_ffn_group_budget.py
pwsh -NoProfile -File bench/ffn97/run.ps1 -Model $model -Name smoke -Smoke
pwsh -NoProfile -File bench/ffn97/run.ps1 -Model $model -Name run1
python -B bench/ffn97/report.py bench/results/ffn97/run1
```

Set `$model` to the ISTA GSQ-RCO 27B IQ3_XXS MTP GGUF, SHA256
`63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262`.
The wrapper checks this digest. The binary checks dimensions, types and physical
byte counts. Smoke exercises a 13-token tail and deliberately cannot produce a full report.
Build artifacts, per-sample CSV, tensor inventory, summaries and dry plans stay in
`bench/results/ffn97/`. A failed or interrupted run is not a result.

## Frozen CPU protocol

- CPU Release static ggml, native CPU features, OpenMP. Harness flags
  `/std:c++17 /MD /EHsc /O2 /arch:AVX2 /openmp`. Six workers, dynamic teams off.
  Host allocation budget 2 GiB (weights limited to half, fixed scratch and reference
  arrays). No GPU allocations. Verify peak working set separately.
- Read all 192 trunk FFN descriptors. No layer has three IQ3_XXS tensors.
  Use zero-based layers 25, 38 and 50 with IQ3_XXS gate/up and IQ3_S down.
  Each slice pairs 256-channel output rows with the same down columns using
  the original 68-block down stride. No load-time expansion or repacking.
- MT19937 seed 97, input values from the low 16 bits mapped to [-2, 2).
  The measured unit is a partial FFN only, without normalization, residual add,
  scheduling other graph nodes, output merge or PCIe. Each arm quantizes the
  input to Q8_K once per token, runs both projections, computes SiLU(gate) × up,
  quantizes that result to Q8_K and runs down. All worker joins are timed.
- Arm 0 batches the existing ggml CPU trait vec_dot over tokens per row.
  Arm -1 repeats the same full FFN one token at a time. They share the same
  benchmark scheduler, not an end-to-end graph. Arms 8/4/2/1 decode each
  weight block once per token tile and use AVX2 integer dot products.
  A tail uses decreasing powers of two, e.g. 13 = 8 + 4 + 1.
- Untimed independent reference for every tested slice uses ggml dequantization,
  the same Q8_K activation quantizer and scalar double dot accumulation.
  Reject non-finite or zero-energy reference results and any final-output
  sum(error²)/sum(reference²) above 5e-4 (test_mul_mat in tests/test-backend-ops.cpp).
  Validate warmups and all timed outputs outside the timer.
- Sweep 1/2/4/8/16/24/68 groups and 8/13/1/128 tokens. Hot repeats layer 25
  offset zero (reuse, not a guarantee of LLC residence). Rotating cycles
  min(30, 3 × floor(68/groups)) disjoint slices, interleaving the three layers.
  Total weights touched per rotation exceed 32 MiB even for one group.
  Both modes use identical slices across arms at a given sample index.
- Three warmups per arm per round, then 30 timed calls. Run two rounds in
  opposite arm order. Report 60-sample median, nearest-rank p95, unscaled MAD,
  time per token, stage medians, paired gain and paired MAD, in microseconds.
  Stage medians need not sum to the median total. Pair by round and slice index.
  Speedup is the faster pooled CPU control median divided by the tested median.
- A repeatable win requires both the median latency difference and the median
  paired gain to exceed the larger of the control's within-round MAD and
  absolute between-round median drift, against **both** controls in **both**
  rounds. Only rotating width 8 at 2/4/8/16/24 groups qualifies a CPU candidate.
  Width 13 is reported separately. Do not advance to hybrid execution without
  measuring GPU resident/streamed slices, transfers and unhidden merge cost.

## P0-B preparation only

The report checks the 64 measured layer triples against the physical block
sizes in `scripts/ffn_group_budget.py` and conserves bytes across all 4,352 groups.
Non-FFN (3,508 MiB), draft (332.3 MiB), KV and scratch are **planning estimates**
from that simulator, not measured DFlash2 residency. Compare 12,287.5 and
11,775.5 MiB total, subtract 300 MiB safety, charge 256-byte alignment, two
staging slots when offloading, main and draft KV and scratch separately.
The dry solver compares spread layers, ordered tensors and paired groups.
Manual N=22 is a separate control. Do not infer actual H2D timing from bytes.

For a future GPU comparison freeze the exact model/draft hashes, allocator budget,
build, prompt hashes and tokenizer lengths before any run. Use DFlash2-7,
main K4V4, draft Q8_0/Q8_0, context 131072, temperature zero, fixed prompts at
4096/32768/122880 tokens, 512 generated tokens. At each depth and budget run
three interleaved cold-start rounds ABC/BCA/CAB (A manual N=22, B current auto,
C grouped). Check 0/1/67/68 host groups, uneven splits, exact fit and one byte
short, byte-exact reconstruction and exactly-once channel coverage before timing.
Reject spill, silent fallback, token divergence or quality regression.
Report paired medians, dispersion, TTFT, generation time, VRAM peak, H2D bytes,
exposed wait, tokens per forward, accepted length and graph rebuilds. Require a
constrained budget with fewer streamed bytes than the best feasible coarse plan,
and at most 3% median generation slowdown vs A at every standard depth.
Control for accepted length and repeat noisy comparisons or mark inconclusive.
No placement implementation, model-quality claim or GPU timing is included here.

## Ryzen 5 3600X results

Windows x64, Ryzen 5 3600X (6 cores, 32 MiB aggregate L3), 32 GiB RAM,
MSVC toolset 14.44.35207, CPU libraries from `4593475fe9928d8c092d1de69302ab571ddc686b`.
Six threads, 336 cases × 60 timed calls = 20,160 samples. Maximum output NMSE
was 1.28417e-7. Raw CSV SHA256
`52a894ed502dc1b2520033e97a4e78f388b8fac2bf2551a2ea8392359ecda890`.
The CSV report provides all arms, both controls and per-stage costs.

Tile 8 speedup over the faster control, including tails. An asterisk marks
a positive pooled gain that failed the two-round variability test.

| Tokens | Access | 1 group | 2 | 4 | 8 | 16 | 24 | 68 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | rotating | 0.797 | 0.730 | 0.790 | 0.763 | 0.776 | 0.767 | 0.748 |
| 1 | hot | 0.793 | 0.777 | 0.776 | 0.738 | 0.773 | 0.768 | 0.743 |
| 8 | rotating | 2.882 | 3.078 | 2.980 | 3.099 | 2.788 | 2.988 | 2.635 |
| 8 | hot | 2.955 | 3.057 | 3.397 | 3.106 | 2.979 | 2.955 | 2.702 |
| 13 | rotating | 2.301 | 2.278 | 2.239* | 2.161 | 2.106 | 2.192 | 2.105 |
| 13 | hot | 2.345 | 2.354* | 2.322 | 2.214 | 2.141 | 1.940 | 2.035 |
| 128 | rotating | 2.859 | 2.813 | 2.880 | 2.638 | 2.571 | 2.630 | 2.538 |
| 128 | hot | 2.898 | 3.024 | 2.773 | 2.614 | 2.549 | 2.521 | 2.531 |

Width 8, rotating, tile 8. All times in microseconds. Gain and MAD refer
to paired latency savings vs the faster pooled control.

| Groups | Median | p95 | Per token | Gain | MAD | Input Q | Gate + up | SwiGLU | Hidden Q | Down |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 474.80 | 619.4 | 59.35 | 893.65 | 60.80 | 33.75 | 258.20 | 3.50 | 3.00 | 176.60 |
| 2 | 885.50 | 951.0 | 110.69 | 1819.70 | 47.55 | 32.80 | 507.45 | 5.15 | 4.10 | 341.05 |
| 4 | 1741.25 | 1864.6 | 217.66 | 3446.10 | 52.75 | 33.50 | 1015.15 | 9.05 | 8.05 | 666.35 |
| 8 | 3273.15 | 3499.7 | 409.14 | 6883.35 | 252.45 | 32.35 | 2027.15 | 16.40 | 14.05 | 1187.95 |
| 16 | 6386.50 | 6487.0 | 798.31 | 11903.90 | 2047.60 | 26.70 | 4035.75 | 31.95 | 22.45 | 2284.85 |
| 24 | 9578.65 | 10267.9 | 1197.33 | 18883.30 | 2023.80 | 32.85 | 6097.00 | 48.00 | 34.75 | 3357.65 |
| 68 | 25233.75 | 26859.8 | 3154.22 | 41775.90 | 4908.25 | 27.40 | 16254.10 | 129.50 | 86.60 | 9095.35 |

**CPU kernel decision:** retain tiles 2/4/8 for 2, 4, 8, 16 and 24 groups as
width-8 timing candidates. Stop the single-token path. Hybrid integration
is **inconclusive** until the measured streaming baseline exceeds
max(GPU slice, D2H + CPU slice + H2D) plus unhidden sync and merge.
The three matching layers do not represent every quantization mix in the model.

**Capacity planning only:** measured FFN tensors total 6,193,070,080 bytes.
Estimated streamed bytes below use the simulator's fixed strategy order and
first feasible unit count. They do not establish a GPU performance win.

| VRAM MiB before safety | Manual 22 | Spread layers | Whole tensors | Groups |
|---:|---:|---:|---:|---:|
| 12287.5 | 2135613440 | 14 / 1404477440 | 43 / 1373839360 | 1055 / 1242767360 |
| 11775.5 | 2135613440 | 20 / 2024202240 | 57 / 1918361600 | 1504 / 1779425280 |

## Rechecking the CPU decision

The standalone build depends on the exact ggml revision above. In addition to
the CPU traits and static libraries it includes the internal
`ggml/src/ggml-common.h` via `/Iggml/src`. Revalidate the layouts of
`block_iq3_xxs`, `block_iq3_s`, `block_q8_K`, 256-value boundaries, FP16 scale
encoding, packed signs, `ksigns_iq2xs`, `iq3xxs_grid` and `iq3s_grid` when
updating ggml. The independent scalar path and GGUF checks must still pass.

All winning tiles are eligible. The following are **all 15** width-8 rotating
candidates. Margin (µs) is the minimum excess gain over control variability
across both rounds and both controls. Run
`python -B bench/ffn97/report.py bench/results/ffn97/run1 --check-published`
to verify this specific candidate set. This check is opt-in so future machines
can report different or negative results.

| Groups | Tile | Median µs | p95 µs | Speedup | Margin µs |
|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1876.450 | 1993.300 | 1.452 | 801.500 |
| 2 | 4 | 1153.800 | 1198.800 | 2.362 | 1525.150 |
| 2 | 8 | 885.500 | 951.000 | 3.078 | 1776.800 |
| 4 | 2 | 3656.050 | 3850.800 | 1.419 | 1459.000 |
| 4 | 4 | 2242.600 | 2318.600 | 2.313 | 2901.900 |
| 4 | 8 | 1741.250 | 1864.600 | 2.980 | 3391.050 |
| 8 | 2 | 7110.650 | 7521.200 | 1.427 | 2396.950 |
| 8 | 4 | 4311.550 | 4436.200 | 2.353 | 5230.000 |
| 8 | 8 | 3273.150 | 3499.700 | 3.099 | 6119.350 |
| 16 | 2 | 14167.050 | 15153.500 | 1.257 | 894.300 |
| 16 | 4 | 8514.200 | 8755.300 | 2.091 | 6719.950 |
| 16 | 8 | 6386.500 | 6487.000 | 2.788 | 8839.250 |
| 24 | 2 | 21134.650 | 22504.700 | 1.354 | 1787.400 |
| 24 | 4 | 12798.650 | 13809.700 | 2.236 | 9626.250 |
| 24 | 8 | 9578.650 | 10267.900 | 2.988 | 12870.250 |

Width 13 is not a candidate gate. Tile 8 at four rotating groups was
inconclusive (−1428.35 µs margin), as was the two-group hot case (−459.40 µs).
No tile won at width 1. A concurrent model hash read overlapped early width-128
sampling. All 28 tile-4 and tile-8 width-128 cases passed the variability gate.
Tile 1 lost throughout. Repeat the three positive but inconclusive tile-2 cases
and both controls in isolation, retaining the original run separately:

```powershell
pwsh -NoProfile -File bench/ffn97/run.ps1 -Model $model -Name recheck -Recheck128
python -B bench/ffn97/report.py bench/results/ffn97/recheck --recheck128
```

The separate recheck collected 540 timed calls. All three passed in the
recheck alone. This cannot identify the cause of the original variation.
Neither run changes the width-8 candidate set. Recheck CSV SHA256
`9269f55fa55d8c58b21a6b559e607af046ae3293852be7d912c43dc54fe3b919`.

| Width 128, tile 2 | Original speedup | Original margin µs | Recheck speedup | Recheck margin µs |
|---|---:|---:|---:|---:|
| 2 rotating | 1.329 | −2493.85 | 1.355 | 4328.85 |
| 4 rotating | 1.312 | −4075.70 | 1.188 | 5846.10 |
| 68 hot | 1.046 | −10925.50 | 1.052 | 9635.50 |
