# Expert-master preparation benchmark

This directory owns every benchmark implementation for Dion's fused
expert-master preparation boundary. Production code is imported as a provider;
historical implementations are frozen only under `providers/retired` and are
never imported by Dion.

Run from the Dion repository root with TorchTitan's environment:

```bash
PYTHONPATH=. /workspace/torchtitan-neo/.venv/bin/python \
  -m benchmark.expert_master_prepare.run --suite full \
  --json benchmark/expert_master_prepare/results/full_YYYYMMDD.json \
  --markdown benchmark/expert_master_prepare/results/full_YYYYMMDD.md

PYTHONPATH=. /workspace/torchtitan-neo/.venv/bin/python \
  -m benchmark.expert_master_prepare.run --suite full --layers 12 \
  --case 'd4096' --inner-repeats 5 \
  --json benchmark/expert_master_prepare/results/full_l12_YYYYMMDD.json \
  --markdown benchmark/expert_master_prepare/results/full_l12_YYYYMMDD.md

PYTHONPATH=. /workspace/torchtitan-neo/.venv/bin/python \
  -m benchmark.expert_master_prepare.sweep --devices 0,1,2,3 \
  --layers 12 --timeout 15 --finalists 8 \
  --json benchmark/expert_master_prepare/results/sweep_YYYYMMDD.json
```

The benchmark prewarms all providers, checks their one-step BF16 result against
production EMP2, restores state outside timed intervals, and rotates provider
order between CUDA-event samples. Compilation is excluded. Effective bandwidth
uses the irreducible traffic: read gradient and old momentum, then write new
momentum and prepared update, or eight bytes per physical BF16 element.

The rank-local EP/FSDP cases do not create a process group or time collectives.
`retired_tt_mup1` is intentionally restricted to the exact unsharded W13
contract it historically supported. `bf16_stream_ceiling` performs the same two
reads and two writes contiguously but does not implement routing or arithmetic.

Benchmark runs append datetime-stamped tables below. Raw samples are stored in
the adjacent generated `results` directory and should not be staged by default.

## 2026-08-13 12:54:18 UTC — full single-GPU benchmark

GPU: `NVIDIA B200`; PyTorch: `2.13.0+cu130`; CUDA: `13.0`.

Settings: `L=1, warmup=5, samples=15, inner repeats=10`.

Times are median device latency in microseconds. Providers were prewarmed and
measured in rotating order. `TT MUP1` is applicable only to an unsharded,
one-layer W13 bucket. The stream result is a traffic ceiling, not a semantic
implementation.

### Nesterov off

| Case | Route | L | Elements | EMP1 (µs) | Dion v4 (µs) | TT MUP1 (µs) | Torch (µs) | Stream (µs) | EMP1 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| diag_identity_128 | identity | 1 | 32,768 | 41.24 | 65.48 | — | 56.94 | 16.97 | 6.4 | 41.15 |
| diag_tail_c17 | identity-tail | 1 | 4,352 | 41.71 | 67.00 | — | 56.71 | 17.09 | 0.8 | 40.98 |
| diag_w13_128 | w13-local | 1 | 32,768 | 40.44 | 64.56 | 17.56 | 54.84 | 15.17 | 6.5 | 37.51 |
| w13_local_d4096 | w13-local | 1 | 33,554,432 | 132.00 | 120.32 | 62.67 | 448.20 | 62.67 | 2033.7 | 47.48 |
| w2_local_d4096 | w2-row-major | 1 | 16,777,216 | 77.72 | 66.55 | — | 216.88 | 38.09 | 1727.0 | 49.01 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 1 | 16,777,216 | 77.84 | 78.75 | — | 228.52 | 38.70 | 1724.3 | 49.72 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 1 | 8,388,608 | 44.21 | 76.05 | — | 121.15 | 24.03 | 1518.0 | 54.36 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 1 | 8,388,608 | 44.51 | 73.86 | — | 120.91 | 24.27 | 1507.8 | 54.53 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 1 | 262,144 | 40.70 | 75.54 | — | 71.28 | 17.33 | 51.5 | 42.57 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 1 | 65,536 | 40.67 | 76.58 | — | 71.04 | 17.47 | 12.9 | 42.94 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 1 | 25,165,824 | 113.25 | 88.99 | — | 349.69 | 51.60 | 1777.7 | 45.57 |
| w13_local_d4352 | w13-local | 1 | 37,879,808 | 144.28 | 108.84 | 68.84 | 502.89 | 69.42 | 2100.3 | 48.12 |
| w2_local_d4352 | w2-row-major | 1 | 18,939,904 | 75.59 | 67.22 | — | 248.42 | 42.37 | 2004.5 | 56.05 |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 1 | 18,939,904 | 77.62 | 78.13 | — | 262.66 | 42.50 | 1952.2 | 54.75 |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 1 | 9,469,952 | 44.63 | 76.59 | — | 133.58 | 26.76 | 1697.4 | 59.94 |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 1 | 9,469,952 | 45.30 | 75.47 | — | 133.06 | 26.39 | 1672.3 | 58.25 |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 1 | 295,936 | 41.21 | 76.01 | — | 69.81 | 17.59 | 57.5 | 42.69 |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 1 | 73,984 | 43.74 | 78.27 | — | 69.21 | 17.49 | 13.5 | 39.99 |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 1 | 28,409,856 | 114.59 | 120.94 | — | 399.16 | 54.17 | 1983.5 | 47.28 |
| w13_local_d4608 | w13-local | 1 | 42,467,328 | 163.22 | 150.32 | 75.98 | 560.72 | 76.60 | 2081.5 | 46.93 |
| w2_local_d4608 | w2-row-major | 1 | 21,233,664 | 93.80 | 65.75 | — | 281.70 | 45.24 | 1811.0 | 48.23 |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 1 | 21,233,664 | 95.54 | 78.64 | — | 297.68 | 45.48 | 1778.0 | 47.60 |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 1 | 10,616,832 | 60.04 | 75.94 | — | 147.72 | 27.71 | 1414.5 | 46.15 |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 1 | 10,616,832 | 58.65 | 75.53 | — | 147.32 | 27.64 | 1448.1 | 47.13 |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 1 | 331,776 | 39.33 | 75.62 | — | 66.15 | 16.81 | 67.5 | 42.74 |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 1 | 82,944 | 40.03 | 74.74 | — | 65.69 | 16.66 | 16.6 | 41.62 |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 1 | 31,850,496 | 130.16 | 107.96 | — | 448.81 | 60.01 | 1957.7 | 46.11 |

### Nesterov on

| Case | Route | L | Elements | EMP1 (µs) | Dion v4 (µs) | TT MUP1 (µs) | Torch (µs) | Stream (µs) | EMP1 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| diag_identity_128 | identity | 1 | 32,768 | 41.22 | 65.77 | — | 64.92 | 16.18 | 6.4 | 39.26 |
| diag_tail_c17 | identity-tail | 1 | 4,352 | 40.71 | 64.87 | — | 65.01 | 15.90 | 0.9 | 39.05 |
| diag_w13_128 | w13-local | 1 | 32,768 | 38.99 | 64.92 | 16.93 | 65.65 | 14.81 | 6.7 | 37.98 |
| w13_local_d4096 | w13-local | 1 | 33,554,432 | 132.93 | 118.99 | 63.28 | 550.50 | 62.26 | 2019.3 | 46.83 |
| w2_local_d4096 | w2-row-major | 1 | 16,777,216 | 78.12 | 65.36 | — | 262.76 | 38.29 | 1718.1 | 49.02 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 1 | 16,777,216 | 78.13 | 77.57 | — | 275.07 | 38.38 | 1717.8 | 49.13 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 1 | 8,388,608 | 44.01 | 74.68 | — | 143.16 | 23.80 | 1524.9 | 54.08 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 1 | 8,388,608 | 43.54 | 73.48 | — | 143.18 | 23.58 | 1541.5 | 54.16 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 1 | 262,144 | 39.81 | 75.18 | — | 77.83 | 16.41 | 52.7 | 41.22 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 1 | 65,536 | 41.12 | 73.48 | — | 76.38 | 16.62 | 12.8 | 40.42 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 1 | 25,165,824 | 113.68 | 86.83 | — | 428.76 | 50.89 | 1771.0 | 44.77 |
| w13_local_d4352 | w13-local | 1 | 37,879,808 | 144.79 | 106.91 | 69.96 | 618.72 | 69.83 | 2092.9 | 48.23 |
| w2_local_d4352 | w2-row-major | 1 | 18,939,904 | 76.30 | 65.77 | — | 304.66 | 41.78 | 1985.8 | 54.76 |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 1 | 18,939,904 | 76.80 | 78.00 | — | 318.25 | 42.00 | 1972.8 | 54.69 |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 1 | 9,469,952 | 45.43 | 75.62 | — | 159.57 | 26.02 | 1667.5 | 57.26 |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 1 | 9,469,952 | 46.22 | 75.95 | — | 159.77 | 25.89 | 1639.2 | 56.01 |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 1 | 295,936 | 41.85 | 77.27 | — | 78.55 | 16.66 | 56.6 | 39.82 |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 1 | 73,984 | 41.08 | 76.57 | — | 78.05 | 16.67 | 14.4 | 40.58 |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 1 | 28,409,856 | 114.98 | 119.91 | — | 488.76 | 54.17 | 1976.6 | 47.11 |
| w13_local_d4608 | w13-local | 1 | 42,467,328 | 164.56 | 151.66 | 77.42 | 689.66 | 76.70 | 2064.6 | 46.61 |
| w2_local_d4608 | w2-row-major | 1 | 21,233,664 | 95.54 | 68.20 | — | 349.18 | 45.46 | 1778.0 | 47.59 |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 1 | 21,233,664 | 97.18 | 79.97 | — | 364.04 | 46.16 | 1748.0 | 47.50 |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 1 | 10,616,832 | 60.04 | 76.82 | — | 178.43 | 27.87 | 1414.6 | 46.42 |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 1 | 10,616,832 | 59.73 | 77.09 | — | 178.43 | 27.86 | 1421.9 | 46.64 |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 1 | 331,776 | 40.88 | 76.90 | — | 79.27 | 16.97 | 64.9 | 41.50 |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 1 | 82,944 | 40.41 | 79.65 | — | 78.78 | 16.78 | 16.4 | 41.53 |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 1 | 31,850,496 | 132.10 | 109.15 | — | 547.43 | 60.62 | 1928.9 | 45.89 |

### Correctness and temporary-allocation summary

| Provider | Cases | Exact | Close-only | Failed | Max abs | Max temporary MiB |
|---|---:|---:|---:|---:|---:|---:|
| current_emp1 | 54 | 54 | 0 | 0 | 0 | 0.00 |
| retired_dion_v4 | 54 | 54 | 0 | 0 | 0 | 0.00 |
| retired_tt_mup1 | 8 | 8 | 0 | 0 | 0 | 0.00 |
| torch_unfused | 54 | 2 | 52 | 0 | 0.000488281 | 648.00 |

The current kernel wins 35 of 54 one-layer comparisons against Dion v4.
Across the exact historical W13 subset, TT MUP1 takes 43.4–48.3% of EMP1's
latency and is effectively at the measured stream ceiling for the 4K shapes.
EMP1 reaches 37.5–59.9% of the stream ceiling over this matrix.

## 2026-08-13 12:55:42 UTC — focused 12-layer prepare phase

GPU: `NVIDIA B200`; PyTorch: `2.13.0+cu130`; CUDA: `13.0`.

Settings: `L=12, warmup=5, samples=15, inner repeats=5`.

### Nesterov off

| Case | Route | L | Elements | EMP1 (µs) | Dion v4 (µs) | Torch (µs) | EMP1 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 12 | 402,653,184 | 1522.64 | 1217.11 | 5383.40 | 2115.5 |
| w2_local_d4096 | w2-row-major | 12 | 201,326,592 | 858.89 | 640.20 | 2582.40 | 1875.2 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 12 | 201,326,592 | 862.41 | 675.44 | 2734.92 | 1867.6 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 12 | 100,663,296 | 435.19 | 394.84 | 1470.87 | 1850.5 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 12 | 100,663,296 | 431.51 | 394.44 | 1470.99 | 1866.3 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 12 | 3,145,728 | 294.62 | 205.06 | 702.08 | 85.4 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 12 | 786,432 | 301.55 | 204.39 | 711.81 | 20.9 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 12 | 301,989,888 | 1305.29 | 980.95 | 4205.18 | 1850.9 |

### Nesterov on

| Case | Route | L | Elements | EMP1 (µs) | Dion v4 (µs) | Torch (µs) | EMP1 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 12 | 402,653,184 | 1543.37 | 1226.32 | 6612.57 | 2087.1 |
| w2_local_d4096 | w2-row-major | 12 | 201,326,592 | 866.71 | 635.53 | 3146.78 | 1858.3 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 12 | 201,326,592 | 871.01 | 676.03 | 3298.31 | 1849.1 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 12 | 100,663,296 | 435.18 | 396.90 | 1742.65 | 1850.5 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 12 | 100,663,296 | 433.16 | 395.67 | 1742.06 | 1859.1 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 12 | 3,145,728 | 302.49 | 201.13 | 845.63 | 83.2 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 12 | 786,432 | 296.55 | 203.49 | 855.98 | 21.2 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 12 | 301,989,888 | 1322.40 | 982.63 | 5147.29 | 1826.9 |

### Correctness and temporary-allocation summary

| Provider | Cases | Exact | Close-only | Failed | Max abs | Max temporary MiB |
|---|---:|---:|---:|---:|---:|---:|
| current_emp1 | 16 | 16 | 0 | 0 | 0 | 0.00 |
| retired_dion_v4 | 16 | 16 | 0 | 0 | 0 | 768.00 |
| torch_unfused | 16 | 0 | 16 | 0 | 0.000488281 | 576.00 |

Dion v4 wins all 16 focused 12-layer comparisons, taking 66.5–91.4% of
EMP1's latency. Its advantage comes with as much as 768 MiB of temporary
allocator pressure, while EMP1 remains allocation-free.

## 2026-08-13 14:10:24 UTC — EMP2 finite production sweep

EMP2 flattens all layer work into one `[T,7]` queue and launches one persistent
grid for the full optimizer megabatch. Each record identifies its layer and its
source/destination atom range. A persistent `[L,2]` device table supplies the
current gradient and momentum addresses; the table is restaged only when those
addresses change. The arithmetic, route order, BF16 rounding, and allocation-
free output contract are unchanged from EMP1.

The finite search used all four B200s. Every anchor candidate measured the
mixed W13/W2 `D=4096`, `L=12` route with Nesterov off and on. The eight lowest
absolute-time candidates then measured `D={4096,4352,4608}` in both modes.
Each configuration/shape ran in an isolated subprocess with its own 15-second
timeout and had to be bit-exact to the default EMP2 oracle before timing.

### Sweepable parameters

| Field | Finite values | Selected | Meaning |
|---|---|---|---|
| `vectors_per_work_tile` | 512, 1024, 2048, 4096 | 1024 | 128-bit BF16 packets assigned to one warp work record |
| `packets_per_thread` | 1, 2, 4, 8 | 1 | independent packets issued by a lane per loop body |
| `threads_per_cta` | 128, 256, 512 | 128 | CTA size, or 4 selected warp workers |
| `resident_ctas_per_sm` | 1, 2, 4 | 4 | persistent-grid cap per SM |

The fixed ABI choices are 32-row routing atoms, eight BF16 elements per
128-bit packet, 16-byte alignment, independent `1x1x1` CTAs, BF16 input/output,
and TVM-FFI compilation. They are correctness or kernel-architecture contracts,
not tuning variables in this sweep. The search therefore contains 144 finite
legal configurations.

### Cross-shape finalists

The score is the sum of six absolute medians: three dimensions times both
Nesterov modes. The first row is installed as the production default. The top
two are statistically tied, but selection intentionally follows absolute time.

| Configuration | Aggregate (µs) | Behind victor |
|---|---:|---:|
| `v1024_p1_t128_r4` | 3568.74 | 0.000% |
| `v512_p1_t128_r4` | 3568.79 | 0.001% |
| `v1024_p1_t256_r2` | 3570.84 | 0.059% |
| `v1024_p2_t128_r4` | 3573.93 | 0.146% |
| `v2048_p1_t128_r4` | 3613.42 | 1.252% |
| `v2048_p1_t256_r2` | 3616.05 | 1.326% |
| `v2048_p2_t128_r4` | 3616.14 | 1.328% |
| `v2048_p4_t128_r4` | 3622.30 | 1.501% |

All 144 anchor configurations compiled and passed exact parity. All 24
cross-shape finalist jobs also passed exact parity and completed within their
per-case timeout. Raw results are in
`results/sweep_emp2_mixed_l12_20260813.json`.

## 2026-08-13 14:13:14 UTC — EMP2 full 12-layer production matrix

GPU: `NVIDIA B200`; PyTorch: `2.13.0+cu130`; CUDA: `13.0`.

Settings: `L=12, warmup=5, samples=15, inner repeats=5`. Providers were
prewarmed and measured in rotating order. Times are median device latency.
EMP1 is the frozen one-grid-per-layer implementation; Dion v4 is the frozen
TorchInductor row-table implementation. Compilation is excluded.

### Nesterov off

| Case | Route | Elements | EMP2 (µs) | EMP1 (µs) | Dion v4 (µs) | Torch (µs) | EMP2 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 402,653,184 | 696.53 | 1650.92 | 1216.97 | 5380.51 | 4624.7 |
| w2_local_d4096 | w2-row-major | 201,326,592 | 358.79 | 769.86 | 641.67 | 2585.59 | 4489.0 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 201,326,592 | 359.64 | 767.81 | 675.44 | 2733.06 | 4478.5 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 100,663,296 | 205.42 | 418.41 | 383.39 | 1458.38 | 3920.3 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 100,663,296 | 205.25 | 418.39 | 382.15 | 1453.07 | 3923.6 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 3,145,728 | 85.64 | 314.02 | 181.41 | 655.89 | 293.9 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 786,432 | 86.12 | 302.37 | 183.03 | 662.02 | 73.1 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 301,989,888 | 528.22 | 1249.06 | 981.57 | 4209.30 | 4573.7 |
| w13_local_d4352 | w13-local | 454,557,696 | 789.14 | 1659.85 | 1362.37 | 6029.32 | 4608.1 |
| w2_local_d4352 | w2-row-major | 227,278,848 | 398.96 | 768.86 | 713.95 | 2962.23 | 4557.5 |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 227,278,848 | 398.99 | 767.10 | 740.35 | 3136.17 | 4557.1 |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 113,639,424 | 211.97 | 418.01 | 403.23 | 1592.36 | 4288.8 |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 113,639,424 | 208.11 | 418.82 | 399.96 | 1586.60 | 4368.5 |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 3,551,232 | 83.29 | 356.97 | 183.99 | 648.62 | 341.1 |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 887,808 | 85.03 | 419.64 | 185.66 | 652.38 | 83.5 |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 340,918,272 | 594.53 | 1274.89 | 1069.68 | 4796.38 | 4587.4 |
| w13_local_d4608 | w13-local | 509,607,936 | 885.52 | 2072.81 | 1522.12 | 6725.85 | 4603.9 |
| w2_local_d4608 | w2-row-major | 254,803,968 | 456.47 | 1214.67 | 784.79 | 3392.12 | 4465.7 |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 254,803,968 | 456.50 | 1218.75 | 819.40 | 3570.52 | 4465.4 |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 127,401,984 | 236.96 | 763.70 | 448.06 | 1759.23 | 4301.2 |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 127,401,984 | 235.94 | 764.43 | 448.31 | 1756.78 | 4319.9 |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 3,981,312 | 84.24 | 330.53 | 187.19 | 653.04 | 378.1 |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 995,328 | 84.63 | 367.61 | 184.36 | 654.14 | 94.1 |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 382,205,952 | 662.53 | 1656.48 | 1200.26 | 5379.92 | 4615.1 |

### Nesterov on

| Case | Route | Elements | EMP2 (µs) | EMP1 (µs) | Dion v4 (µs) | Torch (µs) | EMP2 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 402,653,184 | 696.95 | 1659.78 | 1225.97 | 6615.50 | 4621.9 |
| w2_local_d4096 | w2-row-major | 201,326,592 | 359.70 | 769.47 | 636.72 | 3155.43 | 4477.7 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 201,326,592 | 359.83 | 767.65 | 675.42 | 3309.59 | 4476.1 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 100,663,296 | 207.26 | 417.91 | 384.61 | 1725.79 | 3885.5 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 100,663,296 | 206.65 | 417.64 | 383.22 | 1726.07 | 3897.0 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 3,145,728 | 88.13 | 302.04 | 183.71 | 796.86 | 285.6 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 786,432 | 84.77 | 299.81 | 185.90 | 801.45 | 74.2 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 301,989,888 | 529.40 | 1249.09 | 982.05 | 5145.65 | 4563.5 |
| w13_local_d4352 | w13-local | 454,557,696 | 790.52 | 1678.17 | 1362.97 | 7427.67 | 4600.1 |
| w2_local_d4352 | w2-row-major | 227,278,848 | 399.97 | 772.76 | 713.47 | 3637.30 | 4545.9 |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 227,278,848 | 400.14 | 771.71 | 739.94 | 3804.61 | 4544.0 |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 113,639,424 | 208.90 | 416.35 | 402.04 | 1902.62 | 4352.0 |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 113,639,424 | 209.11 | 417.00 | 400.59 | 1901.41 | 4347.6 |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 3,551,232 | 84.68 | 367.74 | 188.35 | 792.08 | 335.5 |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 887,808 | 84.81 | 417.66 | 188.06 | 788.15 | 83.7 |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 340,918,272 | 595.35 | 1272.31 | 1070.07 | 5853.61 | 4581.1 |
| w13_local_d4608 | w13-local | 509,607,936 | 886.57 | 2090.84 | 1522.26 | 8282.77 | 4598.5 |
| w2_local_d4608 | w2-row-major | 254,803,968 | 457.70 | 1218.27 | 787.66 | 4170.33 | 4453.6 |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 254,803,968 | 457.93 | 1219.81 | 819.40 | 4336.21 | 4451.4 |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 127,401,984 | 237.16 | 762.56 | 449.12 | 2125.82 | 4297.6 |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 127,401,984 | 235.72 | 763.44 | 448.92 | 2123.14 | 4323.9 |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 3,981,312 | 84.89 | 328.68 | 187.84 | 796.85 | 375.2 |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 995,328 | 85.73 | 361.51 | 189.98 | 796.13 | 92.9 |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 382,205,952 | 663.35 | 1668.33 | 1199.88 | 6564.25 | 4609.4 |

### Result summary

| Provider | Cases | Exact | Close-only | Failed | Max abs | Max temporary MiB |
|---|---:|---:|---:|---:|---:|---:|
| current_emp2 | 48 | 48 | 0 | 0 | 0 | 0.00 |
| retired_emp1_per_layer | 48 | 48 | 0 | 0 | 0 | 0.00 |
| retired_dion_v4 | 48 | 48 | 0 | 0 | 0 | 972.00 |
| torch_unfused | 48 | 0 | 48 | 0 | 0.000488281 | 729.00 |

Across the complete matrix, EMP2 reduces latency by 48.0–79.7% relative to
EMP1 and by 41.8–55.0% relative to Dion v4. On the production mixed W13/W2
cases specifically, it reduces latency by 53.2–60.2% versus EMP1 and
44.4–46.2% versus Dion v4. EMP2 remains allocation-free and exact. The raw
samples and the renderer-produced report are in
`results/emp2_full_l12_prod_20260813.{json,md}`.
