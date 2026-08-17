# Expert-master apply benchmark

This directory owns every benchmark implementation for Dion's fused
`expert_master_apply` boundary. Production EMA1 is imported as a provider; the
retired ABI-v6 TorchInductor implementation exists only under
`providers/retired` and is never imported by Dion.

Run from the Dion repository root with TorchTitan's environment:

```bash
PYTHONPATH=. /workspace/torchtitan-neo/.venv/bin/python \
  -m benchmark.expert_master_apply.run --suite full --layers 12 \
  --json benchmark/expert_master_apply/results/full_l12_YYYYMMDD.json \
  --markdown benchmark/expert_master_apply/results/full_l12_YYYYMMDD.md

PYTHONPATH=. /workspace/torchtitan-neo/.venv/bin/python \
  -m benchmark.expert_master_apply.sweep --devices 0,1,2,3 \
  --layers 12 --timeout 15 --finalists 8 \
  --json benchmark/expert_master_apply/results/sweep_YYYYMMDD.json
```

Every provider is prewarmed, run from identical BF16 parameter state, and
checked against production EMA1 before timing. Semantic opponents may differ
by at most one BF16 ULP. Parameter restoration and compilation are excluded;
provider order rotates between CUDA-event samples. Effective bandwidth counts
the irreducible traffic: read old parameter and route update, then write the
new parameter, or six bytes per physical BF16 element.

EP/FSDP cases simulate one rank's route and do not time collectives. Raw JSON
and rendered reports belong in `results/` and should not be staged by default.
The finite sweep varies affine work per warp, packet ILP, CTA width, and the
persistent grid cap; it supports four-GPU work splitting and selects the
winner by summed absolute latency on mixed W13/W2 production shapes.


    ____       _                ____      __       ____          __
   / __ \_____(_)___ ___  ___  /  _/___  / /____  / / /__  _____/ /_
  / /_/ / ___/ / __ `__ \/ _ \ / // __ \/ __/ _ \/ / / _ \/ ___/ __/
 / ____/ /  / / / / / / /  __// // / / / /_/  __/ / /  __/ /__/ /_
/_/   /_/  /_/_/ /_/ /_/\___/___/_/ /_/\__/\___/_/_/\___/\___/\__/

## 2026-08-13 23:48:47 UTC — full single-GPU benchmark

GPU: `NVIDIA B200`; PyTorch: `2.13.0+cu130`; CUDA: `13.0`.

Settings: `L=12, warmup=5, samples=15, inner repeats=5`.

Times are median device latency in microseconds. Compilation and state restoration are excluded. Providers are measured in rotating order. Effective bandwidth counts EMA1's irreducible two BF16 reads and one BF16 write. The stream result is a traffic ceiling, not an optimizer implementation.

### Cautious weight decay off

| Case | Route | L | Elements | EMA1 (µs) | Inductor v6 (µs) | Torch (µs) | Stream (µs) | EMA1 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 12 | 402,653,184 | 572.04 | 484.76 | 4705.91 | — | 4223.4 | — |
| w2_local_d4096 | w2-row-major | 12 | 201,326,592 | 299.63 | 216.47 | 2407.19 | — | 4031.5 | — |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 12 | 201,326,592 | 302.50 | 374.78 | 2997.87 | — | 3993.2 | — |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 12 | 100,663,296 | 181.25 | 303.51 | 1555.87 | — | 3332.3 | — |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 12 | 100,663,296 | 177.81 | 303.32 | 1555.67 | — | 3396.7 | — |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 12 | 3,145,728 | 67.07 | 183.87 | 782.93 | — | 281.4 | — |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 12 | 786,432 | 65.94 | 178.13 | 786.77 | — | 71.6 | — |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 12 | 301,989,888 | 435.63 | 508.11 | 4613.09 | — | 4159.4 | — |
| w13_local_d4352 | w13-local | 12 | 454,557,696 | 652.29 | 549.90 | 5285.89 | — | 4181.2 | — |
| w2_local_d4352 | w2-row-major | 12 | 227,278,848 | 332.81 | 243.93 | 2760.29 | — | 4097.4 | — |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 12 | 227,278,848 | 332.36 | 600.45 | 3468.94 | — | 4102.9 | — |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 12 | 113,639,424 | 181.65 | 253.13 | 1787.29 | — | 3753.5 | — |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 12 | 113,639,424 | 180.64 | 252.92 | 1785.61 | — | 3774.6 | — |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 12 | 3,551,232 | 62.89 | 187.98 | 768.83 | — | 338.8 | — |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 12 | 887,808 | 60.99 | 182.68 | 763.30 | — | 87.3 | — |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 12 | 340,918,272 | 490.87 | 569.56 | 5278.13 | — | 4167.1 | — |
| w13_local_d4608 | w13-local | 12 | 509,607,936 | 731.51 | 615.43 | 5899.08 | — | 4179.9 | — |
| w2_local_d4608 | w2-row-major | 12 | 254,803,968 | 379.51 | 316.42 | 3074.22 | — | 4028.4 | — |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 12 | 254,803,968 | 379.49 | 449.33 | 3895.05 | — | 4028.6 | — |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 12 | 127,401,984 | 205.24 | 275.87 | 2014.86 | — | 3724.4 | — |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 12 | 127,401,984 | 204.21 | 274.03 | 2015.24 | — | 3743.2 | — |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 12 | 3,981,312 | 61.35 | 169.00 | 721.81 | — | 389.4 | — |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 12 | 995,328 | 62.83 | 183.34 | 764.76 | — | 95.1 | — |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 12 | 382,205,952 | 546.20 | 625.43 | 5893.41 | — | 4198.5 | — |

### Cautious weight decay on

| Case | Route | L | Elements | EMA1 (µs) | Inductor v6 (µs) | Torch (µs) | Stream (µs) | EMA1 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 12 | 402,653,184 | 587.97 | 596.99 | 8920.10 | — | 4108.9 | — |
| w2_local_d4096 | w2-row-major | 12 | 201,326,592 | 310.08 | 318.05 | 4369.00 | — | 3895.6 | — |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 12 | 201,326,592 | 315.80 | 467.96 | 4958.25 | — | 3825.1 | — |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 12 | 100,663,296 | 187.37 | 278.52 | 2484.59 | — | 3223.5 | — |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 12 | 100,663,296 | 184.54 | 279.58 | 2483.20 | — | 3272.9 | — |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 12 | 3,145,728 | 67.58 | 186.82 | 1297.54 | — | 279.3 | — |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 12 | 786,432 | 64.84 | 186.43 | 1305.55 | — | 72.8 | — |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 12 | 301,989,888 | 447.49 | 646.53 | 7894.20 | — | 4049.1 | — |
| w13_local_d4352 | w13-local | 12 | 454,557,696 | 670.30 | 676.06 | 10017.17 | — | 4068.9 | — |
| w2_local_d4352 | w2-row-major | 12 | 227,278,848 | 342.22 | 334.02 | 5105.68 | — | 3984.8 | — |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 12 | 227,278,848 | 344.87 | 517.72 | 5806.57 | — | 3954.2 | — |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 12 | 113,639,424 | 190.66 | 311.09 | 2862.45 | — | 3576.1 | — |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 12 | 113,639,424 | 191.08 | 309.04 | 2858.94 | — | 3568.4 | — |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 12 | 3,551,232 | 65.68 | 191.56 | 1293.24 | — | 324.4 | — |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 12 | 887,808 | 65.09 | 185.96 | 1279.90 | — | 81.8 | — |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 12 | 340,918,272 | 504.02 | 733.36 | 8911.46 | — | 4058.4 | — |
| w13_local_d4608 | w13-local | 12 | 509,607,936 | 751.19 | 756.31 | 11135.41 | — | 4070.4 | — |
| w2_local_d4608 | w2-row-major | 12 | 254,803,968 | 389.52 | 367.42 | 5842.13 | — | 3924.9 | — |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 12 | 254,803,968 | 392.01 | 773.99 | 6663.57 | — | 3899.9 | — |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 12 | 127,401,984 | 215.26 | 340.20 | 3204.34 | — | 3551.1 | — |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 12 | 127,401,984 | 215.20 | 338.94 | 3205.08 | — | 3552.1 | — |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 12 | 3,981,312 | 64.46 | 193.91 | 1289.36 | — | 370.6 | — |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 12 | 995,328 | 67.51 | 194.39 | 1286.84 | — | 88.5 | — |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 12 | 382,205,952 | 561.41 | 806.68 | 9913.32 | — | 4084.7 | — |

### Correctness and temporary-allocation summary

All semantic opponents were compared after one application from identical BF16 state. EMA1 is the timing reference; exact and one-ULP-equivalent cases are reported separately.

| Provider | Cases | Exact | 1-ULP only | Failed | Max ULP | Max abs | Max temporary MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| current_ema1 | 48 | 48 | 0 | 0 | 0 | 0 | 0.00 |
| retired_torchinductor_v6 | 48 | 48 | 0 | 0 | 0 | 0 | 729.00 |
| torch_unfused | 48 | 11 | 37 | 0 | 1 | 4.76837e-07 | 891.00 |

EMA1 wins 40 of 48 comparisons against the retired ABI-v6 boundary. It wins
every fragmented/shared route and every production mixed W13/W2 route. On the
mixed routes, it reduces latency by 12.7–31.3%; across all non-local routes the
reduction is 15.5–66.8%. The remaining regressions are the contiguous local
routes: without cautious decay, EMA1 is 18.0–18.9% slower for W13 and
19.9–38.4% slower for W2; cautious W2 at 4352/4608 is 2.5–6.0% slower. EMA1
remains allocation-free, and all semantic opponents pass the one-ULP gate.


    ____       _                ____      __       ____          __
   / __ \_____(_)___ ___  ___  /  _/___  / /____  / / /__  _____/ /_
  / /_/ / ___/ / __ `__ \/ _ \ / // __ \/ __/ _ \/ / / _ \/ ___/ __/
 / ____/ /  / / / / / / /  __// // / / / /_/  __/ / /  __/ /__/ /_
/_/   /_/  /_/_/ /_/ /_/\___/___/_/ /_/\__/\___/_/_/\___/\___/\__/

## 2026-08-13 23:52:21 UTC — full single-GPU benchmark

GPU: `NVIDIA B200`; PyTorch: `2.13.0+cu130`; CUDA: `13.0`.

Settings: `L=1, warmup=5, samples=15, inner repeats=10`.

Times are median device latency in microseconds. Compilation and state restoration are excluded. Providers are measured in rotating order. Effective bandwidth counts EMA1's irreducible two BF16 reads and one BF16 write. The stream result is a traffic ceiling, not an optimizer implementation.

### Cautious weight decay off

| Case | Route | L | Elements | EMA1 (µs) | Inductor v6 (µs) | Torch (µs) | Stream (µs) | EMA1 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| diag_identity_128 | identity | 1 | 32,768 | 34.92 | 56.12 | 51.46 | 11.77 | 5.6 | 33.72 |
| diag_tail_c17 | identity-tail | 1 | 4,352 | 34.88 | 56.79 | 50.30 | 11.67 | 0.7 | 33.46 |
| diag_w13_128 | w13-local | 1 | 32,768 | 34.72 | 56.17 | 51.20 | 11.59 | 5.7 | 33.39 |
| w13_local_d4096 | w13-local | 1 | 33,554,432 | 62.90 | 74.13 | 393.32 | 59.29 | 3200.6 | 94.26 |
| w2_local_d4096 | w2-row-major | 1 | 16,777,216 | 35.57 | 62.81 | 202.77 | 36.62 | 2830.2 | 102.97 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 1 | 16,777,216 | 36.34 | 70.51 | 249.57 | 36.62 | 2769.9 | 100.76 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 1 | 8,388,608 | 34.35 | 68.15 | 127.04 | 23.27 | 1465.2 | 67.75 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 1 | 8,388,608 | 33.47 | 68.82 | 127.07 | 23.25 | 1503.7 | 69.46 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 1 | 262,144 | 32.98 | 68.40 | 67.34 | 11.79 | 47.7 | 35.73 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 1 | 65,536 | 32.52 | 67.65 | 67.01 | 11.72 | 12.1 | 36.04 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 1 | 25,165,824 | 56.60 | 70.88 | 382.35 | 46.90 | 2668.0 | 82.87 |
| w13_local_d4352 | w13-local | 1 | 37,879,808 | 64.31 | 82.74 | 442.07 | 65.94 | 3534.3 | 102.54 |
| w2_local_d4352 | w2-row-major | 1 | 18,939,904 | 34.27 | 59.32 | 230.70 | 39.69 | 3315.8 | 115.82 |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 1 | 18,939,904 | 34.20 | 71.65 | 288.68 | 39.70 | 3322.9 | 116.08 |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 1 | 9,469,952 | 32.35 | 68.67 | 146.18 | 25.19 | 1756.3 | 77.87 |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 1 | 9,469,952 | 32.49 | 69.30 | 146.41 | 24.96 | 1748.9 | 76.82 |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 1 | 295,936 | 33.06 | 67.32 | 65.91 | 11.51 | 53.7 | 34.82 |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 1 | 73,984 | 33.08 | 67.38 | 66.17 | 11.61 | 13.4 | 35.10 |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 1 | 28,409,856 | 60.06 | 71.88 | 438.89 | 51.90 | 2838.1 | 86.41 |
| w13_local_d4608 | w13-local | 1 | 42,467,328 | 86.63 | 91.75 | 492.34 | 72.27 | 2941.4 | 83.43 |
| w2_local_d4608 | w2-row-major | 1 | 21,233,664 | 45.58 | 60.34 | 258.15 | 42.82 | 2794.9 | 93.94 |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 1 | 21,233,664 | 46.18 | 70.88 | 325.32 | 42.86 | 2758.9 | 92.81 |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 1 | 10,616,832 | 33.98 | 70.02 | 166.44 | 26.81 | 1874.4 | 78.88 |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 1 | 10,616,832 | 33.88 | 69.63 | 166.80 | 27.03 | 1879.9 | 79.76 |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 1 | 331,776 | 33.21 | 67.89 | 67.53 | 11.56 | 59.9 | 34.81 |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 1 | 82,944 | 33.69 | 67.27 | 65.94 | 11.71 | 14.8 | 34.76 |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 1 | 31,850,496 | 61.96 | 72.70 | 490.19 | 57.23 | 3084.1 | 92.36 |

### Cautious weight decay on

| Case | Route | L | Elements | EMA1 (µs) | Inductor v6 (µs) | Torch (µs) | Stream (µs) | EMA1 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| diag_identity_128 | identity | 1 | 32,768 | 33.54 | 59.57 | 92.72 | 11.81 | 5.9 | 35.23 |
| diag_tail_c17 | identity-tail | 1 | 4,352 | 33.08 | 59.93 | 91.88 | 11.86 | 0.8 | 35.84 |
| diag_w13_128 | w13-local | 1 | 32,768 | 33.45 | 58.26 | 91.39 | 11.68 | 5.9 | 34.92 |
| w13_local_d4096 | w13-local | 1 | 33,554,432 | 64.11 | 95.44 | 745.06 | 59.69 | 3140.4 | 93.11 |
| w2_local_d4096 | w2-row-major | 1 | 16,777,216 | 34.70 | 61.36 | 367.83 | 36.82 | 2901.2 | 106.11 |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 1 | 16,777,216 | 34.53 | 71.46 | 416.97 | 36.72 | 2914.9 | 106.33 |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 1 | 8,388,608 | 34.15 | 69.27 | 207.08 | 23.64 | 1473.7 | 69.20 |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 1 | 8,388,608 | 35.21 | 71.95 | 206.44 | 23.39 | 1429.4 | 66.41 |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 1 | 262,144 | 33.80 | 68.98 | 108.61 | 11.93 | 46.5 | 35.28 |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 1 | 65,536 | 34.06 | 69.61 | 109.34 | 11.97 | 11.5 | 35.16 |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 1 | 25,165,824 | 58.90 | 73.64 | 660.49 | 47.32 | 2563.8 | 80.34 |
| w13_local_d4352 | w13-local | 1 | 37,879,808 | 65.96 | 91.84 | 836.90 | 65.95 | 3445.8 | 99.99 |
| w2_local_d4352 | w2-row-major | 1 | 18,939,904 | 35.54 | 61.51 | 427.75 | 39.95 | 3197.6 | 112.40 |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 1 | 18,939,904 | 34.99 | 73.01 | 483.90 | 39.83 | 3247.9 | 113.84 |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 1 | 9,469,952 | 34.92 | 72.11 | 232.78 | 25.25 | 1627.2 | 72.31 |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 1 | 9,469,952 | 34.68 | 72.05 | 233.43 | 25.32 | 1638.3 | 73.01 |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 1 | 295,936 | 33.96 | 70.60 | 110.76 | 12.12 | 52.3 | 35.68 |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 1 | 73,984 | 34.31 | 69.36 | 109.64 | 12.13 | 12.9 | 35.36 |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 1 | 28,409,856 | 62.57 | 74.62 | 745.57 | 51.92 | 2724.3 | 82.98 |
| w13_local_d4608 | w13-local | 1 | 42,467,328 | 89.08 | 102.00 | 929.39 | 72.60 | 2860.2 | 81.50 |
| w2_local_d4608 | w2-row-major | 1 | 21,233,664 | 47.31 | 61.22 | 490.72 | 43.09 | 2692.8 | 91.07 |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 1 | 21,233,664 | 48.41 | 74.56 | 559.29 | 43.07 | 2631.6 | 88.96 |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 1 | 10,616,832 | 33.78 | 71.50 | 261.30 | 27.16 | 1885.6 | 80.40 |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 1 | 10,616,832 | 34.62 | 72.47 | 263.00 | 27.26 | 1840.1 | 78.75 |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 1 | 331,776 | 33.94 | 70.56 | 110.06 | 12.12 | 58.6 | 35.70 |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 1 | 82,944 | 34.02 | 71.10 | 108.66 | 11.96 | 14.6 | 35.16 |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 1 | 31,850,496 | 64.51 | 76.91 | 828.52 | 57.75 | 2962.6 | 89.53 |

### Correctness and temporary-allocation summary

All semantic opponents were compared after one application from identical BF16 state. EMA1 is the timing reference; exact and one-ULP-equivalent cases are reported separately.

| Provider | Cases | Exact | 1-ULP only | Failed | Max ULP | Max abs | Max temporary MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| current_ema1 | 54 | 54 | 0 | 0 | 0 | 0 | 0.00 |
| retired_torchinductor_v6 | 54 | 54 | 0 | 0 | 0 | 0 | 60.75 |
| torch_unfused | 54 | 29 | 25 | 0 | 1 | 2.38419e-07 | 891.00 |


EMA1 wins all 54 single-layer comparisons against the retired ABI-v6
implementation, including all 48 production cases. Across the production
routes, the median latency reduction is 50.6% (range 5.6–53.1%). The smaller
single-layer working sets expose fixed launch and route-table overhead most
clearly; the 12-layer table above remains the production-oriented comparison.
EMA1 is exact against its own reference and allocation-free in every case.
