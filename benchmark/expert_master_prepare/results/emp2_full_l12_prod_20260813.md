## 2026-08-13 14:13:14 UTC — full single-GPU benchmark

GPU: `NVIDIA B200`; PyTorch: `2.13.0+cu130`; CUDA: `13.0`.

Settings: `L=12, warmup=5, samples=15, inner repeats=5`.

Times are median device latency in microseconds. Providers were prewarmed and measured in rotating order. `TT MUP1` is applicable only to an unsharded, one-layer W13 bucket. The stream result is a traffic ceiling, not a semantic implementation.

### Nesterov off

| Case | Route | L | Elements | EMP2 (µs) | EMP1 (µs) | Dion v4 (µs) | TT MUP1 (µs) | Torch (µs) | Stream (µs) | EMP2 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 12 | 402,653,184 | 696.53 | 1650.92 | 1216.97 | — | 5380.51 | — | 4624.7 | — |
| w2_local_d4096 | w2-row-major | 12 | 201,326,592 | 358.79 | 769.86 | 641.67 | — | 2585.59 | — | 4489.0 | — |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 12 | 201,326,592 | 359.64 | 767.81 | 675.44 | — | 2733.06 | — | 4478.5 | — |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 12 | 100,663,296 | 205.42 | 418.41 | 383.39 | — | 1458.38 | — | 3920.3 | — |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 12 | 100,663,296 | 205.25 | 418.39 | 382.15 | — | 1453.07 | — | 3923.6 | — |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 12 | 3,145,728 | 85.64 | 314.02 | 181.41 | — | 655.89 | — | 293.9 | — |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 12 | 786,432 | 86.12 | 302.37 | 183.03 | — | 662.02 | — | 73.1 | — |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 12 | 301,989,888 | 528.22 | 1249.06 | 981.57 | — | 4209.30 | — | 4573.7 | — |
| w13_local_d4352 | w13-local | 12 | 454,557,696 | 789.14 | 1659.85 | 1362.37 | — | 6029.32 | — | 4608.1 | — |
| w2_local_d4352 | w2-row-major | 12 | 227,278,848 | 398.96 | 768.86 | 713.95 | — | 2962.23 | — | 4557.5 | — |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 12 | 227,278,848 | 398.99 | 767.10 | 740.35 | — | 3136.17 | — | 4557.1 | — |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 12 | 113,639,424 | 211.97 | 418.01 | 403.23 | — | 1592.36 | — | 4288.8 | — |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 12 | 113,639,424 | 208.11 | 418.82 | 399.96 | — | 1586.60 | — | 4368.5 | — |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 12 | 3,551,232 | 83.29 | 356.97 | 183.99 | — | 648.62 | — | 341.1 | — |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 12 | 887,808 | 85.03 | 419.64 | 185.66 | — | 652.38 | — | 83.5 | — |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 12 | 340,918,272 | 594.53 | 1274.89 | 1069.68 | — | 4796.38 | — | 4587.4 | — |
| w13_local_d4608 | w13-local | 12 | 509,607,936 | 885.52 | 2072.81 | 1522.12 | — | 6725.85 | — | 4603.9 | — |
| w2_local_d4608 | w2-row-major | 12 | 254,803,968 | 456.47 | 1214.67 | 784.79 | — | 3392.12 | — | 4465.7 | — |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 12 | 254,803,968 | 456.50 | 1218.75 | 819.40 | — | 3570.52 | — | 4465.4 | — |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 12 | 127,401,984 | 236.96 | 763.70 | 448.06 | — | 1759.23 | — | 4301.2 | — |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 12 | 127,401,984 | 235.94 | 764.43 | 448.31 | — | 1756.78 | — | 4319.9 | — |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 12 | 3,981,312 | 84.24 | 330.53 | 187.19 | — | 653.04 | — | 378.1 | — |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 12 | 995,328 | 84.63 | 367.61 | 184.36 | — | 654.14 | — | 94.1 | — |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 12 | 382,205,952 | 662.53 | 1656.48 | 1200.26 | — | 5379.92 | — | 4615.1 | — |

### Nesterov on

| Case | Route | L | Elements | EMP2 (µs) | EMP1 (µs) | Dion v4 (µs) | TT MUP1 (µs) | Torch (µs) | Stream (µs) | EMP2 GB/s | % stream |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w13_local_d4096 | w13-local | 12 | 402,653,184 | 696.95 | 1659.78 | 1225.97 | — | 6615.50 | — | 4621.9 | — |
| w2_local_d4096 | w2-row-major | 12 | 201,326,592 | 359.70 | 769.47 | 636.72 | — | 3155.43 | — | 4477.7 | — |
| routed_w13_fragment_d4096_ef128 | row-fragmented-w13 | 12 | 201,326,592 | 359.83 | 767.65 | 675.42 | — | 3309.59 | — | 4476.1 | — |
| routed_w13_fragment_d4096_ef256 | row-fragmented-w13-fine | 12 | 100,663,296 | 207.26 | 417.91 | 384.61 | — | 1725.79 | — | 3885.5 | — |
| routed_w2_fragment_d4096_ef128 | row-fragmented-w2 | 12 | 100,663,296 | 206.65 | 417.64 | 383.22 | — | 1726.07 | — | 3897.0 | — |
| shared_w13_column_d4096_f128 | column-fragmented-w13 | 12 | 3,145,728 | 88.13 | 302.04 | 183.71 | — | 796.86 | — | 285.6 | — |
| shared_w2_column_d4096_f256 | column-fragmented-w2 | 12 | 786,432 | 84.77 | 299.81 | 185.90 | — | 801.45 | — | 74.2 | — |
| mixed_w13_w2_d4096_ef128 | mixed-w13-w2 | 12 | 301,989,888 | 529.40 | 1249.09 | 982.05 | — | 5145.65 | — | 4563.5 | — |
| w13_local_d4352 | w13-local | 12 | 454,557,696 | 790.52 | 1678.17 | 1362.97 | — | 7427.67 | — | 4600.1 | — |
| w2_local_d4352 | w2-row-major | 12 | 227,278,848 | 399.97 | 772.76 | 713.47 | — | 3637.30 | — | 4545.9 | — |
| routed_w13_fragment_d4352_ef128 | row-fragmented-w13 | 12 | 227,278,848 | 400.14 | 771.71 | 739.94 | — | 3804.61 | — | 4544.0 | — |
| routed_w13_fragment_d4352_ef256 | row-fragmented-w13-fine | 12 | 113,639,424 | 208.90 | 416.35 | 402.04 | — | 1902.62 | — | 4352.0 | — |
| routed_w2_fragment_d4352_ef128 | row-fragmented-w2 | 12 | 113,639,424 | 209.11 | 417.00 | 400.59 | — | 1901.41 | — | 4347.6 | — |
| shared_w13_column_d4352_f128 | column-fragmented-w13 | 12 | 3,551,232 | 84.68 | 367.74 | 188.35 | — | 792.08 | — | 335.5 | — |
| shared_w2_column_d4352_f256 | column-fragmented-w2 | 12 | 887,808 | 84.81 | 417.66 | 188.06 | — | 788.15 | — | 83.7 | — |
| mixed_w13_w2_d4352_ef128 | mixed-w13-w2 | 12 | 340,918,272 | 595.35 | 1272.31 | 1070.07 | — | 5853.61 | — | 4581.1 | — |
| w13_local_d4608 | w13-local | 12 | 509,607,936 | 886.57 | 2090.84 | 1522.26 | — | 8282.77 | — | 4598.5 | — |
| w2_local_d4608 | w2-row-major | 12 | 254,803,968 | 457.70 | 1218.27 | 787.66 | — | 4170.33 | — | 4453.6 | — |
| routed_w13_fragment_d4608_ef128 | row-fragmented-w13 | 12 | 254,803,968 | 457.93 | 1219.81 | 819.40 | — | 4336.21 | — | 4451.4 | — |
| routed_w13_fragment_d4608_ef256 | row-fragmented-w13-fine | 12 | 127,401,984 | 237.16 | 762.56 | 449.12 | — | 2125.82 | — | 4297.6 | — |
| routed_w2_fragment_d4608_ef128 | row-fragmented-w2 | 12 | 127,401,984 | 235.72 | 763.44 | 448.92 | — | 2123.14 | — | 4323.9 | — |
| shared_w13_column_d4608_f128 | column-fragmented-w13 | 12 | 3,981,312 | 84.89 | 328.68 | 187.84 | — | 796.85 | — | 375.2 | — |
| shared_w2_column_d4608_f256 | column-fragmented-w2 | 12 | 995,328 | 85.73 | 361.51 | 189.98 | — | 796.13 | — | 92.9 | — |
| mixed_w13_w2_d4608_ef128 | mixed-w13-w2 | 12 | 382,205,952 | 663.35 | 1668.33 | 1199.88 | — | 6564.25 | — | 4609.4 | — |

### Correctness and temporary-allocation summary

All semantic providers were compared after one update against production EMP2 from identical BF16 inputs. Exactness is shown as `exact`; a non-exact historical result is reported rather than silently excluded.

| Provider | Cases | Exact | Close-only | Failed | Max abs | Max temporary MiB |
|---|---:|---:|---:|---:|---:|---:|
| current_emp2 | 48 | 48 | 0 | 0 | 0 | 0.00 |
| retired_emp1_per_layer | 48 | 48 | 0 | 0 | 0 | 0.00 |
| retired_dion_v4 | 48 | 48 | 0 | 0 | 0 | 972.00 |
| torch_unfused | 48 | 0 | 48 | 0 | 0.000488281 | 729.00 |
