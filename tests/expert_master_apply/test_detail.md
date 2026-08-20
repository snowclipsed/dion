# EMA1 test coverage

This directory owns the tests for Dion's persistent `expert_master_apply`
kernel and its immediate compilation and launch boundary. The affine schedule
it consumes is owned and proved by `tests/expert_master_prepare`; these tests
exercise that schedule in the reverse, route-to-physical direction.

All CUDA cases require one SM100-family GPU. EP and FSDP degrees are simulated
as route-planner inputs; no process group or collective is created. K11 is
optional because it allocates more than 4 GiB to exercise a signed-64-bit
physical offset.

## Alphabetical key

- **C** — configuration, compilation, and import behavior
- **K** — device-kernel arithmetic, reverse routing, and mutation behavior
- **A** — runtime API, aliasing, and CUDA-stream behavior

## Definitions

- `P_l [R,C]`: mutable rank-local BF16 physical parameter for layer `l`.
- `U_route [L*R,C]`: immutable BF16 update in affine destination order.
- `tiles [T,7]`: shared layer-aware affine work queue.
- One atom is `[32,C]`; one packet contains eight BF16 values.
- The independent CPU oracle performs the optimizer arithmetic in FP32 and
  rounds once when storing BF16. EMA1 must be within one BF16 ULP: Blackwell's
  packed `cvt.rn.bf16x2.f32` can choose the adjacent representable value for a
  tiny set of midpoint-neighbor FP32 results. Routing-only cases use exactly
  representable arithmetic and remain bit-exact.

## Coverage table

| ID | Owner | Test | Inputs/configurations | Pass/fail condition | Why |
|---|---|---|---|---|---|
| C1 | Dion | Resource-bound compilation | Lower `(32 threads,1 packet,32 vectors,1 CTA/SM)`, default, upper `(1024,8,4096,1)`; cautious decay off/on | All six CuTeDSL specializations compile | Covers default and both resource extremes |
| C2 | Dion | Invalid configuration | Invalid ABI/dtypes/atom/vector/thread/ILP/occupancy/alignment/cluster/compiler settings | Every case raises during validation | Prevents unsupported code generation |
| C3 | Dion | Lazy import | Fresh subprocess imports the package | CUDA stays uninitialized and CuTeDSL is not imported | Keeps ordinary Dion import lightweight |
| K1 | Dion | Random arithmetic parity | Random finite BF16 `P,U`; four optimizer scalar tuples; cautious decay off/on | Updated `P` is within one BF16 ULP of the independent FP32 oracle | Primary arithmetic gate |
| K2 | Dion | Targeted finite regimes | Zero, mixed signs, same/opposite signs, small/large finite values, BF16 rounding boundaries | Updated `P` is within one BF16 ULP | Covers meaningful arithmetic and cautious-mask edges |
| K3 | Dion | Identity reverse route | `C={17,4096}` | Every physical packet receives its matching route packet exactly | Separates arithmetic from complex routing |
| K4 | Dion | W13 reverse route | `(E,F,C)={(2,128,128),(1,128,4096),(1,128,17)}` | Projection-major route update lands in block-32 physical W13 order exactly | Exercises stride-two reverse routing |
| K5 | Dion | Fragmented reverse payload | One row-fragmented W13 and one column-fragmented row-major route | Reverse-received send-order values update the exact physical owners | Covers the post-collective ABI |
| K6 | Dion | Mixed bucket | One `E=1`, `D=F=4096` W13+W2 bucket | All three matrices update exactly without overlap | Minimal production mixed-region execution |
| K7 | Dion | Multilayer offsets and launch count | `L={1,3}` with distinct route values | Every layer is exact and the route invokes one device launch | Prevents per-layer grid regression |
| K8 | Dion | Persistent-grid tails | Tile counts around one CTA and queried persistent-grid capacity | Every scheduled packet executes exactly once | Covers partial CTA and grid-stride tails without hardcoded SM count |
| K9 | Dion | Short recurrence | Eight deterministic in-place optimizer updates | Every step remains within one BF16 ULP of the independent FP32 oracle | Detects state-order and repeated-application errors |
| K10 | Dion | Mutation and bounds | Immutable update/tile snapshots and aligned parameter canaries | Only scheduled parameter values change | Detects input mutation and packet overruns |
| K11 | Dion, optional | 64-bit physical offset | Parameter packet above BF16 element offset `2^31`; `DION_RUN_LARGE_INDEX_TEST=1` | High packet changes and neighboring guards do not | Confirms the signed-64-bit address ABI |
| A1 | Dion | Tensor/runtime validation | Wrong dtype/device/contiguity/shape/alignment/update size/tile table/schedule/binding | Launch rejects each case before execution | Enforces the unchecked device ABI |
| A2 | Dion | Aliasing rejection | Route update aliases a parameter; two parameter entries share storage | Raises an aliasing error | Stores require unique physical ownership |
| A3 | Dion | Current-stream behavior | Prewarmed kernel launched on a non-default PyTorch stream | Result is exact without device-wide synchronization | Verifies asynchronous optimizer integration |
| A4 | Dion | Pointer rebinding | Three generations of `L=3` parameter allocations enqueued without an intermediate sync | Each generation updates only its own storage | Proves storage replacement cannot leave stale pointers |
| A5 | Dion | Padding-only launch | One physical padding slab and zero useful rows; pointer binding and compile lookup replaced by fail-fast sentinels | Launch returns the supplied binding without reaching either sentinel and preserves the parameter exactly | Proves padding-only FSDP ranks perform no pointer staging, compilation, or device launch |
| A6 | Dion | Useful-prefix isolation | One useful and one padding slab | Only the useful parameter prefix changes; the tail sentinel remains exact | Proves the apply kernel preserves padding |
