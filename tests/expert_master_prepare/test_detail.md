# EMP2 test coverage

This directory owns tests for Dion's fused `expert_master_prepare` kernel and
its immediate schedule, compilation, and launch boundary. TorchTitan planner
handover cases S9, S10, and S13 live in
`tests/unit_tests/distributed/mxfp8_fsdp/expert_master_prepare`.

All CUDA cases require exactly one SM100-family GPU. EP and FSDP degrees are
planner inputs only; the tests do not create a distributed process group or
run a collective. K11 is optional because it allocates slightly more than
4 GiB to cross the signed-32-bit BF16 element boundary.

## Alphabetical key

- **S** — registration-time schedule and route proof
- **C** — configuration, compilation, and import behavior
- **K** — device-kernel numerical, routing, and mutation behavior
- **A** — runtime API, aliasing, and CUDA-stream behavior

## Definitions

- `G [R,C]`: rank-local BF16 gradient.
- `M [R,C]`: rank-local BF16 momentum state.
- `U [Q,C]`: BF16 logical/send-order output.
- `pointers [L,2]`: persistent Int64 gradient/momentum address table.
- `tiles [T,7]`: layer ID plus six affine work-tile fields.
- One atom is `[32,C]`; one packet contains eight BF16 values.
- The independent numerical oracle evaluates both FMAs in FP32 and rounds to
  BF16 only at the two stores.

## Coverage table

| ID | Owner | Test | Inputs/configurations | Pass/fail condition | Why |
|---|---|---|---|---|---|
| S1 | Dion | Identity schedule | `R={32,64,224}`, `C={16,17,128,1024}` | Every source packet maps to itself exactly once | Establishes the simplest route |
| S2 | Dion | W13 interleaving | `E={1,3}`, `F={128,256}`, `C={128,256}` | Schedule exactly matches physical `[E,F/32,2,32,C]` to logical `[E,2,F,C]` | Validates W1/W3 deinterleaving |
| S3 | Dion | Row-major mapping | Matrices `{1,3}`, rows `{128,256}`, columns `{128,256}` | Exact stride-one mapping with complete coverage | Covers W2 regions |
| S4 | Dion | Mixed bucket | One `E=1`, `D=F=4096` W13+W2 bucket | All three matrices are covered once without overlap | Covers the combined-region boundary |
| S5 | Dion | Fragmented send order | One row-fragmented W13 route and one column-fragmented row-major route | Schedule exactly matches independent `source_rows -> send_rows` tables | Validates collective-payload order |
| S6 | Dion | Narrow atoms | `C={16,17,18,32,34,36}` | Grouped atoms and the final partial group cover every packet once | Covers shared-expert FSDP widths |
| S7 | Dion | Wide atoms | `C={1024,4096,4352,4608}` | Each atom is split into contiguous, nonoverlapping packet intervals | Covers production routed widths |
| S8 | Dion | Positive affine runs | Source strides `+1`, `+2`, with discontinuities | All emitted strides are positive and jumps begin a new exact run | Covers every intended production run form |
| S9 | TorchTitan | Focused production handover | All nine pairs from `D/F={4096,4352,4608}`, distributed across routed `E=512, EP8, eFSDP={128,256}` and shared `E=1, FSDP={128,256}`; plus `1024²`, `128²`, `128x256`, `256x128` | Every bucket becomes the correct Dion spec and exact rank-local schedule | Covers production values without a topology/rank Cartesian product |
| S10 | TorchTitan | Rank boundaries and uneven owner | First/last rank for representative routed/shared FSDP128/256 plans; three matrices over FSDP4 | Exact schedules on boundary ranks; uneven ownership is `(1,1,1,0)` | Catches rank offsets and zero-owner behavior |
| S11 | Dion | Invalid schedule rejection | Partial atoms, reordered atom rows, duplicate/missing or unaligned destinations, invalid source permutation, dtype/rank errors | Registration raises before compilation or launch | Protects the unchecked device hot path |
| S12 | Dion | Flattened multilayer queue | Three layers with disjoint destinations | Queue has exact per-layer counts, ordered layer IDs, and complete packet coverage | Enforces the one-grid scheduler ABI |
| S13 | Dion + TorchTitan | Padded useful-prefix schedules | Empty route plus shared `D={4096,4352,4608}, FSDP128` and a partially padded `128², FSDP2` shard | Useful prefixes have exact affine coverage; padding-only ranks compile an explicit empty queue | Keeps padding out of runtime descriptor interpretation and optimizer math |
| C1 | Dion | Resource-bound compilation | Lower `(32 threads,1 packet,32 vectors,1 CTA/SM)`, default, upper `(1024,8,4096,1)`; Nesterov off/on | All six CuTeDSL specializations compile | Covers default and both resource extremes |
| C2 | Dion | Invalid configuration | Invalid ABI/dtype/atom/vector/thread/ILP/occupancy/alignment/cluster/compiler settings | Every case raises during validation | Prevents unsupported code generation |
| C3 | Dion | Lazy import | Fresh subprocess imports the package | CUDA remains uninitialized and CuTeDSL is not imported | Keeps ordinary Dion import lightweight |
| K1 | Dion | Random arithmetic parity | Random finite BF16 `G,M`; `mu={0,0.9,0.95,1}`; Nesterov off/on | `M` and `U` are bit-exact with the FP32-FMA oracle | Primary arithmetic gate |
| K2 | Dion | Targeted finite regimes | Zero, mixed signs, cancellation, small/large finite values, BF16 rounding boundaries | Both stores are bit-exact with the oracle | Covers meaningful numerical edge behavior |
| K3 | Dion | Identity-route launch | `C={17,4096}` | Every output and momentum packet is bit-exact | Separates arithmetic from complex routing |
| K4 | Dion | W13-route launch | `(E,F,C)={(2,128,128),(1,128,4096),(1,128,17)}` | Direct logical W13 output and physical momentum are bit-exact | Exercises stride-two routing |
| K5 | Dion | Fragmented-send launch | One row-fragmented and one column-fragmented rank-local route | Direct send buffer equals the independent scatter oracle exactly | Tests the buffer handed to communication |
| K6 | Dion | Mixed-bucket launch | One `E=1`, `D=F=4096` W13+W2 bucket | All three matrices and momentum state match exactly | Minimal production mixed-region execution |
| K7 | Dion | Multi-layer offsets and launch count | `L={1,3}` with distinct layer values | Each layer writes only its destination slice, matches exactly, and the route calls the device launcher once | Prevents regression to one grid per layer |
| K8 | Dion | Persistent-grid tails | Tile counts around one CTA and around queried `SMs * resident CTAs * warps/CTA` | Every tile executes exactly once | Validates partial CTA and persistent-loop tails without hardcoded SM count |
| K9 | Dion | Short recurrence | Eight deterministic optimizer updates | Every step remains bit-exact | Detects momentum ordering/state errors |
| K10 | Dion | Mutation and bounds | Read-only snapshots plus aligned prefix/suffix canaries | Only scheduled `M/U` values change; `G`, tiles, and guards remain exact | Detects accidental mutation and packet overruns |
| K11 | Dion, optional | 64-bit destination offset | Destination BF16 element index above `2^31`; enabled by `DION_RUN_LARGE_INDEX_TEST=1` | High-offset packet changes and neighboring guards do not | Confirms the declared 64-bit address ABI |
| A1 | Dion | Tensor/runtime validation | Wrong dtype/device/contiguity/shape/alignment/tile table/atom size | Launch rejects each case before execution | Enforces the device ABI |
| A2 | Dion | Workspace alias rejection | Public boundary with `U` aliasing `G` or `M` | Raises an aliasing error | Output stores require distinct storage |
| A3 | Dion | Current-stream behavior | Prewarmed kernel launched on a non-default PyTorch stream with event ordering | Result matches without device-wide synchronization | Verifies asynchronous optimizer integration |
| A4 | Dion | Pointer rebinding | Three generations of `L=3` gradient/momentum allocations enqueued without an intermediate sync | Every generation updates only its own states and output exactly | Proves `zero_grad(set_to_none=True)` cannot leave stale addresses |
| A5 | Dion | Padding-only launch | One physical padding slab and zero useful rows; pointer binding and compile lookup replaced by fail-fast sentinels | Launch returns the supplied binding without reaching either sentinel and leaves momentum exact | Proves padding-only FSDP ranks perform no pointer staging, compilation, or device launch |
| A6 | Dion | Useful-prefix isolation | One useful and one padding slab | Only the useful momentum prefix/output changes; tail sentinels remain exact | Proves affine work never reads or writes tail padding |
