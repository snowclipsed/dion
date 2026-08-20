# MatrixLayoutSpec test coverage

This document owns the `MatrixLayoutSpec` gather-mode contract tests implemented
in `../test_matrix_layout.py`. These are registration-time CPU tests; they do
not initialize CUDA or create a distributed process group.

## Alphabetical key

- **M** — static `MatrixLayoutSpec` construction and validation
- **R** — fragmented route and collective-participation compilation

The real four-rank collective proof remains the optional TorchTitan D3 test.
It is explicitly topology-gated to FSDP4 because that layout makes rank 3
padding-only; it is not part of Dion's default single-GPU test surface.

The current prepare/apply prewarm and runtime-reuse contract is owned by
`../expert_master_compile_cache/test_detail.md`. The historical AOTAutograd
cache test in `../test_matrix_layout.py` is intentionally skipped because the
expert-master kernels now launch directly through CuTeDSL/TVM-FFI.

## Coverage table

| ID | Owner | Test | Inputs/configurations | Pass/fail condition | Why |
|---|---|---|---|---|---|
| M1 | Dion | MXFP8 tail-padding exposure | Row-sharded physical `[4,128,128]`, three useful slabs, `FSDP4`, `mxfp8_gather` | Useful rows are exactly `[0,384)`, padding is `[384,512)`, ranks 0–2 own 128 useful/zero padding rows, and rank 3 owns zero useful/128 padding rows | Separates physical communication padding from logical optimizer matrices |
| M2 | Dion | BF16 padding rejection | Row-sharded physical `[2,128,128]` with only one declared useful slab, `FSDP2`, `bf16_gather` | Construction raises because BF16 gather mode must not contain physical tail padding | Preserves the padding-free BF16 gather contract |
| M3 | Dion | MXFP8 column-shard rejection | Column-sharded physical `[1,128,128]`, `FSDP2`, `mxfp8_gather` | Construction raises because MXFP8 payloads must shard whole 128-row slabs | Prevents FSDP cuts through the slab/scale-boundary contract |
| M4 | Dion | MXFP8 width alignment rejection | Row-sharded physical `[1,128,160]`, `FSDP1`, `mxfp8_gather` | Construction raises because width 160 does not contain complete 128-column scale atoms | Prevents communication shards from cutting the native scale-vector walk |
| M5 | Dion | MXFP8 region alignment rejection | Row-sharded physical `[2,128,128]` with a 96-row useful region, `FSDP2`, `mxfp8_gather` | Construction raises because the useful region stops inside a 128-row slab | Keeps every declared logical region on a physical shard boundary |
| R1 | Dion | One genuinely idle rank | Mixed W13/W2 three-slab useful prefix, `FSDP4`, one layer | Rank 3 alone sends one BF16 control to itself; active forward/reverse splits are unchanged and pairwise compatible | Prevents a zero-input/zero-output rank from dropping the collective without touching real data |
| R2 | Dion | Padding-only but logically active rank | Same layout with two layers | Rank 3 has zero physical source rows but owns a logical matrix, so no rank receives a control plan | Ensures padding alone does not activate the workaround |
| R3 | Dion | Multiple idle ranks | Same three useful slabs padded to `FSDP8`, one layer | Ranks 3–7 each send one control to idle sink 7; ranks 0–2 retain exact real splits | Proves control traffic scales only with genuinely idle participants |
| R4 | Dion | Persistent control binding | Active and idle-sink routes on CPU | Active tensors are returned by identity; both phases reuse the same one-element send and sink receive allocations | Rules out payload repacking and per-phase control allocation |
| R5 | Dion | Collective launch binding | Mocked async A2A on the FSDP4 idle sink | The launch receives persistent control tensors and augmented splits directly, yields once, and waits | Covers the runtime handoff without requiring a process group |
