# Expert-master compilation-cache test coverage

This directory owns the construction/runtime cache contract shared by Dion's
expert-master prepare and apply kernels. These tests inspect the current
process-local CuTeDSL callable caches; they do not use TorchInductor or
AOTAutograd counters.

Both cases require one SM100-family GPU. They use a three-layer, `128 x 128`,
FSDP1 local-complete route so communication and Newton--Schulz do not obscure
which prepare/apply specialization is requested.

## Alphabetical key

- **C** — construction-time prewarm and process-local compilation reuse

## Coverage table

| ID | Owner | Test | Inputs/configuration | Pass condition | Why |
|---|---|---|---|---|---|
| C1 | Dion | Cold construction then runtime | `L=3`, BF16 `[1,128,128]` masters, default EMP2/EMA1 configuration, Nesterov on, cautious decay off | Muon construction produces exactly one prepare miss and one apply miss, initializes no optimizer state, and does not mutate parameters; the first real step adds one hit to each cache with no new miss and matches exact momentum/parameter sentinels | Proves prewarm owns compilation and the first optimizer step cannot compile again |
| C2 | Dion | Warm independent optimizer | Two independent Muon instances with the same C1 specialization and different parameter storage | The second constructor and its first step each add prepare/apply hits while both miss counts and cache sizes remain fixed; both constructions are mutation-free and the stepped optimizer remains numerically exact | Proves cache identity is specialization-based rather than tied to one optimizer or tensor address |

## Deliberate exclusions

- Cross-process disk caching is not asserted: these direct CuTeDSL callables
  are cached by Dion's process-local `lru_cache`, not AOTAutograd.
- Compilation-key separation across resource configurations and compile-time
  flags remains owned by the individual EMP2/EMA1 compile suites.
- Pointer rebinding and route-shape variation remain owned by the individual
  prepare/apply API, schedule, and kernel suites.

## 2026-08-18 00:30 UTC — validation

The two cache-contract cases pass together and when run after the matrix-layout
suite: `2 passed`; combined invocation: `20 passed, 1 stale AOT test skipped`.
