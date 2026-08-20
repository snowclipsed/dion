"""Construction-time prewarm and runtime cache-reuse tests."""

from __future__ import annotations

import pytest
import torch

from dion import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    Muon,
    PhysicalShardAxis,
)
from dion.kernels.expert_master_apply.compile import (
    _compile_cached as _apply_compile_cached,
)
from dion.kernels.expert_master_prepare.compile import (
    _compile_cached as _prepare_compile_cached,
)


_LAYER_COUNT = 3
_LEARNING_RATE = 0.125
_MOMENTUM = 0.5


def _require_sm100() -> torch.device:
    """Return one CUDA device or skip when direct CuTeDSL kernels are unavailable."""

    if not torch.cuda.is_available():
        pytest.skip("expert-master cache tests require CUDA")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] != 10:
        pytest.skip("expert-master cache tests require an SM100-family GPU")
    return device


def _identity_update(value: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    """Keep the test focused on preparation/application rather than NS math."""

    del epsilon
    return value


def _local_complete_spec() -> MatrixLayoutSpec:
    """Build the smallest complete-matrix route used by both cache cases."""

    return MatrixLayoutSpec(
        physical_shape=(1, 128, 128),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=1,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.ROW_MAJOR,
                0,
                128,
                1,
                128,
                128,
            ),
        ),
    )


def _parameters(
    device: torch.device,
    *,
    value_offset: int,
) -> tuple[list[torch.nn.Parameter], list[torch.Tensor]]:
    """Create independent per-layer masters and immutable sentinels."""

    parameters = [
        torch.nn.Parameter(
            torch.full(
                (1, 128, 128),
                value_offset + layer + 1,
                dtype=torch.bfloat16,
                device=device,
            )
        )
        for layer in range(_LAYER_COUNT)
    ]
    originals = [parameter.detach().clone() for parameter in parameters]
    return parameters, originals


def _optimizer(
    parameters: list[torch.nn.Parameter],
    spec: MatrixLayoutSpec,
) -> Muon:
    """Construct the exact specialization whose prewarm behavior is measured."""

    return Muon(
        [{"params": parameters, "matrix_layout_spec": spec}],
        lr=_LEARNING_RATE,
        mu=_MOMENTUM,
        weight_decay=0.0,
        cautious_wd=False,
        nesterov=True,
        adjust_lr=None,
        newton_schulz_func=_identity_update,
        use_polar_express=False,
    )


def _assert_construction_is_mutation_free(
    optimizer: Muon,
    parameters: list[torch.nn.Parameter],
    originals: list[torch.Tensor],
) -> None:
    """Require prewarm to leave parameters and persistent state untouched."""

    assert len(optimizer.state) == 0
    for parameter, original in zip(parameters, originals, strict=True):
        assert torch.equal(parameter.view(torch.int16), original.view(torch.int16))


def _run_exact_step(
    optimizer: Muon,
    parameters: list[torch.nn.Parameter],
    originals: list[torch.Tensor],
) -> None:
    """Run one deterministic step and validate its exact BF16 sentinels."""

    gradients = [
        torch.full_like(parameter, (layer + 1) / 16)
        for layer, parameter in enumerate(parameters)
    ]
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient

    optimizer.step()
    torch.cuda.synchronize(parameters[0].device)

    for parameter, original, gradient in zip(
        parameters,
        originals,
        gradients,
        strict=True,
    ):
        expected_momentum = gradient
        expected_update = expected_momentum * _MOMENTUM + gradient
        expected_parameter = original - _LEARNING_RATE * expected_update
        actual_momentum = optimizer.state[parameter]["momentum"]
        assert torch.equal(
            actual_momentum.view(torch.int16),
            expected_momentum.view(torch.int16),
        )
        assert torch.equal(
            parameter.view(torch.int16),
            expected_parameter.view(torch.int16),
        )


def _clear_compile_caches() -> None:
    """Reset only Dion's process-local prepare/apply callable caches."""

    _prepare_compile_cached.cache_clear()
    _apply_compile_cached.cache_clear()


def test_c1_cold_constructor_prewarms_and_runtime_only_hits() -> None:
    """C1: construction compiles once; the first real step only reuses it."""

    device = _require_sm100()
    _clear_compile_caches()
    parameters, originals = _parameters(device, value_offset=0)
    optimizer = _optimizer(parameters, _local_complete_spec())

    prepare_after_construction = _prepare_compile_cached.cache_info()
    apply_after_construction = _apply_compile_cached.cache_info()
    assert prepare_after_construction.misses == 1
    assert prepare_after_construction.hits == 0
    assert prepare_after_construction.currsize == 1
    assert apply_after_construction.misses == 1
    assert apply_after_construction.hits == 0
    assert apply_after_construction.currsize == 1
    _assert_construction_is_mutation_free(optimizer, parameters, originals)

    _run_exact_step(optimizer, parameters, originals)

    prepare_after_step = _prepare_compile_cached.cache_info()
    apply_after_step = _apply_compile_cached.cache_info()
    assert prepare_after_step.misses == prepare_after_construction.misses
    assert prepare_after_step.hits == prepare_after_construction.hits + 1
    assert prepare_after_step.currsize == prepare_after_construction.currsize
    assert apply_after_step.misses == apply_after_construction.misses
    assert apply_after_step.hits == apply_after_construction.hits + 1
    assert apply_after_step.currsize == apply_after_construction.currsize


def test_c2_second_optimizer_reuses_warm_process_cache() -> None:
    """C2: independent construction and runtime share warm specializations."""

    device = _require_sm100()
    _clear_compile_caches()
    spec = _local_complete_spec()
    first_parameters, first_originals = _parameters(device, value_offset=0)
    first_optimizer = _optimizer(first_parameters, spec)
    _assert_construction_is_mutation_free(
        first_optimizer,
        first_parameters,
        first_originals,
    )
    prepare_after_cold = _prepare_compile_cached.cache_info()
    apply_after_cold = _apply_compile_cached.cache_info()

    second_parameters, second_originals = _parameters(device, value_offset=8)
    second_optimizer = _optimizer(second_parameters, spec)
    _assert_construction_is_mutation_free(
        second_optimizer,
        second_parameters,
        second_originals,
    )
    prepare_after_warm = _prepare_compile_cached.cache_info()
    apply_after_warm = _apply_compile_cached.cache_info()
    assert prepare_after_warm.misses == prepare_after_cold.misses == 1
    assert prepare_after_warm.hits == prepare_after_cold.hits + 1
    assert prepare_after_warm.currsize == prepare_after_cold.currsize == 1
    assert apply_after_warm.misses == apply_after_cold.misses == 1
    assert apply_after_warm.hits == apply_after_cold.hits + 1
    assert apply_after_warm.currsize == apply_after_cold.currsize == 1

    _run_exact_step(second_optimizer, second_parameters, second_originals)

    prepare_after_step = _prepare_compile_cached.cache_info()
    apply_after_step = _apply_compile_cached.cache_info()
    assert prepare_after_step.misses == prepare_after_warm.misses
    assert prepare_after_step.hits == prepare_after_warm.hits + 1
    assert apply_after_step.misses == apply_after_warm.misses
    assert apply_after_step.hits == apply_after_warm.hits + 1
    _assert_construction_is_mutation_free(
        first_optimizer,
        first_parameters,
        first_originals,
    )
