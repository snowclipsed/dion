import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dion import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    PhysicalShardAxis,
)
from dion.matrix_layout import (
    EXPERT_MASTER_COMPILE_ABI,
    ExpertMasterCollectiveBinding,
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
    MatrixOwnershipKind,
    allocate_expert_master_workspaces,
    allocate_local_expert_master_workspace,
    apply_expert_master_update,
    build_expert_master_route,
    build_fragmented_expert_master_route,
    classify_matrix_ownership,
    pack_expert_master_reverse,
    prepare_expert_master_local,
    prepare_expert_master_send,
    unpack_expert_master_receive,
)
from dion.muon import (
    _all_to_all_single_with_route_participation,
    _expert_master_prewarm_inputs,
)
from dion.kernels.expert_master_apply import ExpertMasterApplyBinding
from dion.kernels.expert_master_prepare import ExpertMasterPrepareBinding


def _require_emp_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("expert-master execution requires CUDA")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] != 10:
        pytest.skip("expert-master execution requires an SM100-family GPU")
    return device


def _column_spec(world_size: int = 4) -> MatrixLayoutSpec:
    return MatrixLayoutSpec(
        physical_shape=(3, 128, 128),
        shard_axis=PhysicalShardAxis.COLUMNS,
        fsdp_degree=world_size,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=3,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.W13_BLOCK32,
                0,
                256,
                2,
                128,
                128,
            ),
            MatrixRegionSpec(
                MatrixRegionKind.ROW_MAJOR,
                256,
                128,
                1,
                128,
                128,
            ),
        ),
    )


def _row_spec(world_size: int = 4) -> MatrixLayoutSpec:
    return MatrixLayoutSpec(
        physical_shape=(8, 128, 128),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=world_size,
        fsdp_mesh_dim_name="efsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.W13_BLOCK32,
                0,
                1024,
                8,
                128,
                128,
            ),
        ),
    )


def _fragmented_w13_row_spec(world_size: int = 2) -> MatrixLayoutSpec:
    return MatrixLayoutSpec(
        physical_shape=(6, 128, 128),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=world_size,
        fsdp_mesh_dim_name="efsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.W13_BLOCK32,
                0,
                768,
                6,
                128,
                128,
            ),
        ),
    )


def _fragmented_shared_row_spec(world_size: int = 4) -> MatrixLayoutSpec:
    return MatrixLayoutSpec(
        physical_shape=(4, 128, 128),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=world_size,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.ROW_MAJOR,
                0,
                512,
                2,
                256,
                128,
            ),
        ),
    )


def _padded_mixed_spec(world_size: int = 4) -> MatrixLayoutSpec:
    """Return three useful mixed-layout slabs followed by tail padding."""

    return MatrixLayoutSpec(
        physical_shape=(world_size, 128, 128),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=world_size,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.W13_BLOCK32,
                0,
                256,
                2,
                128,
                128,
            ),
            MatrixRegionSpec(
                MatrixRegionKind.ROW_MAJOR,
                256,
                128,
                1,
                128,
                128,
            ),
        ),
        gather_mode="mxfp8_gather",
    )


def _split_flat(tensor: torch.Tensor, sizes: tuple[int, ...]) -> list[torch.Tensor]:
    return list(torch.split(tensor.reshape(-1), sizes))


@torch.no_grad()
def _simulate_round_trip(
    spec: MatrixLayoutSpec,
    layer_count: int,
    *,
    explicit_ep_axis: bool = False,
) -> None:
    device = _require_emp_device()
    world_size = spec.fsdp_degree
    routes = [
        build_fragmented_expert_master_route(
            spec,
            layer_count,
            rank,
            world_size,
        )
        .to(device)
        for rank in range(world_size)
    ]
    gradients: list[list[torch.Tensor]] = []
    momentums: list[list[torch.Tensor]] = []
    parameters: list[list[torch.Tensor]] = []
    sends: list[torch.Tensor] = []
    send_workspaces: list[tuple[torch.Tensor, torch.Tensor]] = []
    for rank, route in enumerate(routes):
        rank_gradients = [
            (
                torch.arange(
                    torch.tensor(spec.local_shape).prod(),
                    device=device,
                )
                .reshape(spec.local_shape)
                .to(torch.bfloat16)
                + 1000 * layer
                + rank
            )
            for layer in range(layer_count)
        ]
        if explicit_ep_axis:
            rank_gradients = [value.unsqueeze(0) for value in rank_gradients]
        rank_momentums = [torch.zeros_like(value) for value in rank_gradients]
        rank_parameters = [torch.zeros_like(value) for value in rank_gradients]
        gradients.append(rank_gradients)
        momentums.append(rank_momentums)
        parameters.append(rank_parameters)
        workspaces = allocate_expert_master_workspaces(route, device)
        send_workspaces.append(workspaces)
        send = prepare_expert_master_send(
            rank_gradients,
            rank_momentums,
            torch.tensor(0.0),
            False,
            route,
            out=workspaces[0],
            binding=ExpertMasterPrepareBinding(layer_count, device),
        )
        assert send.untyped_storage().data_ptr() == (
            workspaces[0].untyped_storage().data_ptr()
        )
        sends.append(send)

    # Forward all-to-all: destination receives one input split from each source.
    forward_chunks = [
        _split_flat(send, route.input_split_sizes)
        for send, route in zip(sends, routes)
    ]
    received = [
        torch.cat([forward_chunks[source][destination] for source in range(world_size)])
        for destination in range(world_size)
    ]
    logical = [
        unpack_expert_master_receive(
            received[rank],
            route.logical_target_rows,
            owned_matrix_count=route.owned_matrix_count,
            logical_rows=spec.logical_matrix_shape[0],
            logical_columns=spec.logical_matrix_shape[1],
            world_size=world_size,
            column_sharded=spec.shard_axis is PhysicalShardAxis.COLUMNS,
            out=send_workspaces[rank][0],
        )
        for rank, route in enumerate(routes)
    ]
    for rank, value in enumerate(logical):
        assert value.untyped_storage().data_ptr() == (
            send_workspaces[rank][0].untyped_storage().data_ptr()
        )

    reverse_sends = [
        pack_expert_master_reverse(
            value,
            route.logical_target_rows,
            world_size=world_size,
            column_sharded=spec.shard_axis is PhysicalShardAxis.COLUMNS,
            out=send_workspaces[rank][1],
        )
        for rank, (value, route) in enumerate(zip(logical, routes))
    ]
    for rank, value in enumerate(reverse_sends):
        assert value.untyped_storage().data_ptr() == (
            send_workspaces[rank][1].untyped_storage().data_ptr()
        )
    reverse_chunks = [
        _split_flat(value, route.output_split_sizes)
        for value, route in zip(reverse_sends, routes)
    ]
    reverse_received = [
        torch.cat([reverse_chunks[destination][source] for destination in range(world_size)])
        for source in range(world_size)
    ]

    for rank, route in enumerate(routes):
        apply_expert_master_update(
            parameters[rank],
            reverse_received[rank],
            torch.tensor(1.0),
            torch.tensor(1.0),
            torch.tensor(0.0),
            False,
            route,
            binding=ExpertMasterApplyBinding(layer_count, device),
        )
        for parameter, gradient, momentum in zip(
            parameters[rank],
            gradients[rank],
            momentums[rank],
        ):
            torch.testing.assert_close(parameter, -gradient, rtol=0, atol=0)
            torch.testing.assert_close(momentum, gradient, rtol=0, atol=0)


def test_column_route_is_lossless_for_multiple_layers() -> None:
    _simulate_round_trip(_column_spec(), layer_count=2)


def test_row_route_is_lossless_for_irregular_logical_ownership() -> None:
    _simulate_round_trip(_row_spec(), layer_count=12, explicit_ep_axis=True)


def test_ownership_classification_is_exact_for_complete_and_fragmented_rows() -> None:
    complete = classify_matrix_ownership(_row_spec())
    assert complete.kind is MatrixOwnershipKind.LOCAL_COMPLETE
    assert complete.matrix_owner_ranks == (0, 0, 1, 1, 2, 2, 3, 3)
    assert complete.complete_matrix_counts_by_rank == (2, 2, 2, 2)
    assert complete.fragmented_matrix_count == 0

    cut_w13 = classify_matrix_ownership(_fragmented_w13_row_spec())
    assert cut_w13.kind is MatrixOwnershipKind.FRAGMENTED
    assert cut_w13.fragmented_matrix_count == 2

    cut_shared = classify_matrix_ownership(_fragmented_shared_row_spec())
    assert cut_shared.kind is MatrixOwnershipKind.FRAGMENTED
    assert cut_shared.fragmented_matrix_count == 2

    column = classify_matrix_ownership(_column_spec())
    assert column.kind is MatrixOwnershipKind.FRAGMENTED
    assert column.fragmented_matrix_count == 3


@torch.no_grad()
def test_local_complete_route_matches_w13_logical_order_and_round_trips() -> None:
    device = _require_emp_device()
    spec = _row_spec()
    layer_count = 3
    for rank in range(spec.fsdp_degree):
        route = build_expert_master_route(
            spec,
            layer_count,
            rank,
            spec.fsdp_degree,
        ).to(device)
        assert isinstance(route, LocalCompleteExpertMasterRoute)
        assert route.owned_matrix_ids == (2 * rank, 2 * rank + 1)
        assert route.send_numel == route.receive_numel == 0
        assert route.transport_workspace_nbytes == 0

        gradients = [
            (
                torch.arange(256 * 128, dtype=torch.float32, device=device)
                .reshape(1, 2, 128, 128)
                .to(torch.bfloat16)
                + 32 * layer
                + rank
            )
            for layer in range(layer_count)
        ]
        momentums = [torch.zeros_like(value) for value in gradients]
        parameters = [torch.zeros_like(value) for value in gradients]
        workspace = allocate_local_expert_master_workspace(route, device)
        logical = prepare_expert_master_local(
            gradients,
            momentums,
            torch.tensor(0.0),
            False,
            route,
            out=workspace,
            binding=ExpertMasterPrepareBinding(layer_count, device),
        )
        assert logical.untyped_storage().data_ptr() == (
            workspace.untyped_storage().data_ptr()
        )

        for layer, gradient in enumerate(gradients):
            physical_w13 = gradient.select(0, 0).reshape(1, 4, 2, 32, 128)
            expected = torch.stack(
                (
                    physical_w13[:, :, 0].reshape(128, 128),
                    physical_w13[:, :, 1].reshape(128, 128),
                )
            )
            start = layer * route.local_matrix_count_per_layer
            torch.testing.assert_close(
                logical[start : start + 2],
                expected,
                rtol=0,
                atol=0,
            )

        apply_expert_master_update(
            parameters,
            logical,
            torch.tensor(1.0),
            torch.tensor(1.0),
            torch.tensor(0.0),
            False,
            route,
            binding=ExpertMasterApplyBinding(layer_count, device),
        )
        for parameter, gradient, momentum in zip(
            parameters,
            gradients,
            momentums,
            strict=True,
        ):
            torch.testing.assert_close(parameter, -gradient, rtol=0, atol=0)
            torch.testing.assert_close(momentum, gradient, rtol=0, atol=0)


def test_prewarm_uses_independent_storage_for_every_layer_and_role() -> None:
    parameters = [
        torch.nn.Parameter(
            torch.full((1, 128, 128), layer + 1, dtype=torch.bfloat16)
        )
        for layer in range(12)
    ]
    originals = [parameter.detach().clone() for parameter in parameters]

    gradients, momentums = _expert_master_prewarm_inputs(parameters)
    storage_keys = [
        (tensor.device, tensor.untyped_storage().data_ptr())
        for tensor in (*gradients, *momentums)
    ]

    assert len(set(storage_keys)) == 24
    assert all(not gradient.requires_grad for gradient in gradients)
    momentums[0].fill_(17)
    assert all(torch.count_nonzero(value) == 0 for value in momentums[1:])
    for parameter, original in zip(parameters, originals, strict=True):
        torch.testing.assert_close(parameter, original, rtol=0, atol=0)


def test_layout_rejects_an_old_compiler_abi() -> None:
    with pytest.raises(ValueError, match="unsupported expert-master layout ABI"):
        MatrixLayoutSpec(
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
            version=EXPERT_MASTER_COMPILE_ABI - 1,
        )


# TODO: Retire this historical cross-process AOT test and its worker after
# downstream references to the old test name are removed. Current process-local
# CuTeDSL prewarm/reuse coverage lives in ``expert_master_compile_cache``.
@pytest.mark.skip(
    reason="stale: expert-master prewarm no longer uses the AOTAutograd cache"
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_multi_layer_prewarm_is_correct_with_cold_and_warm_aot_cache(
    tmp_path: Path,
) -> None:
    worker = Path(__file__).with_name("_matrix_layout_cache_worker.py")
    repository = worker.parents[1]
    cache = tmp_path / "inductor-expert-master-abi4"
    environment = os.environ.copy()
    environment["TORCHINDUCTOR_CACHE_DIR"] = str(cache)
    environment["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    environment["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            (str(repository), environment.get("PYTHONPATH")),
        )
    )

    results = []
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, str(worker)],
            cwd=repository,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        results.append(json.loads(completed.stdout.strip().splitlines()[-1]))

    cold, warm = results
    assert cold["checksums"] == warm["checksums"]
    assert cold["aot_cache_misses"] > 0
    assert warm["aot_cache_hits"] > 0
    assert cold["runtime_aot_cache_delta"] == 0
    assert warm["runtime_aot_cache_delta"] == 0


def test_route_split_sizes_are_mutual_inverses() -> None:
    spec = _column_spec()
    routes = [build_expert_master_route(spec, 3, rank, 4) for rank in range(4)]
    for source in range(4):
        for destination in range(4):
            assert (
                routes[source].input_split_sizes[destination]
                == routes[destination].output_split_sizes[source]
            )


def test_workspace_capacity_covers_uneven_route_without_overallocation() -> None:
    spec = _column_spec()
    routes = [build_expert_master_route(spec, 1, rank, 4) for rank in range(4)]

    assert any(route.send_numel != route.receive_numel for route in routes)
    assert len({route.admission_workspace_nbytes for route in routes}) == 1
    for route in routes:
        workspace_a, workspace_b = allocate_expert_master_workspaces(route, "cpu")
        assert workspace_a.numel() == route.workspace_capacity_numel
        assert workspace_b.numel() == route.workspace_capacity_numel
        assert workspace_a.untyped_storage().data_ptr() != (
            workspace_b.untyped_storage().data_ptr()
        )
        assert route.transport_workspace_nbytes == (
            2 * route.workspace_capacity_numel * torch.bfloat16.itemsize
        )
        assert route.admission_workspace_nbytes == (
            2 * max(route.send_numel, route.max_logical_numel)
            + route.max_logical_numel
        ) * torch.bfloat16.itemsize


def test_unpack_and_pack_reject_aliasing_workspaces() -> None:
    spec = _column_spec(world_size=1)
    route = build_fragmented_expert_master_route(spec, 1, 0, 1)
    workspace, _ = allocate_expert_master_workspaces(route, "cpu")
    received = workspace.narrow(0, 0, route.receive_numel)

    with pytest.raises(ValueError, match="distinct storage"):
        unpack_expert_master_receive(
            received,
            route.logical_target_rows,
            owned_matrix_count=route.owned_matrix_count,
            logical_rows=spec.logical_matrix_shape[0],
            logical_columns=spec.logical_matrix_shape[1],
            world_size=1,
            column_sharded=True,
            out=workspace,
        )

    logical = workspace.view(
        route.owned_matrix_count,
        *spec.logical_matrix_shape,
    )
    with pytest.raises(ValueError, match="distinct storage"):
        pack_expert_master_reverse(
            logical,
            route.logical_target_rows,
            world_size=1,
            column_sharded=True,
            out=workspace,
        )


def test_spec_rejects_a_parameter_shard_dimension_that_disagrees_with_layout() -> None:
    with pytest.raises(ValueError, match=r"require parameter Shard\(1\)"):
        MatrixLayoutSpec(
            physical_shape=(4, 128, 128),
            shard_axis=PhysicalShardAxis.ROWS,
            fsdp_degree=2,
            fsdp_mesh_dim_name="efsdp",
            parameter_shard_dimension=3,
            regions=(
                MatrixRegionSpec(
                    MatrixRegionKind.ROW_MAJOR,
                    0,
                    512,
                    4,
                    128,
                    128,
                ),
            ),
        )


def test_mxfp8_layout_exposes_tail_padding_without_logical_rows() -> None:
    spec = MatrixLayoutSpec(
        physical_shape=(4, 128, 128),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=4,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.ROW_MAJOR,
                0,
                384,
                3,
                128,
                128,
            ),
        ),
        gather_mode="mxfp8_gather",
    )

    assert spec.useful_row_range == (0, 384)
    assert spec.padding_row_range == (384, 512)
    assert tuple(spec.local_useful_row_count(rank) for rank in range(4)) == (
        128,
        128,
        128,
        0,
    )
    assert tuple(spec.local_padding_row_count(rank) for rank in range(4)) == (
        0,
        0,
        0,
        128,
    )


def test_bf16_layout_rejects_physical_tail_padding() -> None:
    with pytest.raises(ValueError, match="must not contain padding"):
        MatrixLayoutSpec(
            physical_shape=(2, 128, 128),
            shard_axis=PhysicalShardAxis.ROWS,
            fsdp_degree=2,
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


def test_mxfp8_layout_rejects_column_sharding() -> None:
    with pytest.raises(ValueError, match="must shard slabs"):
        MatrixLayoutSpec(
            physical_shape=(1, 128, 128),
            shard_axis=PhysicalShardAxis.COLUMNS,
            fsdp_degree=2,
            fsdp_mesh_dim_name="fsdp",
            parameter_shard_dimension=3,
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
            gather_mode="mxfp8_gather",
        )


def test_mxfp8_layout_rejects_width_without_complete_scale_atoms() -> None:
    with pytest.raises(ValueError, match="complete 128-column scale atoms"):
        MatrixLayoutSpec(
            physical_shape=(1, 128, 160),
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
                    160,
                ),
            ),
            gather_mode="mxfp8_gather",
        )


def test_mxfp8_layout_rejects_partial_region_slab() -> None:
    with pytest.raises(ValueError, match="start and stop on 128-row slabs"):
        MatrixLayoutSpec(
            physical_shape=(2, 128, 128),
            shard_axis=PhysicalShardAxis.ROWS,
            fsdp_degree=2,
            fsdp_mesh_dim_name="fsdp",
            parameter_shard_dimension=1,
            regions=(
                MatrixRegionSpec(
                    MatrixRegionKind.ROW_MAJOR,
                    0,
                    96,
                    1,
                    96,
                    128,
                ),
            ),
            gather_mode="mxfp8_gather",
        )


def _assert_collective_phases_are_pairwise_compatible(
    routes: list[FragmentedExpertMasterRoute],
) -> None:
    """Prove every source input split equals its destination output split."""

    for phase_name in ("forward", "reverse"):
        phases = [
            getattr(route.collective_plan, phase_name)
            for route in routes
        ]
        for source in range(len(routes)):
            for destination in range(len(routes)):
                assert (
                    phases[source].input_split_sizes[destination]
                    == phases[destination].output_split_sizes[source]
                )


def test_idle_participation_adds_one_control_only_to_the_idle_rank() -> None:
    spec = _padded_mixed_spec(world_size=4)
    routes = [
        build_fragmented_expert_master_route(spec, 1, rank, 4)
        for rank in range(4)
    ]

    _assert_collective_phases_are_pairwise_compatible(routes)
    for rank, route in enumerate(routes):
        plan = route.collective_plan
        assert plan.idle_ranks == (3,)
        assert plan.control_sink == 3
        if rank < 3:
            assert plan.forward.input_split_sizes == route.input_split_sizes
            assert plan.forward.output_split_sizes == route.output_split_sizes
            assert plan.reverse.input_split_sizes == route.output_split_sizes
            assert plan.reverse.output_split_sizes == route.input_split_sizes
            assert route.control_workspace_nbytes == 0
        else:
            assert plan.forward.input_split_sizes == (0, 0, 0, 1)
            assert plan.forward.output_split_sizes == (0, 0, 0, 1)
            assert plan.reverse.input_split_sizes == (0, 0, 0, 1)
            assert plan.reverse.output_split_sizes == (0, 0, 0, 1)
            assert route.control_workspace_nbytes == 2 * torch.bfloat16.itemsize


def test_padding_only_source_with_logical_work_needs_no_control() -> None:
    spec = _padded_mixed_spec(world_size=4)
    routes = [
        build_fragmented_expert_master_route(spec, 2, rank, 4)
        for rank in range(4)
    ]

    _assert_collective_phases_are_pairwise_compatible(routes)
    assert routes[3].send_numel == 0
    assert routes[3].receive_numel > 0
    for route in routes:
        plan = route.collective_plan
        assert plan.idle_ranks == ()
        assert plan.control_sink is None
        assert plan.forward.input_split_sizes == route.input_split_sizes
        assert plan.forward.output_split_sizes == route.output_split_sizes
        assert plan.reverse.input_split_sizes == route.output_split_sizes
        assert plan.reverse.output_split_sizes == route.input_split_sizes
        assert route.control_workspace_nbytes == 0


def test_multiple_idle_ranks_send_only_to_one_idle_control_sink() -> None:
    spec = _padded_mixed_spec(world_size=8)
    routes = [
        build_fragmented_expert_master_route(spec, 1, rank, 8)
        for rank in range(8)
    ]

    _assert_collective_phases_are_pairwise_compatible(routes)
    expected_idle = (3, 4, 5, 6, 7)
    for rank, route in enumerate(routes):
        plan = route.collective_plan
        assert plan.idle_ranks == expected_idle
        assert plan.control_sink == 7
        if rank < 3:
            assert plan.forward.input_numel == route.send_numel
            assert plan.forward.output_numel == route.receive_numel
        else:
            assert plan.forward.input_numel == 1
            assert plan.reverse.input_numel == 1
            assert plan.forward.input_split_sizes[7] == 1
            assert plan.reverse.input_split_sizes[7] == 1
        if rank == 7:
            assert plan.forward.output_numel == len(expected_idle)
            assert plan.reverse.output_numel == len(expected_idle)
        elif rank >= 3:
            assert plan.forward.output_numel == 0
            assert plan.reverse.output_numel == 0


def test_collective_binding_reuses_controls_without_repacking_real_data() -> None:
    spec = _padded_mixed_spec(world_size=8)
    active_route = build_fragmented_expert_master_route(spec, 1, 0, 8)
    active_binding = ExpertMasterCollectiveBinding(active_route, "cpu")
    active_input = torch.empty(active_route.send_numel, dtype=torch.bfloat16)
    active_output = torch.empty(active_route.receive_numel, dtype=torch.bfloat16)
    selected_input, selected_output = active_binding.bind(
        active_route,
        active_route.collective_plan.forward,
        active_input,
        active_output,
    )
    assert selected_input is active_input
    assert selected_output is active_output
    assert active_binding.control_send is None
    assert active_binding.control_receive is None

    sink_route = build_fragmented_expert_master_route(spec, 1, 7, 8)
    sink_binding = ExpertMasterCollectiveBinding(sink_route, "cpu")
    empty_input = torch.empty(0, dtype=torch.bfloat16)
    empty_output = torch.empty(0, dtype=torch.bfloat16)
    first_input, first_output = sink_binding.bind(
        sink_route,
        sink_route.collective_plan.forward,
        empty_input,
        empty_output,
    )
    second_input, second_output = sink_binding.bind(
        sink_route,
        sink_route.collective_plan.reverse,
        empty_input,
        empty_output,
    )
    assert first_input is second_input is sink_binding.control_send
    assert first_output is second_output is sink_binding.control_receive
    assert first_input.shape == (1,)
    assert first_output.shape == (5,)
    assert torch.count_nonzero(first_input) == 0


def test_idle_collective_launch_uses_persistent_controls_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _padded_mixed_spec(world_size=4)
    route = build_fragmented_expert_master_route(spec, 1, 3, 4)
    binding = ExpertMasterCollectiveBinding(route, "cpu")
    real_input = torch.empty(0, dtype=torch.bfloat16)
    real_output = torch.empty(0, dtype=torch.bfloat16)
    observed: dict[str, object] = {}

    class _Work:
        waited = False

        def wait(self) -> None:
            self.waited = True

    work = _Work()

    def _fake_all_to_all_single(
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
        group: object,
        async_op: bool,
    ) -> _Work:
        observed.update(
            output=output,
            input=input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
            async_op=async_op,
        )
        return work

    monkeypatch.setattr(
        torch.distributed,
        "all_to_all_single",
        _fake_all_to_all_single,
    )
    process_group = object()
    operation = _all_to_all_single_with_route_participation(
        real_output,
        real_input,
        route=route,
        phase=route.collective_plan.forward,
        binding=binding,
        process_group=process_group,  # type: ignore[arg-type]
    )

    assert next(operation) is None
    with pytest.raises(StopIteration):
        next(operation)
    assert observed["input"] is binding.control_send
    assert observed["output"] is binding.control_receive
    assert observed["input_split_sizes"] == [0, 0, 0, 1]
    assert observed["output_split_sizes"] == [0, 0, 0, 1]
    assert observed["group"] is process_group
    assert observed["async_op"] is True
    assert work.waited
