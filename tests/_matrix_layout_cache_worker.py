"""One-process worker for the expert-master cold/warm cache regression."""

from __future__ import annotations

import json

import torch
from torch._dynamo.utils import counters

from dion import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    Muon,
    PhysicalShardAxis,
)


def _identity_update(value: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    del epsilon
    return value


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("the cache worker requires CUDA")

    layer_count = 12
    lr = 0.125
    momentum = 0.5
    spec = MatrixLayoutSpec(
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
    parameters = [
        torch.nn.Parameter(
            torch.full(
                spec.physical_shape,
                layer + 1,
                dtype=torch.bfloat16,
                device="cuda",
            )
        )
        for layer in range(layer_count)
    ]
    originals = [parameter.detach().clone() for parameter in parameters]

    optimizer = Muon(
        [{"params": parameters, "matrix_layout_spec": spec}],
        lr=lr,
        mu=momentum,
        weight_decay=0.0,
        nesterov=True,
        adjust_lr=None,
        newton_schulz_func=_identity_update,
        use_polar_express=False,
    )

    # Prewarm is compilation-only: it must neither initialize persistent
    # optimizer state nor alter a real master parameter.
    assert len(optimizer.state) == 0
    for parameter, original in zip(parameters, originals, strict=True):
        torch.testing.assert_close(parameter, original, rtol=0, atol=0)

    gradients = [
        torch.full_like(parameter, (layer + 1) / 16)
        for layer, parameter in enumerate(parameters)
    ]
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient

    cache_activity_before_step = sum(
        counters["aot_autograd"][name]
        for name in ("autograd_cache_hit", "autograd_cache_miss")
    )
    optimizer.step()
    torch.cuda.synchronize()
    cache_activity_after_step = sum(
        counters["aot_autograd"][name]
        for name in ("autograd_cache_hit", "autograd_cache_miss")
    )
    assert cache_activity_after_step == cache_activity_before_step

    checksums: list[float] = []
    for parameter, original, gradient in zip(
        parameters,
        originals,
        gradients,
        strict=True,
    ):
        expected_momentum = gradient
        expected_update = expected_momentum * momentum + gradient
        expected_parameter = original - lr * expected_update
        torch.testing.assert_close(
            optimizer.state[parameter]["momentum"],
            expected_momentum,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            parameter,
            expected_parameter,
            rtol=0,
            atol=0,
        )
        checksums.append(float(parameter.detach().float().sum().cpu()))

    print(
        json.dumps(
            {
                "checksums": checksums,
                "aot_cache_hits": counters["aot_autograd"][
                    "autograd_cache_hit"
                ],
                "aot_cache_misses": counters["aot_autograd"][
                    "autograd_cache_miss"
                ],
                "runtime_aot_cache_delta": (
                    cache_activity_after_step - cache_activity_before_step
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
