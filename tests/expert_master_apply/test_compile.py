"""Compilation-contract tests for EMA1."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from dion.kernels.expert_master_apply.compile import (
    DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
    ExpertMasterApplyConfig,
    get_compiled_expert_master_apply,
)

from .helpers import require_sm100


@pytest.mark.parametrize(
    "config",
    (
        ExpertMasterApplyConfig(
            threads_per_cta=32,
            packets_per_thread=1,
            vectors_per_work_tile=32,
            resident_ctas_per_sm=1,
        ),
        DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
        ExpertMasterApplyConfig(
            threads_per_cta=1024,
            packets_per_thread=8,
            vectors_per_work_tile=4096,
            resident_ctas_per_sm=1,
        ),
    ),
    ids=("lower-resource", "default", "upper-resource"),
)
@pytest.mark.parametrize("cautious_wd", (False, True), ids=("plain", "cautious"))
def test_c1_resource_boundary_configurations_compile(
    config: ExpertMasterApplyConfig,
    cautious_wd: bool,
) -> None:
    compiled = get_compiled_expert_master_apply(
        config=config,
        cautious_wd=cautious_wd,
        device=require_sm100(),
    )
    assert callable(compiled)


@pytest.mark.parametrize(
    "config",
    (
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, implementation_version=0),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, parameter_dtype="float16"),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, update_dtype="float16"),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, atom_rows=16),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, vector_elements=4),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, threads_per_cta=33),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, packets_per_thread=0),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, resident_ctas_per_sm=0),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, parameter_alignment_bytes=8),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, update_alignment_bytes=8),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, cluster_shape=(2, 1, 1)),
        replace(DEFAULT_EXPERT_MASTER_APPLY_CONFIG, compiler_options=""),
    ),
)
def test_c2_invalid_configurations_are_rejected(
    config: ExpertMasterApplyConfig,
) -> None:
    with pytest.raises(ValueError):
        config.validate()


def test_c3_import_is_lazy_and_does_not_initialize_cuda() -> None:
    repository = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(repository), environment.get("PYTHONPATH")))
    )
    program = """
import sys
import torch
import dion.kernels.expert_master_apply
assert not torch.cuda.is_initialized()
assert 'cutlass' not in sys.modules
assert 'cutlass.cute' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", program],
        cwd=repository,
        env=environment,
        check=True,
        timeout=30,
    )
