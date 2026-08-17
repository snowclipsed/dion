"""Provider factories for expert-master preparation benchmarks."""

from .current import make_current_candidate
from .torch_reference import make_torch_reference_candidate

__all__ = ["make_current_candidate", "make_torch_reference_candidate"]
