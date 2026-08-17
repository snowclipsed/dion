"""Frozen historical providers; never imported by production Dion."""

from .dion_compiled_v4 import make_dion_compiled_v4_candidate

__all__ = ["make_dion_compiled_v4_candidate"]
