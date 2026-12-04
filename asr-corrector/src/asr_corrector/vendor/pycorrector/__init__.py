"""Minimal import shim for the vendored ProperCorrector component.

The upstream package exports many optional model backends; this project loads
only ``ProperCorrector`` through ``proper_adapter``.
"""
from .proper_corrector import ProperCorrector

__all__ = ["ProperCorrector"]
