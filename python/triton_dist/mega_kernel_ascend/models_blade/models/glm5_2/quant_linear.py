"""Quantized projection compatibility module."""
from .linear import LmHead, MxFp8Linear, QuantLinear

__all__ = ["LmHead", "MxFp8Linear", "QuantLinear"]
