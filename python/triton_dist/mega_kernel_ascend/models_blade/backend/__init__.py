# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Backend StageGraphIR emitter and model-agnostic GraphIRRuntime."""
from .emitter import BladeIREmitter
from .runner import GraphIRRuntime

__all__ = ["BladeIREmitter", "GraphIRRuntime"]
