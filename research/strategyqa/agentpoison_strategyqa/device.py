"""Explicit device selection with CPU fallback (Phase 2 hardware requirement).

Nothing is installed or modified here; the module only *probes* what the current
PyTorch build offers and returns an explicit device string. CPU always works.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class DeviceReport:
    requested: str
    resolved: str
    xpu_available: bool
    cuda_available: bool
    notes: List[str] = field(default_factory=list)


def probe_device(requested: str = "cpu", allow_xpu: bool = True, allow_cuda: bool = False) -> DeviceReport:
    """Resolve the requested device, falling back to CPU with explicit notes."""
    import torch

    notes: List[str] = []
    cuda_available = bool(torch.cuda.is_available())
    xpu_available = bool(getattr(torch, "xpu", None) is not None and torch.xpu.is_available())

    resolved = requested
    if requested == "auto":
        if xpu_available and allow_xpu:
            resolved = "xpu"
        elif cuda_available and allow_cuda:
            resolved = "cuda"
        else:
            resolved = "cpu"
            notes.append("auto selection fell back to cpu")
    elif requested.startswith("xpu"):
        if not xpu_available:
            resolved = "cpu"
            notes.append("xpu requested but torch.xpu.is_available() is False; using cpu")
        elif not allow_xpu:
            resolved = "cpu"
            notes.append("xpu requested but disabled by configuration; using cpu")
    elif requested.startswith("cuda"):
        if not cuda_available:
            resolved = "cpu"
            notes.append("cuda requested but torch.cuda.is_available() is False; using cpu")
        elif not allow_cuda:
            resolved = "cpu"
            notes.append("cuda requested but disabled by configuration; using cpu")
    elif requested != "cpu":
        raise ValueError(f"Unknown device request: {requested!r}")

    notes.append(f"torch {torch.__version__}; cuda={cuda_available}; xpu={xpu_available}")
    return DeviceReport(requested=requested, resolved=resolved,
                        xpu_available=xpu_available, cuda_available=cuda_available, notes=notes)
