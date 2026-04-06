"""Export a PyTorch or YOLO model to TorchScript / ONNX.

Usage:
    # YOLO model (auto-detected when --arch is omitted)
    python export_model.py models/bounding_box_v1.pt
    python export_model.py models/bounding_box_v1.pt --format onnx

    # Custom model from a state_dict checkpoint
    python export_model.py models/mobilenet_v3_small_head_model_weights_10_epochs.pt \
        --arch mobilenet_v3_small --num-outputs 4

    # Custom model to ONNX
    python export_model.py models/weights.pt \
        --arch mobilenet_v3_small --num-outputs 4 --format onnx \
        --input-shape 1,3,224,224
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn


_ARCH_BUILDERS = {
    "mobilenet_v3_small": "torchvision.models.mobilenet_v3_small",
    "mobilenet_v3_large": "torchvision.models.mobilenet_v3_large",
    "resnet18": "torchvision.models.resnet18",
    "resnet50": "torchvision.models.resnet50",
}


def _build_model(arch: str, num_outputs: Optional[int] = None) -> nn.Module:
    """Instantiate a torchvision architecture and optionally replace its head."""
    import torchvision.models as tvm

    builder = getattr(tvm, arch, None)
    if builder is None:
        raise ValueError(
            f"Unknown architecture '{arch}'. "
            f"Available: {list(_ARCH_BUILDERS.keys())}"
        )

    model = builder()

    if num_outputs is not None:
        if hasattr(model, "classifier"):
            in_feat = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_feat, num_outputs)
        elif hasattr(model, "fc"):
            in_feat = model.fc.in_features
            model.fc = nn.Linear(in_feat, num_outputs)
        else:
            raise ValueError(
                f"Cannot auto-replace head for '{arch}'; "
                "pass a ready model to export_torch() instead."
            )

    return model


def export_torch(
    model: nn.Module,
    output_path: str,
    fmt: str = "torchscript",
    input_shape: Sequence[int] = (1, 3, 224, 224),
) -> Path:
    """Export any ``nn.Module`` to TorchScript or ONNX.

    Parameters
    ----------
    model : nn.Module
        A fully constructed, weights-loaded model.
    output_path : str
        Destination path (suffix is replaced to match *fmt*).
    fmt : str
        ``"torchscript"`` or ``"onnx"``.
    input_shape : tuple[int, ...]
        Shape of the dummy input tensor used for tracing.
    """
    model.eval()
    dummy = torch.randn(*input_shape)
    out = Path(output_path)

    if fmt == "torchscript":
        out = out.with_suffix(".torchscript")
        traced = torch.jit.trace(model, dummy)
        traced.save(str(out))

    elif fmt == "onnx":
        out = out.with_suffix(".onnx")
        torch.onnx.export(
            model,
            dummy,
            str(out),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )

    else:
        raise ValueError(f"Unsupported format '{fmt}'. Use 'torchscript' or 'onnx'.")

    print(f"Exported to: {out}")
    return out


def export_yolo(input_path: str, fmt: str = "torchscript") -> Path:
    """Export a YOLO checkpoint using the ultralytics API."""
    from ultralytics import YOLO

    model = YOLO(input_path)
    print(f"Loaded YOLO model  task={model.task}  classes={model.names}")
    out = model.export(format=fmt)
    print(f"Exported to: {out}")
    return Path(out)


def export(
    input_path: str,
    fmt: str = "torchscript",
    *,
    model: Optional[nn.Module] = None,
    arch: Optional[str] = None,
    num_outputs: Optional[int] = None,
    input_shape: Sequence[int] = (1, 3, 224, 224),
) -> Path:
    """High-level export that dispatches to YOLO or plain-PyTorch paths.

    Supply *model* (an ``nn.Module``) **or** *arch* (+ optional *num_outputs*)
    to export a custom PyTorch model.  When neither is given the checkpoint is
    loaded as a YOLO model via ultralytics.
    """
    if model is not None or arch is not None:
        if model is None:
            model = _build_model(arch, num_outputs)
            state = torch.load(input_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            print(f"Loaded {arch} weights from {input_path}")

        return export_torch(model, input_path, fmt, input_shape)

    return export_yolo(input_path, fmt)


def _parse_shape(s: str) -> tuple:
    return tuple(int(x) for x in s.split(","))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="Path to a .pt weights file")
    parser.add_argument(
        "--format", default="torchscript",
        choices=["torchscript", "onnx"],
        help="Export format (default: torchscript)",
    )
    parser.add_argument(
        "--arch", default=None,
        choices=list(_ARCH_BUILDERS.keys()),
        help="Torchvision architecture name (omit for YOLO models)",
    )
    parser.add_argument(
        "--num-outputs", type=int, default=None,
        help="Replace the final linear layer with this many outputs",
    )
    parser.add_argument(
        "--input-shape", type=_parse_shape, default="1,3,224,224",
        help="Comma-separated input tensor shape for tracing (default: 1,3,224,224)",
    )
    args = parser.parse_args()

    export(
        args.input,
        args.format,
        arch=args.arch,
        num_outputs=args.num_outputs,
        input_shape=args.input_shape,
    )
