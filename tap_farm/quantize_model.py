"""Quantize bounding_box_v1.pt (YOLO) and export as a TorchScript file.

Usage:
    python quantize_model.py
"""

import torch
from pathlib import Path
from ultralytics import YOLO

INPUT = Path("models/bounding_box_v1.pt")
OUTPUT = Path("models/bounding_box_v1_quant.torchscript")
IMG_SIZE = 640


def quantize_and_export():
    yolo = YOLO(str(INPUT))
    model = yolo.model.eval().float()

    # Switch Detect head to export-friendly forward (no grid caching / NMS)
    for m in model.modules():
        if hasattr(m, "export"):
            m.export = True
        if hasattr(m, "format"):
            m.format = "torchscript"

    quantized = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )

    example = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        # Warmup pass so the Detect head builds its anchor grids once;
        # without this, trace's validation re-run sees a different graph.
        quantized(example)
        traced = torch.jit.trace(quantized, example, strict=False)

    traced.save(str(OUTPUT))

    orig_mb = INPUT.stat().st_size / 1e6
    quant_mb = OUTPUT.stat().st_size / 1e6
    reduction = (1 - quant_mb / orig_mb) * 100
    print(f"Original : {orig_mb:.2f} MB  ({INPUT})")
    print(f"Quantized: {quant_mb:.2f} MB  ({OUTPUT})")
    print(f"Reduction: {reduction:.1f}%")


if __name__ == "__main__":
    quantize_and_export()
