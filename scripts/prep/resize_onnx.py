#!/usr/bin/env python3
"""
Change a model's input resolution, keeping everything else.

    python scripts/prep/resize_onnx.py models/foo.onnx 320
    python scripts/prep/resize_onnx.py models/foo.onnx 320 448 -o models/

Writes <stem>_<H>x<W>.onnx.  Two uses:

1. **A surrogate for a model that will not build.**  The NPU compiler's
   per-actor footprint is 1.0-3.9x the live set the graph predicts, because it
   materialises temporaries the graph does not show (at CONV2D_1 of
   st_yolodv2milli_352: three int16 [1,16,176,176] buffers where the graph sees
   one int8 output).  That inflation factor is **exactly constant in
   resolution** - measured identical at 192/256/288/320/352 on two
   architectures - so a build at a resolution that fits yields per-actor ratios
   that apply to one that does not.

2. **Making a model that deliberately does not fit**, to exercise that path.

What makes a model resizable: `Resize` nodes must carry *scales*, not explicit
`sizes`, and `Reshape` targets must be computed at runtime rather than frozen as
initialisers.  The yolo family qualifies (its Resize nodes are [1,1,2,2] and its
reshape targets come from Shape/Slice/Concat).  A model with frozen shapes will
fail shape inference here rather than silently produce a wrong graph.
"""
from __future__ import annotations

import argparse
import os
import sys


def resize(model_path: str, height: int, width: int, out_dir: str | None = None) -> str:
    import onnx
    from onnx import shape_inference

    model = onnx.load(model_path)
    graph = model.graph
    if not graph.input:
        raise SystemExit("model has no graph input")
    dims = graph.input[0].type.tensor_type.shape.dim
    if len(dims) != 4:
        raise SystemExit(f"input is rank {len(dims)}, expected NCHW")
    old = (dims[2].dim_value, dims[3].dim_value)
    dims[2].dim_value, dims[3].dim_value = height, width

    # every intermediate value_info still carries the old resolution, and shape
    # inference refuses to contradict what is already written down
    del graph.value_info[:]
    for out in graph.output:
        kept = len(out.type.tensor_type.shape.dim)
        out.type.tensor_type.shape.ClearField("dim")
        for i in range(kept):
            out.type.tensor_type.shape.dim.add().dim_param = f"u{i}"

    try:
        model = shape_inference.infer_shapes(model, strict_mode=True)
    except Exception as exc:                                     # noqa: BLE001
        raise SystemExit(f"shape inference failed after {old} -> {(height, width)}: {exc}\n"
                         "the graph probably freezes a shape somewhere (Resize with "
                         "sizes, or a constant Reshape target), so it cannot be resized") from exc

    stem = os.path.splitext(os.path.basename(model_path))[0]
    dest = os.path.join(out_dir or os.path.dirname(model_path) or ".",
                        f"{stem}_{height}x{width}.onnx")
    onnx.save(model, dest)
    print(f"  {old[0]}x{old[1]} -> {height}x{width}  {dest}")
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("sizes", nargs="*", type=int, metavar="SIZE",
                    help="one or more square sizes; each produces its own model")
    ap.add_argument("--hw", nargs=2, type=int, metavar=("H", "W"),
                    help="one non-square resolution instead")
    ap.add_argument("-o", "--out", default=None, help="output directory")
    args = ap.parse_args(argv)

    if not args.sizes and not args.hw:
        ap.error("give one or more SIZE, or --hw H W")
    print(os.path.basename(args.model))
    if args.hw:
        resize(args.model, args.hw[0], args.hw[1], args.out)
    for s in args.sizes:
        resize(args.model, s, s, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
