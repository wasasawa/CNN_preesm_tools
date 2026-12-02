#!/usr/bin/env python3
"""
Retype a uint8-quantised ONNX model to int8.

ST Edge AI rejects uint8 QDQ models, but the two encodings describe the same
numbers: a quantised value means `(q - zero_point) * scale` in both, so shifting
q and zero_point by the same -128 leaves every real value untouched.

    q_i8  = q_u8  - 128
    zp_i8 = zp_u8 - 128
    (q_i8 - zp_i8) == (q_u8 - zp_u8)

So this is **exact**, not an approximation: the arithmetic is unchanged, only
the storage type moves.  Nothing needs verifying.

    python scripts/uint8_to_int8.py models/foo.onnx
    python scripts/uint8_to_int8.py models/*.onnx -o models/

What it touches
    * every uint8 initializer, whether it holds weights or a zero-point
    * QuantizeLinear nodes with no explicit zero-point, which ONNX defines as
      uint8 zero - they get an int8 zero instead, or the node keeps emitting
      uint8 and the graph stays mixed
    * declared tensor types (graph I/O and value_info) that say uint8

Untouched: scales, the graph's float boundary, and anything already int8.
"""
from __future__ import annotations

# --- import bootstrap -------------------------------------------------------
# The modules here are grouped into folders but still import each other flatly
# ("import structure", not "from conversion import structure"), so scripts/ and
# every package folder go on sys.path before any of our imports run.  Doing it
# here rather than in each library means only the entry points carry it: by the
# time a library is imported, the path is already set.
import os as _os, sys as _sys
_S = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_S] + [e.path for e in _os.scandir(_S)
                        if e.is_dir() and e.name[0] not in "._"]
# ----------------------------------------------------------------------------

import argparse
import glob
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SHIFT = 128           # the whole conversion, in one number


def retype_initializers(graph) -> int:
    """uint8 -> int8 on every initializer, shifting the stored values."""
    changed = 0
    for old in list(graph.initializer):
        if old.data_type != TensorProto.UINT8:
            continue
        values = numpy_helper.to_array(old).astype(np.int16) - SHIFT
        new = numpy_helper.from_array(values.astype(np.int8), old.name)
        old.CopyFrom(new)
        changed += 1
    return changed


def explicit_zero_points(graph) -> int:
    """
    Give every QuantizeLinear an int8 zero-point.

    ONNX defines the omitted zero-point as *uint8* zero, so a Q node without one
    keeps producing uint8 however the rest of the graph is retyped - a mixed
    graph that ST Edge AI rejects for the same reason as the original.
    """
    existing = {i.name for i in graph.initializer}
    added = 0
    for node in graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) >= 3:
            continue
        name = f"{node.output[0]}_zero_point_int8"
        if name not in existing:
            graph.initializer.append(
                numpy_helper.from_array(np.zeros((), dtype=np.int8), name))
            existing.add(name)
        node.input.append(name)
        added += 1
    return added


def retype_declarations(graph) -> int:
    """Any declared uint8 tensor - graph I/O or value_info - becomes int8."""
    changed = 0
    for info in list(graph.input) + list(graph.output) + list(graph.value_info):
        tensor = info.type.tensor_type
        if tensor.elem_type == TensorProto.UINT8:
            tensor.elem_type = TensorProto.INT8
            changed += 1
    return changed


def convert(model):
    """The retyped model plus a note of what moved."""
    graph = model.graph
    counts = {
        "initializers": retype_initializers(graph),
        "zero_points_added": explicit_zero_points(graph),
        "declarations": retype_declarations(graph),
    }
    return model, counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", metavar="MODEL",
                        help="ONNX file(s); a shell glob works")
    parser.add_argument("-o", "--out", default="",
                        help="output file, or a directory to fill "
                             "(default: <model>_int8.onnx beside the input)")
    args = parser.parse_args(argv)

    models = [m for pattern in args.models
              for m in (sorted(glob.glob(pattern))
                        if any(c in pattern for c in "*?[") else [pattern])]
    missing = [m for m in models if not os.path.exists(m)]
    if missing:
        sys.exit(f"no such model: {missing[0]}")
    if len(models) > 1 and os.path.splitext(args.out)[1]:
        sys.exit(f"{len(models)} models but -o is a file; give a directory")

    failures = []
    for path in models:
        stem = os.path.splitext(os.path.basename(path))[0]
        if not args.out:
            out = os.path.join(os.path.dirname(path), f"{stem}_int8.onnx")
        elif os.path.isdir(args.out) or not os.path.splitext(args.out)[1]:
            os.makedirs(args.out, exist_ok=True)
            out = os.path.join(args.out, f"{stem}_int8.onnx")
        else:
            out = args.out

        model, counts = convert(onnx.load(path))
        if not any(counts.values()):
            print(f"  {stem}: nothing uint8 to convert")
            continue

        onnx.save(model, out)
        note = (", ".join(f"{k.replace('_', ' ')} {v}"
                          for k, v in counts.items() if v))
        print(f"  {stem}: {note}")
        try:
            onnx.checker.check_model(out, full_check=True)
            status = "checker ok"
        except Exception as exc:                  # noqa: BLE001 - reported
            status = f"checker: {str(exc).splitlines()[0][:70]}"
            failures.append(path)
        print(f"  {'':{len(stem)}}  {status}")
        print(f"  {'':{len(stem)}}  -> {out}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
