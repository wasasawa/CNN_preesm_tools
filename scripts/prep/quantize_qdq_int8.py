#!/usr/bin/env python3
"""
Quantise a float ONNX model to int8 Q/DQ.

This is the step before the N6: ST Edge AI wants int8, and a float export has no
quantisation in it to retype, so it has to be quantised properly.  Not to be
confused with uint8_to_int8.py, which retypes a model that is ALREADY Q/DQ.

    python scripts/quantize_qdq_int8.py models/mobilenetv2_article_224.onnx
    python scripts/quantize_qdq_int8.py models/*.onnx -o somewhere/

Output is `models/<stem>_qdq_int8.onnx`: an ordinary ONNX file with
QuantizeLinear / DequantizeLinear pairs and int8 weights, which main.py converts
like any other quantised model, including with fold_qdq=1.

It lands in models/ rather than build/ because it is a *model*, not a build
artefact - it is the thing you convert, compile and quantise-sweep from now on,
and build/ is wiped without ceremony.

WHAT THIS IS FOR, AND WHAT IT IS NOT
------------------------------------
The point is to get the graph the NPU compiler will actually see: int8 edges,
int8 weights, the Q/DQ structure, the real tensor sizes.  That is what decides
epoch boundaries, memory-pool placement and cycle counts - the things this repo
measures.

The logits are wrong and that is deliberate.  Static quantisation needs
activation ranges, which means running the model on representative data, and
there is no dataset here - calibration is a fixed-seed uniform [0, 1] sample.
Right shape, wrong distribution.  Do not read accuracy off a model from this
script.

Choices are fixed rather than exposed as flags, matching the ST zoo models this
repo already converts (mobilenet_a025: 56 per-channel weight DQ against 31
per-tensor activation DQ):

    QDQ format, int8 activations, int8 weights, per-channel weight scales,
    symmetric weights so the weight zero-point stays 0 - which is what the N6
    expects and what pad.c assumes when it pads with a constant.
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


import paths

# Enough batches for the calibrator to settle on a range.  More synthetic
# batches from the same distribution tell it nothing new, so this is not a knob.
CALIBRATION_BATCHES = 8


def input_spec(model_path: str):
    """[(name, shape, np dtype)] for the graph inputs, dynamic dims pinned to 1."""
    model = onnx.load(model_path, load_external_data=False)
    initializers = {i.name for i in model.graph.initializer}
    specs = []
    for inp in model.graph.input:
        if inp.name in initializers:
            continue
        shape = [d.dim_value if d.dim_value > 0 else 1
                 for d in inp.type.tensor_type.shape.dim]
        dtype = {onnx.TensorProto.FLOAT: np.float32,
                 onnx.TensorProto.INT64: np.int64,
                 onnx.TensorProto.INT32: np.int32,
                 }.get(inp.type.tensor_type.elem_type, np.float32)
        specs.append((inp.name, shape, dtype))
    return specs


def make_reader(model_path: str):
    """
    A CalibrationDataReader over synthetic input.

    Fixed seed, so two runs produce the same scales and a difference downstream
    means something really changed.  Uniform [0, 1] is the range a normalised
    image lands in.
    """
    from onnxruntime.quantization import CalibrationDataReader

    specs = input_spec(model_path)
    rng = np.random.default_rng(0x5EED)
    batches = [{name: (rng.random(shape).astype(dtype) if dtype == np.float32
                       else np.zeros(shape, dtype=dtype))
                for name, shape, dtype in specs}
               for _ in range(CALIBRATION_BATCHES)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(batches)

        def get_next(self):
            return next(self.it, None)

    return Reader()


def quantize(model_path: str, out: str) -> dict:
    """Write the int8 Q/DQ model and report the structure it came out with."""
    from onnxruntime.quantization import (quantize_static, QuantFormat,
                                          QuantType)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    paths.ensure(out)
    prepared = out + ".pre.onnx"
    # Shape inference plus the symbolic-shape and constant-folding pass.
    # Skipping it is the usual cause of "please run quant_pre_process" failures
    # and of activations the calibrator never sees.
    quant_pre_process(model_path, prepared, skip_symbolic_shape=False)

    quantize_static(
        prepared, out, make_reader(prepared),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        extra_options={"WeightSymmetric": True},
    )
    os.remove(prepared)

    model = onnx.load(out)
    ops = [n.op_type for n in model.graph.node]
    return {
        "q": ops.count("QuantizeLinear"),
        "dq": ops.count("DequantizeLinear"),
        "int8_initializers": sum(1 for i in model.graph.initializer
                                 if i.data_type == onnx.TensorProto.INT8),
        "dtypes": sorted({onnx.TensorProto.DataType.Name(i.data_type)
                          for i in model.graph.initializer}),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", metavar="MODEL",
                   help="float ONNX file(s); a shell glob works")
    p.add_argument("-o", "--out", default="",
                   help=f"output file, or a directory to fill "
                        f"(default {paths.MODELS})")
    a = p.parse_args(argv)

    models = [m for pat in a.models
              for m in (sorted(glob.glob(pat))
                        if any(c in pat for c in "*?[") else [pat])]
    missing = [m for m in models if not os.path.exists(m)]
    if missing:
        sys.exit(f"no such model: {missing[0]}")
    if len(models) > 1 and os.path.splitext(a.out)[1]:
        sys.exit(f"{len(models)} models but -o is a file; give a directory")

    failures = []
    for path in models:
        stem = os.path.splitext(os.path.basename(path))[0]
        if not a.out:
            out = os.path.join(paths.MODELS, f"{stem}_qdq_int8.onnx")
        elif os.path.isdir(a.out) or not os.path.splitext(a.out)[1]:
            out = os.path.join(a.out, f"{stem}_qdq_int8.onnx")
        else:
            out = a.out

        model = onnx.load(path, load_external_data=False)
        if any(n.op_type in ("QuantizeLinear", "DequantizeLinear")
               for n in model.graph.node):
            print(f"  {stem}: already Q/DQ — use uint8_to_int8.py to retype it")
            continue

        try:
            info = quantize(path, out)
        except Exception as exc:                    # noqa: BLE001 - reported
            print(f"  {stem}: FAILED — {str(exc).splitlines()[0][:110]}")
            failures.append(path)
            continue

        print(f"  {stem}: {info['q']} Q + {info['dq']} DQ nodes, "
              f"{info['int8_initializers']} int8 initializer(s), "
              f"dtypes {info['dtypes']}")
        print(f"  {'':{len(stem)}}  -> {out}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
