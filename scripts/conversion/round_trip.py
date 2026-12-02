"""
Round-trip correctness check for the ONNX -> IR -> ONNX pipeline.

  FULL : IRGraph exported back to one ONNX file == original model

Usage:
    python run.py verify <model.onnx>          (or conversion/round_trip.py)

Cutting the graph is PREESM's job now, so the SPLIT check that used to live
here is gone along with graph_splitter.py.  To verify a split, run the stages
PREESM produced back through stages_to_onnx.py and compare that output.

Needs onnxruntime.  Nothing is written outside <tmp_dir> (default ../round_trip_out).
"""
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
import io
import os
import sys
import contextlib

import numpy as np

from converter import (parse_onnx_model, infer_tensor_shapes,
                       create_weights_file_sectioned, fill_IRGraph)
from onnx_exporter import export_onnx
import paths

TMP_DIR = paths.ROUND_TRIP
ATOL    = 1e-5


def _quiet(fn, *args, **kwargs):
    """Run fn with its (very chatty) stdout captured."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def build_graph(model_path, tmp_dir, name="rt", skeleton=False):
    """Parse + convert a model.  Returns (graph, weights_path, offset_map).

    `skeleton` carries an ONNX op with no OpType as a GENERIC actor instead of
    dropping it, which is the only way a model containing one can round-trip at
    all — a dropped node cannot come back.
    """
    weights = os.path.join(tmp_dir, "weights.bin")

    def _build():
        model_data = parse_onnx_model(model_path)
        shapes = infer_tensor_shapes(model_data["model"], model_data["initializers"])
        offset_map = create_weights_file_sectioned(model_data["initializers"], weights)
        graph = fill_IRGraph(model_data, shapes, offset_map, False, name,
                             skeleton=skeleton)
        return graph, offset_map

    (graph, offset_map), _log = _quiet(_build)
    return graph, weights, offset_map


def reference_run(session, x):
    """{output_name: value} for one input tensor."""
    inp = session.get_inputs()[0]
    return {o.name: v for o, v in zip(session.get_outputs(),
                                      session.run(None, {inp.name: x}))}


def compare(ref: dict, got: dict, label: str) -> bool:
    """Compare by NAME — a subgraph may expose extra outputs in another order."""
    missing = [n for n in ref if n not in got]
    if missing:
        print(f"  [FAIL] {label}: outputs missing from result: {missing}")
        return False

    ok = True
    worst = 0.0
    for name, r in ref.items():
        g = got[name]
        if r.shape != g.shape:
            print(f"  [FAIL] {label}: '{name}' shape {g.shape} != {r.shape}")
            ok = False
            continue
        diff = float(np.max(np.abs(r.astype(np.float64) - g.astype(np.float64))))
        worst = max(worst, diff)
        if not np.allclose(r, g, atol=ATOL):
            ok = False
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}  max_diff={worst:.2e}")
    return ok


def check_full(model_path, tmp_dir, x, ref, ort):
    """Export the whole graph back to ONNX and compare against the original.

    Built in skeleton mode: it is inert for the export (which never reads
    graph_desc) and it is the only way a model containing an op with no OpType
    can be checked at all — a dropped node cannot come back.
    """
    graph, weights, offset_map = build_graph(model_path, tmp_dir, "rt_full", skeleton=True)
    out_path = os.path.join(tmp_dir, "full.onnx")
    _, _log = _quiet(export_onnx, graph, weights, offset_map, out_path)

    try:
        sess = ort.InferenceSession(out_path)
    except Exception as e:
        print(f"  [FAIL] full round trip: exported model will not load — {str(e)[:160]}")
        return False
    return compare(ref, reference_run(sess, x), "full round trip")


def main(model_path, tmp_dir=TMP_DIR):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[ABORT] onnxruntime is not installed — cannot verify anything")
        return 1
    ort.set_default_logger_severity(3)

    os.makedirs(tmp_dir, exist_ok=True)

    sess_orig = ort.InferenceSession(model_path)
    inp = sess_orig.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    x = np.random.randn(*shape).astype(np.float32)
    ref = reference_run(sess_orig, x)

    print(f"\nmodel : {model_path}")
    print(f"input : {inp.name} {shape}")
    print(f"outputs: {list(ref)}\n")

    results = [check_full(model_path, tmp_dir, x, ref, ort)]

    passed = sum(1 for r in results if r)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(sys.argv[1]))
