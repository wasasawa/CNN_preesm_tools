"""
ONNX -> PiSDF converter : command line entry point.

    model.onnx
       |  parse_onnx_model()               parser.py    nodes, attributes, initializers, I/O
       |  infer_tensor_shapes()            parser.py    shapes for every tensor
       |  create_weights_file_sectioned()  parser.py    weights.bin, grouped by dtype
       |  fill_IRGraph()                   converter.py the IR: actors, ports, FIFOs, params
       v
    IRGraph --+-- generate_model_actors()  model_codegen.py  generated/{include,src}/<name>_actors.*
              +-- write_xml()              converter.py      build/pi/<name>.pi        (top level)
              +-- generate_all_pi_files()  pi_generator.py   sources/pi/<op>.pi        (hierarchical)

See ../DOC/summary.md for what each operator becomes in the .pi, how FIFOs are derived
and named, and the full list of conversion semantics.

Usage
    python run.py convert <model.onnx> [hierarchical] [generated_kernels] [out.pi] [weights.bin] [key=value ...]
    python conversion/main.py <model.onnx> ...        (equivalent)

Options (key=value, anywhere on the line)
    qdq_seam=0|1               move Q/DQ pairs across the cut   (default 1)
    skeleton=0|1               emit <model>_ops.h/.cpp (empty prototypes) instead
                               of pointing at handwritten kernels, and keep an
                               unknown ONNX op as a GENERIC actor instead of
                               dropping it.  Default: on with fold_qdq.
    quantize=1                 quantise a FLOAT model to int8 Q/DQ first, into
                               models/, and convert that.  Use
                               with fold_qdq=1 for the whole float -> folded int8
                               chain in one run.  Calibration is synthetic, so
                               the structure, dtypes and rates are right and the
                               logits are not - which is what this repo needs.
                               Aliases: quant, quantise.
    convert_qdq=1              retype a uint8 Q/DQ model to int8 first, into
                               models/, and convert that.  ST
                               Edge AI rejects uint8.  Already-int8 models pass
                               through untouched.  Aliases: to_int8,
                               convert_int8.
    fold_qdq=1                 delete every Q/DQ actor and put the quantisation
                               on the edge dtype — the graph PREESM must see to
                               cost its cuts correctly.  Turns kernel generation
                               off: the .pi is a partitioning vehicle, and
                               stages_to_onnx.py restores the Q/DQ on the way back
    verbose=1                  also dump every actor, port and FIFO edge

Examples
    python run.py convert ../models/mnist-12.onnx
    python run.py convert ../models/mnist-12.onnx 1 1 <out>/mnist.pi <out>/mnist.bin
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
import glob
import onnx
import os
import sys
import time
from collections import Counter

from converter import *
from pi_generator import *
from model_codegen import generate_model_actors, generate_ops_skeleton
from pi_generator import SKIP_OPS, _get_op_name
from sidecar import write_sidecar
from qdq_fold import orphaned_quant_initializers
from onnx_exporter import STRUCTURAL_OPS
from structure import loop_fn_for
import paths


# =============================================================================
# Console helpers
# =============================================================================

RULE = "=" * 74


class _Recorder:
    """
    stdout proxy that counts [WARN] / [ERROR] / [SKIP] lines as they stream past.

    The conversion reports problems where it finds them, which is right, but on a
    600-node model those lines scroll away.  Counting them here lets the run end
    with an honest verdict instead of a silent success.
    """

    def __init__(self, stream):
        self._stream = stream
        self._buf = ""
        self.warnings = 0
        self.errors = 0
        self.skipped = 0

    def write(self, text):
        self._stream.write(text)
        self._buf += text
        while "\n" in self._buf:
            line, _, self._buf = self._buf.partition("\n")
            stripped = line.strip()
            if stripped.startswith("[WARN]"):
                self.warnings += 1
            elif stripped.startswith("[ERROR]"):
                self.errors += 1
            elif stripped.startswith("[SKIP]"):
                self.skipped += 1

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):          # isatty(), encoding, ...
        return getattr(self._stream, name)


def _human(n_bytes):
    """Byte count as a short human string."""
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024


def _file_size(path):
    try:
        return _human(os.path.getsize(path))
    except OSError:
        return "missing"


def _title(text):
    print(f"\n{RULE}\n  {text}\n{RULE}")


def _stage(index, total, text):
    print(f"\n[{index}/{total}] {text}")
    return time.perf_counter()


def _done(t0):
    print(f"        ... {time.perf_counter() - t0:.2f}s")


def _kv(key, value):
    print(f"        {key:<24}{value}")


def _histogram(counter, indent=8, columns=3):
    """Counter as an aligned multi-column list, most frequent first."""
    items = counter.most_common()
    if not items:
        return
    width = max(len(name) for name, _ in items) + 2
    pad = " " * indent
    for row in range(0, len(items), columns):
        cells = [f"{name:<{width}}{count:>5}"
                 for name, count in items[row:row + columns]]
        print(pad + "   ".join(cells))


def _ensure_parent(path):
    """Create the directory a file is about to be written into."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
        print(f"        created {parent}")


# =============================================================================
# Reports
# =============================================================================

def report_model(model_data, model_path):
    """What came out of the ONNX file."""
    model = model_data["model"]
    opsets = ", ".join(f"{d or 'ai.onnx'}:{v}"
                       for d, v in ((o.domain, o.version) for o in model.opset_import))
    _kv("file", f"{model_path}  ({_file_size(model_path)})")
    _kv("graph name", model_data["name"] or "(unnamed)")
    _kv("ir / opset", f"ir_version {model.ir_version}   opset {opsets}")
    _kv("nodes", len(model_data["nodes"]))
    _kv("initializers", len(model_data["initializers"]))
    for inp in model_data["inputs"]:
        _kv("input", f"{inp['name']}  {inp['shape']}")
    for out in model_data["outputs"]:
        _kv("output", f"{out['name']}  {out['shape']}")

    ops = Counter(n["op_type"] for n in model_data["nodes"])
    print(f"\n        ONNX operators ({len(ops)} distinct):")
    _histogram(ops)


def report_weights(offset_map, output_weights):
    """The dtype sections written to weights.bin."""
    _kv("file", f"{output_weights}  ({_file_size(output_weights)})")
    if not offset_map:
        _kv("sections", "none (model has no initializers)")
        return
    print(f"\n        {'section':<10}{'tensors':>9}{'elements':>12}{'bytes':>14}{'offset':>12}")
    for dtype, section in offset_map.items():
        elems = sum(t["n_elems"] for t in section["tensors"].values())
        print(f"        {dtype:<10}{len(section['tensors']):>9}{elems:>12,}"
              f"{section['section_size']:>14,}{section['section_start']:>12,}")


def report_graph(graph):
    """The IR: actors, edges, params, and what was added on top of the ONNX nodes."""
    fifos = graph.get_fifo_edges()
    deps = graph.get_dependency_edges()
    structural = {OpType.LOAD_INPUT, OpType.LOAD_WEIGHTS, OpType.SPLIT_WEIGHTS,
                  OpType.BROADCAST, OpType.FORK, OpType.JOIN, OpType.OUTPUT,
                  OpType.CONSTANT_FILL, OpType.RANGE_FILL}
    compute = [a for a in graph.actors if a.op_type not in structural]

    _kv("actors", f"{len(graph.actors)}   "
                  f"({len(compute)} compute + "
                  f"{len(graph.actors) - len(compute)} structural)")
    _kv("tensors", len(graph.tensors))
    _kv("config params", f"{len(graph.params)} (deduplicated by name+value)")
    _kv("edges", f"{len(fifos)} FIFO, {len(deps)} dependency")

    # Every actor fires once per graph iteration, so this is the whole data
    # volume the schedule moves in one inference.
    _kv("tokens per iteration", f"{sum(src.rate for src, _, _ in fifos):,} "
                                f"across all FIFOs")

    dtypes = Counter(dtype for _, _, dtype in fifos)
    _kv("FIFO types", ", ".join(f"{d} x{n}" for d, n in dtypes.most_common()))

    print(f"\n        actors by operator:")
    _histogram(Counter(a.op_type.name for a in graph.actors))

    dropped = getattr(graph, "dropped_nodes", [])
    if dropped:
        print(f"\n        [ERROR] {len(dropped)} ONNX node(s) dropped — "
              f"this graph is NOT the model:")
        _histogram(Counter(op for op, _ in dropped))


def report_outputs(paths):
    print("\n        written:")
    for path in paths:
        if path and os.path.exists(path):
            print(f"          {path}  ({_file_size(path)})")


def report_verdict(rec, elapsed):
    _title("Done")
    _kv("elapsed", f"{elapsed:.2f}s")
    if rec.errors or rec.skipped:
        _kv("result", f"COMPLETED WITH ERRORS — {rec.errors} error(s), "
                      f"{rec.skipped} dropped node(s), {rec.warnings} warning(s)")
        print("\n        The generated graph may not match the model. "
              "Scroll up for the [ERROR] lines.")
    elif rec.warnings:
        _kv("result", f"OK — {rec.warnings} warning(s), see the [WARN] lines above")
    else:
        _kv("result", "OK — no warnings")


# =============================================================================
# Entry point
# =============================================================================

def main(model_path, isHierarchial=0, isGeneratedKernels=1, output_xml="",
         output_weights=None, rebalance_qdq=True, verbose=False,
         fold_qdq=False, skeleton=None, output_dir=None):
    """
    Convert an ONNX model to a PiSDF graph.

    isHierarchial       actors point at a .pi subgraph instead of a .h kernel
    isGeneratedKernels  generate the C++ kernels instead of using the handwritten ones
    verbose             also dump every actor, port and FIFO edge
    fold_qdq            delete every Q/DQ actor, carrying the quantisation on the
                        edge dtype instead, and emit the sidecar that lets
                        stages_to_onnx.py put them back.  Implies no codegen.
    skeleton            emit <model>_ops.h/.cpp — one empty prototype per loop
                        function — instead of pointing graph_desc at handwritten
                        kernels, and carry an ONNX op with no OpType as a GENERIC
                        actor rather than dropping it.  Defaults to on under
                        fold_qdq, where nothing executes anyway; pass skeleton=0
                        to keep the old handwritten-header behaviour.
    """
    # The folded .pi is a partitioning vehicle, so the implementations it points
    # at are never built — a skeleton is all that path needs.
    if skeleton is None:
        skeleton = fold_qdq
    started = time.perf_counter()
    rec = _Recorder(sys.stdout)
    sys.stdout = rec
    try:
        if not os.path.isfile(model_path):
            print(f"[ERROR] no such model: {model_path}")
            return None

        # A missing output path is a usable default, not a reason to fail late.
        # Both defaults carry the model's own name: converting a second model
        # used to overwrite the first one's weights.bin without saying so.
        stem = os.path.splitext(os.path.basename(model_path))[0]
        # An output *directory* keeps the default naming but relocates it, so
        # one destination works for any number of models - handing a PREESM
        # Algo/ folder every graph at once, for instance.
        meta_dir = paths.destination("meta", output_dir)
        if not output_xml:
            output_xml = os.path.join(paths.destination("pi", output_dir),
                                      f"{stem}.pi")
        if not output_weights:
            output_weights = os.path.join(
                paths.destination("weights", output_dir), f"weights_{stem}.bin")

        # fold_qdq used to force isGeneratedKernels off, because the kernels
        # were written against f32 and a folded graph carries int8 on its
        # edges.  The codegen now takes each port's type from the IR, so the
        # two combine - which is what lets the folded pipeline be run and
        # timed on x86.  Under fold_qdq a skeleton is still the default, so
        # ask for kernels explicitly to get them.
        if fold_qdq and isGeneratedKernels:
            skeleton = False
        mode = "hierarchical" if isHierarchial else "flat"
        mode += " +folded" if fold_qdq else ""
        mode += " +skeleton" if skeleton else ""
        total = 7 if isHierarchial else 6

        _title(f"ONNX -> PiSDF   [{mode}]")
        _kv("model", model_path)
        _kv("kernels", "generated (oneDNN)" if isGeneratedKernels
                       else ("skeleton — empty prototypes, nothing executes"
                             if skeleton else "handwritten headers"))
        _kv("graph out", output_xml)
        _kv("weights out", output_weights)

        # ── 1. parse ───────────────────────────────────────────────────────
        t = _stage(1, total, "Parsing ONNX model")
        model_data = parse_onnx_model(model_path)
        report_model(model_data, model_path)
        _done(t)

        # ── 2. shape inference ─────────────────────────────────────────────
        t = _stage(2, total, "Running shape inference")
        shapes = infer_tensor_shapes(model_data["model"], model_data["initializers"])
        symbolic = [n for n, dims in shapes.items()
                    if any(isinstance(d, str) for d in dims)]
        _kv("tensors with a shape", len(shapes))
        if symbolic:
            _kv("symbolic dims", f"{len(symbolic)} tensor(s) — those dims count as 1, "
                                 f"the graph is valid for batch 1 only")
        _done(t)

        # ── 3. weights ─────────────────────────────────────────────────────
        t = _stage(3, total, "Writing the weights binary")
        _ensure_parent(output_weights)
        initializers = model_data["initializers"]
        if fold_qdq:
            # The fold (stage 4) deletes every Q/DQ actor, and their scale and
            # zero_point tensors lose their only reader with them.  Left in the
            # binary they become `weight_N_to_unused` fork ports with no fifo —
            # and since SPLIT_WEIGHTS is a PREESM fork that slices in port
            # order, that is a hole in the slicing, not just clutter.  Their
            # values are recorded in the sidecar's `quant` instead.
            orphans = orphaned_quant_initializers(model_data)
            if orphans:
                initializers = [init for init in initializers
                                if init["name"] not in orphans]
                _kv("quant params dropped",
                    f"{len(orphans)} scale/zero_point tensor(s) — carried by the "
                    f"sidecar, not weights.bin")
        offset_map = create_weights_file_sectioned(initializers, output_weights)
        report_weights(offset_map, output_weights)
        _done(t)

        # ── 4. IR ──────────────────────────────────────────────────────────
        t = _stage(4, total, "Building the IR graph")
        graph_name = os.path.splitext(os.path.basename(output_xml))[0]
        graph = fill_IRGraph(model_data, shapes, offset_map, isHierarchial, graph_name,
                             fold_qdq=fold_qdq, skeleton=skeleton)
        report_graph(graph)
        if not fold_qdq and any(a.op_type in (OpType.QUANTIZE_LINEAR,
                                              OpType.DEQUANTIZE_LINEAR)
                                for a in graph.actors):
            print("\n        This model is QDQ.  PREESM would cost its cuts on "
                  "float edges it never\n        executes — add fold_qdq=1 to "
                  "emit the partitioning graph plus its sidecar.")
        _done(t)

        # Optional: coarse-grained parallelism.  Must run BEFORE codegen and XML
        # so the grain/grain_ch params are already on the actors.
        #   from coarse_rates import coarsen_graph
        #   coarsen_graph(graph, target_parallelism=8)

        # ── 5. kernels ─────────────────────────────────────────────────────
        written = []
        t = _stage(5, total, "Generating actor kernels")
        if isGeneratedKernels:
            loop_fn_map = generate_model_actors(graph, isHierarchial, graph_name)
            fns = sorted(set(loop_fn_map.values()) - {""})
            _kv("distinct loop functions", len(fns))
            print(f"        {', '.join(fns)}")
            written += [os.path.join(paths.GENERATED_INCLUDE, f"{graph_name}_actors.h"),
                        os.path.join(paths.GENERATED_SRC, f"{graph_name}_actors.cpp")]
        elif skeleton:
            # Point every actor at the generated skeleton BEFORE the XML is
            # written — graph_desc is read from actor.source there.
            loop_fn_map = None
            skeleton_files = generate_ops_skeleton(graph, graph_name)
            header = f"/Code/include/runtime/{graph_name}_ops.h"
            for actor in graph.actors:
                if actor.op_type not in STRUCTURAL_OPS:
                    actor.source = header
            written += skeleton_files
            fns = sorted({loop_fn_for(a) for a in graph.actors
                          if a.op_type not in STRUCTURAL_OPS and loop_fn_for(a)})
            _kv("skeleton", f"{len(fns)} empty prototype(s) — nothing executes")
            print(f"        {', '.join(fns)}")
        else:
            loop_fn_map = None
            _kv("skipped", "using the handwritten headers (OPTYPE_TO_LOOP_FN)")
        _done(t)

        # ── 6. top level XML ───────────────────────────────────────────────
        t = _stage(6, total, "Writing the PiSDF graph")
        _ensure_parent(output_xml)
        write_xml(graph, model_data, loop_fn_map, output_xml)
        written.append(output_xml)
        # The .pi cannot express tensor names, weight values, float attributes or
        # quantisation; the sidecar travels with it and survives the split.
        written.append(write_sidecar(graph, model_data, offset_map,
                                     output_xml, meta_dir=meta_dir))
        if fold_qdq:
            _kv("quantised tensors", len(getattr(graph, "quant_params", {})))
            _kv("folded actors", len(getattr(graph, "folded", {})))
        _done(t)

        # ── 7. hierarchical subgraphs ──────────────────────────────────────
        if isHierarchial:
            t = _stage(total, total, "Generating hierarchical subgraphs")
            generate_all_pi_files(graph, isGeneratedKernels, graph_name, "../sources/pi")
            try:
                ops = sorted({_get_op_name(a) for a in graph.actors
                              if a.op_type not in SKIP_OPS})
                written += [f"../sources/pi/{op}.pi" for op in ops]
                _kv("subgraphs", f"{len(ops)} — one per operator, "
                                 f"not one per actor")
            except KeyError:
                pass
            _done(t)

        report_outputs(written)

        if verbose:
            _title("Graph dump")
            graph.print_summary()
            graph.print_actors()
            graph.print_edges()
        else:
            print("\n        Add verbose=1 for the full actor / port / FIFO dump.")

        report_verdict(rec, time.perf_counter() - started)
        return graph
    finally:
        sys.stdout = rec._stream


def quantize_to_int8(model_path: str):
    """
    Quantise a float model to int8 Q/DQ, and return the path to convert.

    The counterpart to to_int8_qdq(): that one retypes a model that is already
    Q/DQ, this one puts the quantisation there in the first place, which a float
    export needs before it can go near the N6.

    Calibration is synthetic (fixed-seed uniform [0, 1]).  That gets the graph
    structure, the tensor dtypes and the FIFO rates right - everything the PiSDF,
    the epoch boundaries and the memory placement depend on - and the logits
    wrong, which is the intended trade here.

    An already-quantised model passes through, so this is safe to leave on for a
    directory holding both kinds.
    """
    import quantize_qdq_int8

    stem = os.path.splitext(os.path.basename(model_path))[0]
    model = onnx.load(model_path, load_external_data=False)
    if any(n.op_type in ("QuantizeLinear", "DequantizeLinear")
           for n in model.graph.node):
        _kv("quantize", "already Q/DQ, nothing to quantise")
        return model_path

    out = os.path.join(paths.MODELS, f"{stem}_qdq_int8.onnx")
    try:
        info = quantize_qdq_int8.quantize(model_path, out)
    except Exception as exc:                        # noqa: BLE001 - reported
        print(f"  [ERROR] quantising {stem} failed: "
              f"{str(exc).splitlines()[0][:110]}")
        return None

    _kv("quantize", f"float -> int8 Q/DQ ({info['q']} Q + {info['dq']} DQ, "
                    f"{info['int8_initializers']} int8 initializers)")
    _kv("quantised model", out)
    return out


def to_int8_qdq(model_path: str):
    """
    Retype a uint8 Q/DQ model to int8, and return the path to convert.

    ST Edge AI rejects uint8, so this is the step between a uint8 Q/DQ export
    and anything that goes on the N6.  The arithmetic is exact - q and
    zero_point shift by -128 together, so (q - zero_point) never moves - and
    the result is an ordinary ONNX file, still Q/DQ, which the rest of the
    pipeline then treats like any other int8 model.

    Already-int8 models pass straight through, so convert_qdq=1 is safe to
    leave on for a whole directory.  A float model is refused rather than
    quietly ignored: turning float into Q/DQ is real quantisation and needs
    calibration data, which is not this script's job.

    The int8 copy lands in models/ next to the original: it is a model you
    convert and compile from, not a build artefact, and build/ is wiped without
    ceremony.
    """
    import uint8_to_int8

    stem = os.path.splitext(os.path.basename(model_path))[0]
    out = os.path.join(paths.MODELS, f"{stem}_int8.onnx")

    model = onnx.load(model_path)
    ops = {n.op_type for n in model.graph.node}
    if not ops & {"QuantizeLinear", "DequantizeLinear"}:
        print(f"  [ERROR] convert_qdq=1 but {stem} has no Q/DQ nodes.")
        print("          Turning a float model into Q/DQ is quantisation, not "
              "a retype:\n          it needs calibration data.  Quantise it "
              "first, then convert.")
        return None

    model, counts = uint8_to_int8.convert(model)
    if not any(counts.values()):
        _kv("convert_qdq", "already int8, nothing to retype")
        return model_path

    paths.ensure(out)
    onnx.save(model, out)
    note = ", ".join(f"{k.replace('_', ' ')} {v}"
                     for k, v in counts.items() if v)
    _kv("convert_qdq", f"uint8 -> int8 ({note})")
    _kv("retyped model", out)
    return out


if __name__ == "__main__":
    # key=value options may appear anywhere after the model path
    options = {}
    argv = []
    for arg in sys.argv[1:]:
        if "=" in arg and arg not in ("-h", "--help"):
            # Accept -key=value and --key=value as well as key=value.  Without
            # this a leading dash fell through to the positional list, and
            # "-fold_qdq=1" was then read as an output *directory* - the run
            # looked fine, wrote into ./-fold_qdq=1/, and silently did not
            # fold.  Failing loudly on an unknown key is the whole point.
            key, _, value = arg.lstrip("-").partition("=")
            options[key] = value
        else:
            argv.append(arg)

    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        sys.exit(0 if argv else 1)

    ALIASES = {"genk": "isGeneratedKernels", "gen_k": "isGeneratedKernels",
               "kernels": "isGeneratedKernels", "hier": "isHierarchial",
               "hierarchical": "isHierarchial",
               "to_int8": "convert_qdq", "convert_int8": "convert_qdq",
               "quant": "quantize", "quantise": "quantize",
               "uint8_to_int8": "convert_qdq"}
    for spelling, real in ALIASES.items():
        for given in [k for k in options if k.lower() == spelling]:
            options[real] = options.pop(given)

    unknown = set(options) - {"qdq_seam", "verbose",
                              "fold_qdq", "skeleton", "isGeneratedKernels",
                              "isHierarchial", "convert_qdq", "quantize"}
    if unknown:
        print(f"[ERROR] unknown option(s): {', '.join(sorted(unknown))}")
        print("        known: qdq_seam, verbose, fold_qdq, "
              "skeleton, isGeneratedKernels (GenK), isHierarchial, convert_qdq, "
              "quantize\n"
              "        (run with --help for the details)")
        sys.exit(1)

    # Models are picked out by extension rather than by position, so a shell
    # glob (main.py models/*.onnx) and the old positional form
    # (main.py m.onnx 1 1 out.pi w.bin) both work: the flags and output paths
    # are not .onnx, so they stay where they were.
    models, rest = [], []
    for arg in argv:
        if arg.lower().endswith(".onnx"):
            # An unexpanded pattern reaches us when the shell could not match
            # it, or when it was quoted to stop the shell trying.
            hits = sorted(glob.glob(arg)) if any(c in arg for c in "*?[") else [arg]
            if not hits:
                print(f"[ERROR] no model matches: {arg}")
                sys.exit(1)
            models.extend(hits)
        else:
            rest.append(arg)

    if not models:
        print("[ERROR] no .onnx model given")
        sys.exit(1)

    # The two flags are 0/1 and the two output paths are not, so telling them
    # apart by shape survives any of them being omitted - which is what lets
    # "main.py m.onnx fold_qdq=1" and "main.py m.onnx 0 1 out.pi w.bin" both
    # parse without the caller counting positions.
    flags = [a for a in rest if a in ("0", "1")]
    outputs = [a for a in rest if a not in ("0", "1")]
    isHierarchial = bool(int(flags[0])) if len(flags) > 0 else False
    isGeneratedKernels = bool(int(flags[1])) if len(flags) > 1 else True
    if "isHierarchial" in options:
        isHierarchial = bool(int(options["isHierarchial"]))
    if "isGeneratedKernels" in options:
        isGeneratedKernels = bool(int(options["isGeneratedKernels"]))

    def is_dir(path):
        """A destination directory, as opposed to a file to write.

        Anything that already is a directory, ends in a separator, or carries
        no extension.  The outputs this takes are .pi and .bin, so "no suffix"
        is a safe read and means the folder need not exist yet.
        """
        return (os.path.isdir(path) or path.endswith(("/", os.sep))
                or not os.path.splitext(path)[1])

    dirs = [p for p in outputs if is_dir(p)]
    files = [p for p in outputs if not is_dir(p)]
    output_dir = dirs[0] if dirs else None
    output_xml = files[0] if len(files) > 0 else ""
    output_weights = files[1] if len(files) > 1 else None

    if len(models) > 1 and (output_xml or output_weights):
        print(f"[ERROR] {len(models)} models given with an explicit output "
              "file; one filename cannot name them all.")
        print("        Give a directory instead, or drop it - each model is "
              "named after itself.")
        sys.exit(1)

    failures = []
    for index, model_path in enumerate(models, start=1):
        if len(models) > 1:
            print(f"\n{'=' * 74}\n  [{index}/{len(models)}] {model_path}\n{'=' * 74}")
        if bool(int(options.get("quantize", 0))):
            model_path = quantize_to_int8(model_path)
            if model_path is None:
                failures.append(models[index - 1])
                continue
        if bool(int(options.get("convert_qdq", 0))):
            model_path = to_int8_qdq(model_path)
            if model_path is None:
                failures.append(models[index - 1])
                continue
        graph = main(model_path, isHierarchial, isGeneratedKernels, output_xml,
                     output_weights,
                     rebalance_qdq=bool(int(options.get("qdq_seam", 1))),
                     verbose=bool(int(options.get("verbose", 0))),
                     fold_qdq=bool(int(options.get("fold_qdq", 0))),
                     skeleton=(bool(int(options["skeleton"]))
                               if "skeleton" in options else None),
                     output_dir=output_dir)
        if graph is None:
            failures.append(model_path)

    if len(models) > 1:
        done = len(models) - len(failures)
        print(f"\n  {done}/{len(models)} converted"
              + (f", {len(failures)} failed:" if failures else ""))
        for path in failures:
            print(f"    {path}")
    sys.exit(1 if failures else 0)
