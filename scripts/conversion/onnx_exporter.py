"""
onnx_exporter.py  —  Convert an IRGraph back to an ONNX model.

Strategy
--------
The key insight is that broadcast/fork insertion in the converter **never
modifies** the compute actors' ``inputs``, ``weights``, or ``outputs``
lists.  Those lists still hold references to the original ONNX tensor
objects with their original names.

So the export is straightforward:
1.  Collect compute-only actors (skip PiSDF infrastructure).
2.  Topologically sort them using tensor names from their port lists.
3.  For each actor, emit an ``onnx.NodeProto`` reading names directly.
4.  Reconstruct weight initialisers from ``weights.bin`` + ``offset_map``.
5.  Generate data for synthetic tensors (CONSTANT_FILL / RANGE_FILL).
6.  Assemble, validate, and save.

The original IRGraph is **never mutated**.
"""

from __future__ import annotations

import os
from collections import defaultdict, deque
from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from structure import (
    IRGraph,
    IRActor,
    IRParam,
    IRPort,
    IRTensor,
    OpType,
    PortDir,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAPPINGS
# ═══════════════════════════════════════════════════════════════════════════════

OPTYPE_TO_ONNX_STR: dict[OpType, str] = {
    OpType.RELU:           "Relu",
    OpType.SIGMOID:        "Sigmoid",
    OpType.TANH:           "Tanh",
    OpType.DROPOUT:        "Dropout",
    OpType.ADD_SAME:       "Add",
    OpType.ADD_BIAS:       "Add",
    OpType.ADD_SCALAR:     "Add",
    OpType.ADD_GENERIC:    "Add",
    OpType.CONV2D:         "Conv",
    OpType.CONV2D_BIAS:    "Conv",
    OpType.MAXPOOL2D:      "MaxPool",
    OpType.AVGPOOL2D:      "AveragePool",
    OpType.GLOBAL_AVGPOOL: "GlobalAveragePool",
    OpType.MATMUL:         "MatMul",
    OpType.MUL:            "Mul",
    OpType.SHAPE:          "Shape",
    OpType.SOFTMAX:        "Softmax",
    OpType.GEMM:           "Gemm",
    OpType.RESHAPE:        "Reshape",
    OpType.FLATTEN:        "Flatten",
    OpType.CONCAT:         "Concat",
    OpType.TRANSPOSE:      "Transpose",
    OpType.SLICE:          "Slice",
    OpType.PAD:            "Pad",
    OpType.BATCHNORM:      "BatchNormalization",
    OpType.QUANTIZE_LINEAR:   "QuantizeLinear",
    OpType.DEQUANTIZE_LINEAR: "DequantizeLinear",
    OpType.QLINEAR_CONV:      "QLinearConv",
    OpType.QLINEAR_MATMUL:    "QLinearMatMul",
    OpType.QLINEAR_ADD:       "QLinearAdd",
    OpType.SQUEEZE:           "Squeeze",
    OpType.UNSQUEEZE:         "Unsqueeze",
    OpType.RESIZE:            "Resize",
    OpType.GATHER:            "Gather",

}

# Operators that do not live in the default ONNX domain.  The node carries the
# domain, and the model has to import it as well (see export_onnx).
NON_STANDARD_DOMAIN: dict[OpType, str] = {
    OpType.QLINEAR_ADD: "com.microsoft",
}

# PiSDF-only actors — skip during ONNX export.
STRUCTURAL_OPS = {
    OpType.LOAD_INPUT,
    OpType.LOAD_WEIGHTS,
    OpType.SPLIT_WEIGHTS,
    OpType.BROADCAST,
    OpType.FORK,
    OpType.JOIN,
    OpType.OUTPUT,
    OpType.CONSTANT_FILL,
    OpType.RANGE_FILL,
}

# IR dtype string  →  ONNX TensorProto enum
STR_TO_ONNX_DTYPE: dict[str, int] = {
    "float":    TensorProto.FLOAT,
    "double":   TensorProto.DOUBLE,
    "int8_t":   TensorProto.INT8,
    "int16_t":  TensorProto.INT16,
    "int32_t":  TensorProto.INT32,
    "int64_t":  TensorProto.INT64,
    "uint8_t":  TensorProto.UINT8,
    "uint16_t": TensorProto.UINT16,
    "uint32_t": TensorProto.UINT32,
    "uint64_t": TensorProto.UINT64,
    "bool":     TensorProto.BOOL,
    "float16":  TensorProto.FLOAT16,
    "bfloat16": TensorProto.BFLOAT16,
}

# IR dtype string  →  numpy dtype
IR_DTYPE_TO_NUMPY: dict[str, np.dtype] = {
    "float":    np.float32,
    "double":   np.float64,
    "int8_t":   np.int8,
    "int16_t":  np.int16,
    "int32_t":  np.int32,
    "int64_t":  np.int64,
    "uint8_t":  np.uint8,
    "uint16_t": np.uint16,
    "uint32_t": np.uint32,
    "uint64_t": np.uint64,
    "bool":     np.bool_,
    "float16":  np.float16,
}


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  COLLECT COMPUTE ACTORS
# ═══════════════════════════════════════════════════════════════════════════════

def _collect_compute_actors(graph: IRGraph) -> list[IRActor]:
    """Return only actors that correspond to real ONNX operators."""
    return [a for a in graph.actors if a.op_type not in STRUCTURAL_OPS]


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  TOPOLOGICAL SORT  (Kahn's algorithm)
# ═══════════════════════════════════════════════════════════════════════════════

def topological_sort_actors(actors: list[IRActor]) -> list[IRActor]:
    """
    Sort compute actors in dependency order using Kahn's algorithm.

    An edge A → B exists when an output tensor of A is consumed as
    an input or weight of B.  We read tensor names directly from the
    actors' port lists (which still hold the original ONNX tensor objects).
    """
    actor_by_name: dict[str, IRActor] = {a.unique_name: a for a in actors}

    # output tensor name  →  producing actor unique_name
    producer_of: dict[str, str] = {}
    for actor in actors:
        for _, t in actor.outputs:
            producer_of[t.name] = actor.unique_name

    # Build adjacency + in-degree
    successors: dict[str, set[str]] = defaultdict(set)
    in_degree:  dict[str, int]      = {a.unique_name: 0 for a in actors}

    for actor in actors:
        for _, t in [*actor.inputs, *actor.weights]:
            pred = producer_of.get(t.name)
            if pred is not None and pred != actor.unique_name:
                if actor.unique_name not in successors[pred]:
                    successors[pred].add(actor.unique_name)
                    in_degree[actor.unique_name] += 1

    # BFS from zero-degree nodes
    queue   = deque(n for n, d in in_degree.items() if d == 0)
    ordered: list[IRActor] = []

    while queue:
        name = queue.popleft()
        ordered.append(actor_by_name[name])
        for succ in successors[name]:
            in_degree[succ] -= 1
            if in_degree[succ] == 0:
                queue.append(succ)

    if len(ordered) != len(actors):
        missing = {a.unique_name for a in actors} - {a.unique_name for a in ordered}
        raise ValueError(f"Cycle detected or disconnected actors: {missing}")

    return ordered


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  REBUILD ONNX ATTRIBUTES
# ═══════════════════════════════════════════════════════════════════════════════

def rebuild_onnx_attributes(actor: IRActor) -> dict:
    """
    Return actor.attributes (the original ONNX attribute dict captured
    during parsing) with minor clean-ups.
    """
    attrs = dict(actor.attributes)

    # Drop redundant auto_pad when explicit pads are present
    if "pads" in attrs and attrs.get("auto_pad") in ("NOTSET", "", None):
        attrs.pop("auto_pad", None)

    # Decode leftover byte-strings
    for k, v in list(attrs.items()):
        if isinstance(v, bytes):
            attrs[k] = v.decode("utf-8")

    return attrs


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  ACTOR  →  ONNX NODE
# ═══════════════════════════════════════════════════════════════════════════════

def _port_sort_key(port_tensor_pair):
    """Extract numeric index from port names like input_0, input_1, …"""
    port = port_tensor_pair[0]
    parts = port.name.rsplit("_", 1)
    try:
        return int(parts[-1])
    except (ValueError, IndexError):
        return 0


def actor_to_onnx_node(actor: IRActor) -> onnx.NodeProto:
    """
    Build an onnx.NodeProto from a compute actor.

    Reads tensor names directly from the actor's port lists — these
    still hold the original ONNX tensor objects because broadcast
    insertion never modifies them.
    """
    # A GENERIC actor carries the operator it came from, so it exports without
    # ever having had an OpType of its own.
    onnx_op = actor.onnx_op or OPTYPE_TO_ONNX_STR.get(actor.op_type)
    if not onnx_op:
        raise ValueError(
            f"No ONNX mapping for op_type={actor.op_type} "
            f"(actor: {actor.unique_name})"
        )

    # Merge data inputs + weight inputs, sort by port index to recover
    # the original ONNX input ordering  (input_0, input_1, input_2, …)
    all_inputs = list(actor.inputs) + list(actor.weights)
    all_inputs.sort(key=_port_sort_key)

    # Port indices are absolute ONNX input positions, so a gap means an omitted
    # optional input and has to be re-emitted as "" — dropping it would shift
    # every following input into the wrong slot.
    input_names: list[str] = []
    for pair in all_inputs:
        slot = _port_sort_key(pair)
        while len(input_names) < slot:
            input_names.append("")
        input_names.append(pair[1].name)

    # Outputs
    all_outputs = sorted(actor.outputs, key=_port_sort_key)
    output_names = [t.name for _, t in all_outputs]

    # Attributes
    attrs = rebuild_onnx_attributes(actor)

    return helper.make_node(
        onnx_op,
        inputs=input_names,
        outputs=output_names,
        name=actor.name or actor.unique_name,
        domain=NON_STANDARD_DOMAIN.get(actor.op_type, ""),
        **attrs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  WEIGHT / INITIALISER RECONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def _find_in_offset_map(tensor_name: str, offset_map: dict) -> Optional[dict]:
    """Search all dtype sections for tensor_name.  Returns info dict or None."""
    for _dtype_name, section in offset_map.items():
        if tensor_name in section["tensors"]:
            return section["tensors"][tensor_name]
    return None


def load_weight_data(
    tensor: IRTensor,
    weights_path: str,
    offset_map: dict,
) -> Optional[np.ndarray]:
    """
    Read raw bytes for one weight tensor from the sectioned binary.
    Returns None if the tensor is not in offset_map (synthetic tensor).
    """
    info = _find_in_offset_map(tensor.name, offset_map)
    if info is None:
        return None

    np_dtype = IR_DTYPE_TO_NUMPY.get(tensor.dtype, np.float32)

    with open(weights_path, "rb") as f:
        f.seek(info["offset_in_file"])
        raw = f.read(info["size"])

    arr = np.frombuffer(raw, dtype=np_dtype).copy()
    return arr.reshape(tensor.shape)


def _parse_param_value(param: IRParam):
    """
    Numeric value of a param.

    IRParam.value is a plain number now (only the id is escaped), but older
    graphs — and anything that built a param by hand — may still hold the
    mangled string form, so both are accepted:
        "-" was replaced with "n"
        "." was replaced with "_"
    """
    value = param.value
    if isinstance(value, (int, float)):
        return value

    s = str(value)
    if s.startswith("n"):
        s = "-" + s[1:]
    s = s.replace("_", ".")
    try:
        return int(s)
    except ValueError:
        return float(s)


def _generate_synthetic_data(actor: IRActor) -> Optional[np.ndarray]:
    """Create numpy data for a CONSTANT_FILL or RANGE_FILL actor's output."""
    if not actor.outputs:
        return None

    out_tensor = actor.outputs[0][1]
    np_dtype   = IR_DTYPE_TO_NUMPY.get(out_tensor.dtype, np.float32)
    shape      = out_tensor.shape
    size       = out_tensor.size

    if actor.op_type == OpType.CONSTANT_FILL:
        value = 0
        for port, param in actor.params:
            if "value" in port.name.lower():
                value = _parse_param_value(param)
                break
        return np.full(shape, value, dtype=np_dtype)

    if actor.op_type == OpType.RANGE_FILL:
        start, step = 0, 1
        for port, param in actor.params:
            v = _parse_param_value(param)
            if "start" in port.name.lower():
                start = v
            elif "step" in port.name.lower():
                step = v
        arr = np.arange(start, start + step * size, step, dtype=np_dtype)
        return arr[:size].reshape(shape)

    return None


def collect_initializers(
    graph: IRGraph,
    weights_path: str,
    offset_map: dict,
) -> list[TensorProto]:
    """
    Build TensorProto initialisers for real weights + synthetic tensors.
    De-duplicates by tensor name.
    """
    initializers: list[TensorProto] = []
    seen: set[str] = set()

    # ---- real weights (read from actor port lists → original names) ----
    for actor in _collect_compute_actors(graph):
        for _, tensor in actor.weights:
            if tensor.name in seen:
                continue

            arr = load_weight_data(tensor, weights_path, offset_map)
            if arr is not None:
                # Only claim the name once it really produced an initialiser:
                # synthetic CONSTANT_FILL/RANGE_FILL tensors also sit on weight
                # ports and are filled in by the loop below.
                seen.add(tensor.name)
                initializers.append(numpy_helper.from_array(arr, name=tensor.name))

    # ---- synthetic tensors (CONSTANT_FILL / RANGE_FILL outputs) ----
    for actor in graph.actors:
        if actor.op_type not in (OpType.CONSTANT_FILL, OpType.RANGE_FILL):
            continue
        if not actor.outputs:
            continue

        out_tensor = actor.outputs[0][1]
        if out_tensor.name in seen:
            continue
        seen.add(out_tensor.name)

        arr = _generate_synthetic_data(actor)
        if arr is not None:
            initializers.append(numpy_helper.from_array(arr, name=out_tensor.name))

    return initializers


# ═══════════════════════════════════════════════════════════════════════════════
#  6.  IDENTIFY GRAPH INPUTS / OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════════

def identify_graph_inputs(
    graph: IRGraph,
    initializer_names: set[str],
) -> list[IRTensor]:
    """
    Graph inputs = tensors consumed as data inputs by compute actors,
    that are NOT produced by any compute actor and NOT initialisers.
    """
    compute_actors = _collect_compute_actors(graph)

    # Names produced by compute actors
    produced: set[str] = set()
    for actor in compute_actors:
        for _, t in actor.outputs:
            produced.add(t.name)

    # Names consumed as data inputs (not weights)
    consumed_data: dict[str, IRTensor] = {}
    for actor in compute_actors:
        for _, t in actor.inputs:
            if t.name not in consumed_data:
                consumed_data[t.name] = t

    return [
        tensor for name, tensor in consumed_data.items()
        if name not in produced and name not in initializer_names
    ]


def identify_graph_outputs(graph: IRGraph) -> list[IRTensor]:
    """
    Graph outputs = tensors produced by compute actors that feed into
    OUTPUT actors, OR that no compute actor consumes (leaf tensors).
    """
    compute_actors = _collect_compute_actors(graph)

    # Names consumed by compute actors
    consumed_by_compute: set[str] = set()
    for actor in compute_actors:
        for _, t in [*actor.inputs, *actor.weights]:
            consumed_by_compute.add(t.name)

    # Tensors produced by compute actors
    produced: dict[str, IRTensor] = {}
    for actor in compute_actors:
        for _, t in actor.outputs:
            if t.name not in produced:
                produced[t.name] = t

    # Explicit outputs: tensors consumed by OUTPUT actors
    explicit_outputs: set[str] = set()
    for actor in graph.actors:
        if actor.op_type == OpType.OUTPUT:
            for _, t in actor.inputs:
                explicit_outputs.add(t.name)

    return [
        tensor for name, tensor in produced.items()
        if name in explicit_outputs
        or name in graph.forced_outputs
        or name not in consumed_by_compute
    ]


# ═══════════════════════════════════════════════════════════════════════════════
#  7.  VALUE_INFO FOR INTERMEDIATE TENSORS
# ═══════════════════════════════════════════════════════════════════════════════

def build_value_info(
    graph: IRGraph,
    input_names: set[str],
    output_names: set[str],
    initializer_names: set[str],
) -> list:
    """ValueInfoProto for every intermediate tensor (helps validation)."""
    boundary = input_names | output_names | initializer_names

    all_tensors: dict[str, IRTensor] = {}
    for actor in _collect_compute_actors(graph):
        for _, t in [*actor.inputs, *actor.weights, *actor.outputs]:
            if t.name not in all_tensors:
                all_tensors[t.name] = t

    return [
        helper.make_tensor_value_info(
            name,
            STR_TO_ONNX_DTYPE.get(tensor.dtype, TensorProto.FLOAT),
            tensor.shape,
        )
        for name, tensor in all_tensors.items()
        if name not in boundary
    ]


# ═══════════════════════════════════════════════════════════════════════════════
#  8.  TOP-LEVEL EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def export_onnx(
    graph: IRGraph,
    weights_path: str,
    offset_map: dict,
    output_path: str,
    opset_version: Optional[int] = None,
) -> None:
    """
    Full pipeline:  IRGraph  →  .onnx file.
    The IRGraph is never mutated.
    """
    print(f"\n{'='*60}")
    print(f"  Exporting IRGraph '{graph.name}' → {output_path}")
    print(f"{'='*60}")

    # ── 1. compute actors ───────────────────────────────────────────────
    compute_actors = _collect_compute_actors(graph)
    print(f"  Compute actors: {len(compute_actors)}")

    # ── 2. topological sort ─────────────────────────────────────────────
    sorted_actors = topological_sort_actors(compute_actors)

    # ── 3. build ONNX nodes ────────────────────────────────────────────
    nodes = [actor_to_onnx_node(a) for a in sorted_actors]
    print(f"  ONNX nodes: {len(nodes)}")

    # ── 4. initialisers (weights + synthetic) ──────────────────────────
    initializers = collect_initializers(graph, weights_path, offset_map)
    init_names   = {tp.name for tp in initializers}
    print(f"  Initialisers: {len(initializers)}")

    # ── 5. graph inputs ────────────────────────────────────────────────
    input_tensors = identify_graph_inputs(graph, init_names)
    onnx_inputs = [
        helper.make_tensor_value_info(
            t.name,
            STR_TO_ONNX_DTYPE.get(t.dtype, TensorProto.FLOAT),
            t.shape,
        )
        for t in input_tensors
    ]
    print(f"  Graph inputs:  {[vi.name for vi in onnx_inputs]}")

    # ── 6. graph outputs ───────────────────────────────────────────────
    output_tensors = identify_graph_outputs(graph)
    onnx_outputs = [
        helper.make_tensor_value_info(
            t.name,
            STR_TO_ONNX_DTYPE.get(t.dtype, TensorProto.FLOAT),
            t.shape,
        )
        for t in output_tensors
    ]
    print(f"  Graph outputs: {[vi.name for vi in onnx_outputs]}")

    # ── 7. value_info for intermediates ─────────────────────────────────
    in_names  = {vi.name for vi in onnx_inputs}
    out_names = {vi.name for vi in onnx_outputs}
    value_info = build_value_info(graph, in_names, out_names, init_names)
    print(f"  Intermediate value_info: {len(value_info)}")

    # ── 8. assemble graph + model ──────────────────────────────────────
    onnx_graph = helper.make_graph(
        nodes,
        graph.name,
        onnx_inputs,
        onnx_outputs,
        initializer=initializers,
        value_info=value_info,
    )

    # Default to the opset the graph was parsed with — hardcoding an older one
    # silently invalidates newer attributes (Shape.start, Resize.antialias, …).
    if opset_version is None:
        opset_version = graph.opset_version

    # Any non-default domain actually used by a node has to be imported too,
    # or the model fails to load with "No opset import for domain".
    opsets = [helper.make_opsetid("", opset_version)]
    used_domains = {NON_STANDARD_DOMAIN[a.op_type]
                    for a in graph.actors
                    if a.op_type in NON_STANDARD_DOMAIN}
    opsets += [helper.make_opsetid(d, 1) for d in sorted(used_domains)]

    model = helper.make_model(
        onnx_graph,
        opset_imports=opsets,
    )
    model.ir_version = graph.ir_version

    # ── 9. validate ────────────────────────────────────────────────────
    try:
        onnx.checker.check_model(model)
        print("  [OK] Model passed onnx.checker validation")
    except onnx.checker.ValidationError as e:
        print(f"  [WARN] Validation failed: {e}")
        print("         Saving anyway — you may need to debug.")

    # ── 10. save ───────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    onnx.save(model, output_path)
    print(f"  Written to {output_path}")
    print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  ROUND-TRIP VERIFICATION  (optional, needs onnxruntime)
# ═══════════════════════════════════════════════════════════════════════════════

def verify_round_trip(
    original_onnx_path: str,
    exported_onnx_path: str,
    test_input: Optional[np.ndarray] = None,
    atol: float = 1e-5,
) -> bool:
    """
    Run inference on both models with the same input, compare outputs.
    Returns True if all outputs match within atol.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("[SKIP] onnxruntime not installed — cannot verify")
        return False

    sess_orig = ort.InferenceSession(original_onnx_path)
    sess_exp  = ort.InferenceSession(exported_onnx_path)

    inp_meta = sess_orig.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp_meta.shape]
    if test_input is None:
        test_input = np.random.randn(*shape).astype(np.float32)

    out_orig = sess_orig.run(None, {inp_meta.name: test_input})
    out_exp  = sess_exp.run(None, {sess_exp.get_inputs()[0].name: test_input})

    all_close = True
    for i, (o, e) in enumerate(zip(out_orig, out_exp)):
        diff = np.max(np.abs(o - e))
        ok   = np.allclose(o, e, atol=atol)
        tag  = "MATCH" if ok else "MISMATCH"
        print(f"  Output {i}: {tag}  (max_diff = {diff:.2e})")
        if not ok:
            all_close = False

    return all_close
