"""
stages_to_onnx.py — rebuild ONNX from the PiSDF stages PREESM produced.

    model.onnx -> IRGraph -> <model>.pi + <model>.meta.json      [QDQ folded]
                                  |               |
                    [PREESM AutoPartitionTask]    | sidecar, keyed on actor ids
                                  v               |
        part0v3_<model>.pi ... partNv3_<model>.pi --+--> part0v3_<model>.onnx ...

The .pi is a lossy projection: ONNX tensor names, node names, weight values,
float attributes and quantisation are not in it (../DOC/summary.md §2, §4, §8).  So the
.pi is read for ONE thing — which actor landed in which stage — and everything
else comes from the sidecar.  The forward conversion is never re-run.

What this script puts back
    * the Q/DQ actors the fold deleted, from `folded` + `quant`
    * the model's own float I/O, from `graph_io`
    * initializers, sliced out of weights.bin
    * multi-consumer tensors, from the BROADCAST / weight-fork rewrite
      (already resolved in the sidecar's names)

Seam representation
    Every stage is a standalone QDQ model with float I/O: a DequantizeLinear
    closes the producing stage and a QuantizeLinear opens the consuming one.
    Lossless — Q of DQ with identical parameters is exact on values already on
    the int8 grid — and it is the form ST Edge AI / atonn folds back into int8
    kernels.  The raw-int8 boundary of §1.5 is deliberately not implemented:
    it was measurably wrong on 5 of 12 models and nothing downstream asks for it.

Usage
    python run.py to-onnx <sidecar.meta.json> <weights.bin> <stage_dir|*.pi ...>
                             [out_dir]

    # single stage: the flat .pi is a one-stage partition, which is the way to
    # check the whole reverse leg without PREESM
    python run.py to-onnx yolo.meta.json yolo.bin yolo.pi <out_dir>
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

import os
import sys
import glob
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from structure import OpType
from onnx_exporter import (STR_TO_ONNX_DTYPE, IR_DTYPE_TO_NUMPY,
                           STRUCTURAL_OPS, OPTYPE_TO_ONNX_STR)
from sidecar import read_sidecar
import paths

OPTYPE_NAMES = {t.name for t in OpType}
STRUCTURAL_NAMES = {t.name for t in STRUCTURAL_OPS}

# PREESM distributes LOAD_WEIGHTS / SPLIT_WEIGHTS like any other actor, so a
# weight slice forked in one stage and read in another crosses the boundary and
# gets an interface in the .pi.  Exposing that interface as an ONNX port turns a
# constant into a runtime tensor, which stops ST Edge AI / atonn folding it into
# the kernel — and Netron does not even draw it, because an input backed by an
# initializer is rendered as a weight on the node rather than a graph port.  So
# weights stay where they are useful, as initializers in the stage that reads
# them, and only *data* interfaces become ports.
#
# Set True to mirror the .pi exactly, one port per interface, weights included.
WEIGHT_PORTS = False


def is_weight_tensor(name: str, weight_names, synthetic) -> bool:
    """
    True for anything that is weight data rather than a data tensor.

    Three ways a weight can be named.  Most are initializers, so they are in
    `weight_names`; a few are invented by the BROADCAST / fork rewrite and are
    in `synthetic`.  The third is the blob itself: converter.py feeds the
    SPLIT_WEIGHTS fork a tensor called `__weights_section_<DTYPE>__` standing
    for a whole dtype section of weights.bin, and that name is in neither set -
    it is not an initializer, it is the thing initializers are sliced out of.
    Missing it is how a stage ends up with `__weights_section_FLOAT__` as an
    ONNX graph input: a constant promoted to a runtime port, which stops ST
    Edge AI folding it into the kernel and which Netron will not even draw.
    """
    return (name in weight_names or name in synthetic
            or (name.startswith("__weights_section_") and name.endswith("__")))


# =============================================================================
# Reading the stages
# =============================================================================

def op_of(actor_id: str) -> str:
    """
    OpType name of an actor id.

    rpartition, never split("_")[0]: most OpType names contain underscores
    (QUANTIZE_LINEAR_17, ADD_GENERIC_0, CONV2D_BIAS_5, GLOBAL_AVGPOOL_2).
    Checking the head against the enum turns a malformed id into an error here
    rather than a wrong operator three steps later.
    """
    head, _, index = actor_id.rpartition("_")
    if not index.isdigit() or head not in OPTYPE_NAMES:
        raise ValueError(f"'{actor_id}' is not an actor id produced by this converter")
    return head


ACTOR_KINDS = ("actor", "fork", "broadcast", "join")


def read_stage(pi_path: str) -> tuple[list[str], list, list]:
    """
    (actor ids, src interfaces, snk interfaces) for one stage .pi.

    The interfaces are what PREESM cut the graph at, each returned as the
    (actor_id, port_name) *inside this stage* that the interface attaches to.
    PiSDFSubgraphBuilder names an interface after the side it lives on, so one
    crossing fifo has two different names — `MAXPOOL2D_0_output_0` in the
    producing stage, `CONV2D_1_input_0` in the consuming one.  The names are
    therefore useless as a join key; the (actor, port) pair is not, because the
    sidecar records the ONNX tensor behind every port.
    """
    root = ET.parse(pi_path).getroot()
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    nodes = root.findall(".//g:node", ns) or root.findall(".//node")
    edges = root.findall(".//g:edge", ns) or root.findall(".//edge")

    actors = [n.get("id") for n in nodes if n.get("kind") in ACTOR_KINDS]
    src_ids = {n.get("id") for n in nodes if n.get("kind") == "src"}
    snk_ids = {n.get("id") for n in nodes if n.get("kind") == "snk"}

    srcs, snks = [], []
    for edge in edges:
        if edge.get("kind") != "fifo":
            continue
        source, target = edge.get("source"), edge.get("target")
        if source in src_ids and target not in src_ids:
            srcs.append((target, edge.get("targetport")))
        if target in snk_ids and source not in snk_ids:
            snks.append((source, edge.get("sourceport")))
    return actors, srcs, snks


def collect_stages(stage_paths: list[str]) -> list[tuple]:
    """
    [(stage_name, [actor_id, ...], [src iface], [snk iface]), ...] by stage index.

    Accepts stage files, or a directory holding them.  A single flat .pi is a
    one-stage partition, which is exactly what makes this testable offline.
    """
    files: list[str] = []
    for path in stage_paths:
        if os.path.isdir(path):
            # AutoPartitionTask names a stage part<i>v<version>_<model>, so one
            # export directory can hold several models and both versions; it
            # also holds the top graph, named after the model, which is not a
            # stage.  The pre-November naming was a bare stage_<i>.
            found = sorted(glob.glob(os.path.join(path, "part*v*_*.pi"))) \
                or sorted(glob.glob(os.path.join(path, "stage_*.pi")))
            files.extend(found or sorted(glob.glob(os.path.join(path, "*.pi"))))
        else:
            files.append(path)

    def stage_index(path):
        """The stage number, from part<i>v<version>_<model> or from a trailing _<i>."""
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem.startswith("part"):
            head = stem[4:].partition("v")[0]
            if head.isdigit():
                return int(head)
        tail = stem.rpartition("_")[2]
        return int(tail) if tail.isdigit() else 0

    files = [f for f in files if not os.path.basename(f).startswith("top")]
    files.sort(key=stage_index)
    return [(os.path.splitext(os.path.basename(f))[0], *read_stage(f))
            for f in files]


# The refinement pass renames an actor after it has picked a variant: an Add
# whose second operand is a bias vector is born ADD_GENERIC_0 and ends up
# ADD_BIAS_0 (converter.RETYPE_ON_REFINE).  Every variant of a family is the
# same ONNX operator, so a .pi written before a refinement rule changed still
# describes the right graph -- it just spells some actors with an older name.
# These are the families where that can happen.
_BY_ONNX_OP: dict[str, list[str]] = defaultdict(list)
for _optype, _onnx in OPTYPE_TO_ONNX_STR.items():
    _BY_ONNX_OP[_onnx].append(_optype.name)

# OpType name -> ONNX operator, for the families with more than one variant:
# {ADD_SAME, ADD_BIAS, ADD_SCALAR, ADD_GENERIC} -> "Add", {CONV2D,
# CONV2D_BIAS} -> "Conv".  Single-variant operators are deliberately absent:
# there is nothing to reconcile for them.
VARIANT_FAMILY: dict[str, str] = {name: onnx
                                  for onnx, names in _BY_ONNX_OP.items()
                                  if len(names) > 1
                                  for name in names}


def _reconcile_renames(where: dict, stages, meta) -> dict:
    """
    Pair up ids the .pi and the sidecar spell differently but that are the same
    actor, and rewrite the .pi's spelling to the sidecar's.

    Only variant renames are reconciled: the two ids must be different OpTypes
    of the same ONNX operator (ADD_GENERIC_0 -> ADD_BIAS_0, CONV2D_1 ->
    CONV2D_BIAS_1).  Within one family the unmatched ids are paired by position
    -- both lists are in actor creation order, which is the order the `_0, _1`
    counter used -- and only when the two lists are the same length.  Anything
    else (an index shift, an unknown operator, a different model) is left
    unresolved so the caller can fail instead of guessing.
    """
    known = list(meta["actors"])
    known_set = set(known)

    pi_unmatched = [a for a in where if a not in known_set]      # .pi order
    meta_unmatched = [a for a in known if a not in where]        # sidecar order
    if not pi_unmatched:
        return {}

    pi_by_family, meta_by_family = defaultdict(list), defaultdict(list)
    for actor_id in pi_unmatched:
        pi_by_family[VARIANT_FAMILY.get(op_of(actor_id))].append(actor_id)
    for actor_id in meta_unmatched:
        meta_by_family[VARIANT_FAMILY.get(op_of(actor_id))].append(actor_id)

    renames: dict[str, str] = {}
    for family, from_ids in pi_by_family.items():
        to_ids = meta_by_family.get(family, [])
        if family is None or len(from_ids) != len(to_ids):
            continue
        pairs = list(zip(from_ids, to_ids))
        # Same name on both sides means the index moved, not the variant.
        if any(op_of(a) == op_of(b) for a, b in pairs):
            continue
        renames.update(pairs)
    return renames


def validate(stages, meta) -> dict:
    """
    actor_id -> stage index, with the two checks that catch a stale .pi:
    every id must resolve against the OpType enum, and the union over the
    stages must be exactly the sidecar's actor set.

    A .pi that only disagrees about which *variant* of an operator an actor is
    (ADD_GENERIC_0 where the sidecar says ADD_BIAS_0) is reconciled rather than
    rejected -- see _reconcile_renames -- and the stage lists are rewritten in
    place so everything downstream sees the sidecar's names.
    """
    where: dict[str, int] = {}
    for index, (name, ids, _, _) in enumerate(stages):
        for actor_id in ids:
            op_of(actor_id)                    # raises on a malformed id
            if actor_id in where:
                raise ValueError(f"{actor_id} appears in two stages "
                                 f"({stages[where[actor_id]][0]} and {name})")
            where[actor_id] = index

    known = set(meta["actors"])
    extra = [a for a in where if a not in known]
    if extra:
        renames = _reconcile_renames(where, stages, meta)
        unresolved = [a for a in extra if a not in renames]
        if unresolved:
            missing = sorted(known - set(where) - set(renames.values()))
            raise ValueError(
                f"{len(unresolved)} actor(s) in the .pi are not in the sidecar "
                f"— stale pair: {sorted(unresolved)[:5]}\n"
                f"    the sidecar has no home for them; unused sidecar actors: "
                f"{missing[:5]}\n"
                f"    the .pi and the .meta.json must come from the same run — "
                f"regenerate the .pi with main.py")
        print(f"  [WARN] the .pi spells {len(renames)} actor(s) with an older "
              f"operator variant; reconciled against the sidecar:")
        for old_id, new_id in sorted(renames.items())[:8]:
            print(f"           {old_id} -> {new_id}")
        if len(renames) > 8:
            print(f"           ... and {len(renames) - 8} more")
        for _, ids, _, _ in stages:
            ids[:] = [renames.get(a, a) for a in ids]
        where = {renames.get(a, a): i for a, i in where.items()}

    missing = known - set(where)
    if missing:
        print(f"  [WARN] {len(missing)} sidecar actor(s) are in no stage "
              f"(dropped by the partition?): {sorted(missing)[:5]}")
    return where


# =============================================================================
# Initializers
# =============================================================================

def load_initializer(entry: dict, weights: bytes):
    """One initializer, sliced out of weights.bin by its recorded offset."""
    np_dtype = IR_DTYPE_TO_NUMPY.get(entry["dtype"], np.float32)
    start = entry["offset_in_file"]
    raw = weights[start:start + entry["size"]]
    arr = np.frombuffer(raw, dtype=np_dtype).copy()
    shape = [d if isinstance(d, int) else 1 for d in entry["shape"]]
    if int(np.prod(shape)) == arr.size:
        arr = arr.reshape(shape)
    return numpy_helper.from_array(arr, name=entry["name"])


def quant_initializers(name: str, q: dict) -> list:
    """The scale / zero_point pair a restored Q or DQ needs."""
    scale = np.asarray(q["scale"], dtype=np.float32)
    zp_np = IR_DTYPE_TO_NUMPY.get(q["dtype"], np.int8)
    zero = np.asarray(q["zero_point"], dtype=zp_np)
    if not q["per_channel"]:
        scale = scale.reshape(())
        zero = zero.reshape(())
    return [numpy_helper.from_array(scale, name=q.get("scale_tensor") or f"{name}_scale"),
            numpy_helper.from_array(zero, name=q.get("zero_point_tensor")
                                    or f"{name}_zero_point")]


# =============================================================================
# Rebuilding one stage
# =============================================================================

def synthetic_initializers(meta: dict) -> dict:
    """
    {tensor name: TensorProto} for the CONSTANT_FILL / RANGE_FILL actors.

    Those actors stand in for optional ONNX inputs that were omitted (Slice
    axes, Pad constant_value, a zero Gemm bias...).  They are structural, so
    they are dropped from the ONNX projection — but their output is a real
    operand, and without it the consumer's slot would come back as a dangling
    graph input.
    """
    made = {}
    for actor_id, record in meta["actors"].items():
        kind = record["op_type"]
        if kind not in ("CONSTANT_FILL", "RANGE_FILL"):
            continue
        for port, name in record["outputs"].items():
            info = meta["tensors"].get(f"{actor_id}/{port}")
            if info is None:
                continue
            np_dtype = IR_DTYPE_TO_NUMPY.get(info["dtype"], np.float32)
            params = record.get("params", {})
            shape = [d if isinstance(d, int) else 1 for d in info["shape"]]
            size = int(np.prod(shape)) if shape else 1
            if kind == "CONSTANT_FILL":
                arr = np.full(shape or [1], params.get("value_CONSTANT", 0),
                              dtype=np_dtype)
            else:
                start = params.get("start_RANGE", 0)
                step = params.get("step_RANGE", 1)
                arr = np.arange(start, start + step * size, step,
                                dtype=np_dtype)[:size].reshape(shape or [size])
            made[name] = numpy_helper.from_array(arr, name=name)
    return made


class StageBuilder:
    """Turns the actors of one stage back into ONNX nodes."""

    def __init__(self, meta: dict, weights: bytes,
                 synthetic: dict | None = None):
        self.meta = meta
        self.weights = weights
        self.synthetic = synthetic or {}
        self.nodes: list = []
        self.inits: dict = {}
        self.value_dtype: dict = {}          # tensor name -> C dtype
        self.produced: set = set()
        self.consumed: set = set()
        self._emitted: set = set()      # outputs of already-restored Q/DQ nodes
        self._uid = 0

    # -- helpers ---------------------------------------------------------
    def _next(self, stem: str) -> str:
        self._uid += 1
        return f"{stem}_restored_{self._uid}"

    def _add_quant_node(self, op: str, src: str, dst: str, tensor_key: str):
        """
        Insert a QuantizeLinear / DequantizeLinear with the recorded parameters.

        One DequantizeLinear routinely fed several operators, so the same
        restoration is asked for once per consuming port.  ONNX is SSA: emit it
        once and let the others share the tensor.
        """
        if dst in self._emitted:
            return True
        q = self.meta["quant"].get(tensor_key)
        if q is None:
            return False
        self._emitted.add(dst)
        inits = quant_initializers(tensor_key, q)
        for init in inits:
            self.inits.setdefault(init.name, init)
        attrs = {}
        if q.get("per_channel") and q.get("axis") is not None:
            attrs["axis"] = int(q["axis"])
        self.nodes.append(helper.make_node(
            op, [src, inits[0].name, inits[1].name], [dst],
            name=self._next(op), **attrs))
        return True

    # -- the actor itself ------------------------------------------------
    def add_actor(self, actor_id: str):
        record = self.meta["actors"][actor_id]
        if record["structural"]:
            return
        folded = self.meta["folded"].get(actor_id, {}).get("ports", {})

        # Inputs, back in absolute ONNX slot order with "" for omitted ones.
        slots: dict[int, str] = {}
        for port, name in record["inputs"].items():
            index = int(port.rpartition("_")[2])
            change = folded.get(port)
            if change and change["was_dtype"] != change["now_dtype"]:
                # This port used to read a float the fold deleted: put its
                # DequantizeLinear back in front of the node.
                float_name = change["was_tensor"]
                if self._add_quant_node("DequantizeLinear", name, float_name,
                                        change["now_tensor"]):
                    self.consumed.add(name)
                    self.value_dtype[name] = change["now_dtype"]
                    name = float_name
            slots[index] = name
            self.consumed.add(name)

        inputs = [slots.get(i, "") for i in range(max(slots) + 1)] if slots else []

        # Outputs, with the QuantizeLinear that followed them put back.
        outputs, tail = [], []
        for port, name in sorted(record["outputs"].items()):
            change = folded.get(port)
            if change and change["was_dtype"] != change["now_dtype"]:
                float_name = change["was_tensor"]
                tail.append(("QuantizeLinear", float_name, name, change["now_tensor"]))
                self.produced.add(name)
                self.value_dtype[name] = change["now_dtype"]
                outputs.append(float_name)
            else:
                outputs.append(name)
                self.produced.add(name)

        self.nodes.append(helper.make_node(
            record["onnx_op"], inputs, outputs,
            name=record["node_name"] or actor_id,
            domain=record.get("domain", ""),
            **record.get("attrs", {})))

        for op, src, dst, key in tail:
            self._add_quant_node(op, src, dst, key)

        # Initializers this actor reads — real weights, and the synthesised
        # stand-ins for omitted optional inputs.
        for port, name in record["inputs"].items():
            entry = self.meta["weights"].get(f"{actor_id}/{port}")
            if entry and entry["name"] not in self.inits:
                self.inits[entry["name"]] = load_initializer(entry, self.weights)
            elif name in self.synthetic and name not in self.inits:
                self.inits[name] = self.synthetic[name]

        # Remember every tensor's dtype/shape for the interface declarations.
        for port in list(record["inputs"]) + list(record["outputs"]):
            info = self.meta["tensors"].get(f"{actor_id}/{port}")
            if info:
                self.value_dtype.setdefault(info["name"], info["dtype"])


def _iface_tensors(meta: dict, pairs: list, side: str) -> set:
    """
    The ONNX tensors behind a stage's interfaces.

    `pairs` are the (actor_id, port_name) the interfaces attach to inside the
    stage, and `side` is "inputs" for src interfaces or "outputs" for snk ones.
    The sidecar carries the port -> tensor map for every actor, structural ones
    included, which is why a SPLIT_WEIGHTS fork port resolves to the weight it
    hands over.
    """
    tensors = set()
    for actor_id, port in pairs:
        record = meta["actors"].get(actor_id)
        if record is None:
            print(f"  [WARN] interface on unknown actor '{actor_id}' — ignored")
            continue
        tensor = record[side].get(port)
        if tensor is None:
            print(f"  [WARN] {actor_id} has no {side[:-1]} port '{port}' "
                  f"in the sidecar — interface ignored")
            continue
        tensors.add(tensor)
    return tensors


def _value_info(name: str, dtype: str, shapes: dict):
    """
    An interface declaration.  A missing shape is left as a rank-less tensor
    rather than None, which the checker rejects outright.
    """
    shape = shapes.get(name)
    if shape is None:
        value = helper.make_empty_tensor_value_info(name)
        value.type.tensor_type.elem_type = STR_TO_ONNX_DTYPE.get(
            dtype, TensorProto.FLOAT)
        value.type.tensor_type.shape.SetInParent()      # rank-less, but present
        return value
    return helper.make_tensor_value_info(
        name, STR_TO_ONNX_DTYPE.get(dtype, TensorProto.FLOAT),
        [d if isinstance(d, int) else None for d in shape])


def build_stage(meta, weights, stage_actors, boundary_in, boundary_out,
                shapes, name, folded_io, synthetic, raw_ports=frozenset(),
                weights_by_name=None):
    """
    One stage -> one onnx.ModelProto.

    A boundary tensor is int8 after the fold, so the stage is opened and closed
    on a float interface — QuantizeLinear just inside the input,
    DequantizeLinear just inside the output — making each stage a standalone QDQ
    model.  Where that boundary is the MODEL's own input or output, the
    interface keeps its original ONNX name instead of a synthetic seam name.

    `raw_ports` are boundary tensors that cross as themselves: a weight slice
    PREESM chose to fork in one stage and consume in another.  A constant has no
    seam to quantise, so it is declared with its own dtype and no Q/DQ, and its
    value is kept as an initializer alongside the port — the stage still runs
    standalone, and a compiler that wants to fold the weight still can.
    """
    builder = StageBuilder(meta, weights, synthetic)
    for actor_id in stage_actors:
        builder.add_actor(actor_id)

    # A weight this stage only *exports* is read by no actor in it, so nothing
    # has loaded it yet.
    for tensor in raw_ports:
        if tensor in builder.inits:
            continue
        entry = (weights_by_name or {}).get(tensor)
        if entry is not None:
            builder.inits[tensor] = load_initializer(entry, weights)
        elif tensor in synthetic:
            builder.inits[tensor] = synthetic[tensor]

    graph_inputs, graph_outputs = [], []

    def interface(tensor):
        """
        (outer_name, dtype, shape) for one boundary tensor.

        The same name is used on both sides of a seam — stage k writes it, stage
        k+1 reads it — so the stages chain by name with nothing to translate.
        """
        entry = folded_io.get(tensor)
        if entry is not None:                      # the model's own I/O
            return entry["tensor"], "float", entry["shape"]
        return (f"{tensor}_float", "float", shapes.get(tensor))

    # The model's own input and output are float too: the fold deleted the Q
    # that made the input int8 and the DQ that made the output float, and a
    # sub-model still has to present the interface the original model declared.
    for tensor in sorted(boundary_in):
        dtype = builder.value_dtype.get(tensor, "float")
        if tensor in raw_ports:
            graph_inputs.append(_value_info(tensor, dtype, shapes))
        elif dtype != "float" and tensor in meta["quant"]:
            outer, odtype, shape = interface(tensor)
            builder._add_quant_node("QuantizeLinear", outer, tensor, tensor)
            graph_inputs.append(_value_info(outer, odtype, {outer: shape}))
        else:
            graph_inputs.append(_value_info(tensor, dtype, shapes))

    for tensor in sorted(boundary_out):
        dtype = builder.value_dtype.get(tensor, "float")
        if tensor in raw_ports:
            graph_outputs.append(_value_info(tensor, dtype, shapes))
        elif dtype != "float" and tensor in meta["quant"]:
            outer, odtype, shape = interface(tensor)
            builder._add_quant_node("DequantizeLinear", tensor, outer, tensor)
            graph_outputs.append(_value_info(outer, odtype, {outer: shape}))
        else:
            graph_outputs.append(_value_info(tensor, dtype, shapes))

    nodes = topological(builder.nodes, {i.name for i in builder.inits.values()},
                        {v.name for v in graph_inputs})

    initializers = list(builder.inits.values())
    if meta["model"]["ir_version"] < 4:
        # Before IR 4 every initializer had to be declared as a graph input too.
        # A weight that is already a port (an interface PREESM cut on) is
        # declared once, not twice — a repeated name is an SSA violation.
        declared = {v.name for v in graph_inputs}
        for init in initializers:
            if init.name in declared:
                continue
            declared.add(init.name)
            graph_inputs.append(helper.make_tensor_value_info(
                init.name, init.data_type, list(init.dims)))

    graph = helper.make_graph(nodes, name, graph_inputs, graph_outputs,
                              initializer=initializers)

    opsets = [helper.make_opsetid("", meta["model"]["opset_version"])]
    opsets += [helper.make_opsetid(d, 1) for d in meta["model"].get("domains", [])]
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = meta["model"]["ir_version"]
    return model


def topological(nodes, initializers, graph_inputs):
    """Order nodes so every input is produced before it is read."""
    producer = {out: n for n in nodes for out in n.output if out}
    ordered, placed, guard = [], set(), 0
    pending = list(nodes)
    available = set(initializers) | set(graph_inputs)
    while pending and guard <= len(nodes) + 1:
        guard += 1
        progressed = False
        still = []
        for node in pending:
            if all(i == "" or i in available or i not in producer for i in node.input):
                ordered.append(node)
                available.update(o for o in node.output if o)
                placed.add(id(node))
                progressed = True
            else:
                still.append(node)
        pending = still
        if not progressed:
            break
    return ordered + pending


# =============================================================================
# Driver
# =============================================================================

def convert(sidecar_path, weights_path, stage_paths, out_dir=None):
    out_dir = out_dir or paths.STAGES_ONNX
    meta = read_sidecar(sidecar_path)
    with open(weights_path, "rb") as f:
        weights = f.read()

    stages = collect_stages(stage_paths)
    if not stages:
        print("[ERROR] no stage .pi files found")
        return []
    where = validate(stages, meta)

    # What each stage produces and consumes, in ONNX tensor names.
    produced_by, consumed_by = defaultdict(set), defaultdict(set)
    weights_by_name = {e["name"]: e for e in meta["weights"].values()}
    weight_names = set(weights_by_name)
    for actor_id, index in where.items():
        record = meta["actors"][actor_id]
        if record["structural"]:
            continue
        for name in record["outputs"].values():
            produced_by[index].add(name)
        for name in record["inputs"].values():
            consumed_by[index].add(name)

    model_inputs = {e["tensor"]: e for e in meta["graph_io"]["inputs"]}
    model_outputs = {e["tensor"]: e for e in meta["graph_io"]["outputs"]}
    folded_io = {e.get("folded_tensor"): e for e in
                 [*meta["graph_io"]["inputs"], *meta["graph_io"]["outputs"]]
                 if e.get("folded_tensor")}

    shapes = {info["name"]: [d if isinstance(d, int) else None
                             for d in info["shape"]]
              for info in meta["tensors"].values()}
    synthetic = synthetic_initializers(meta)

    os.makedirs(out_dir, exist_ok=True)
    written = []
    for index, (name, actor_ids, srcs, snks) in enumerate(stages):
        mine_out = produced_by[index]
        mine_in = consumed_by[index]

        # What PREESM actually cut, resolved from (actor, port) to ONNX tensors.
        # This is the authority on the stage's signature: the .pi says these
        # tensors cross the boundary, so the ONNX must have a port for each.
        iface_in = _iface_tensors(meta, srcs, "inputs")
        iface_out = _iface_tensors(meta, snks, "outputs")

        # Inputs: what this stage reads but neither produces nor holds as a weight.
        boundary_in = {t for t in mine_in
                       if t not in mine_out
                       and not is_weight_tensor(t, weight_names, synthetic)}
        # Outputs: what a later stage consumes, plus the model's own outputs.
        later = set().union(*[consumed_by[i] for i in range(index + 1, len(stages))]) \
            if index + 1 < len(stages) else set()
        boundary_out = {t for t in mine_out if t in later}
        for tensor, entry in folded_io.items():
            if tensor in mine_out and entry in meta["graph_io"]["outputs"]:
                boundary_out.add(tensor)
        boundary_out |= {t for t in mine_out if t in model_outputs}

        # Weight interfaces are dropped unless WEIGHT_PORTS says otherwise; the
        # stage that reads the weight keeps it as an initializer either way.
        weight_ifaces = {t for t in (iface_in | iface_out)
                         if is_weight_tensor(t, weight_names, synthetic)}
        raw_ports = weight_ifaces if WEIGHT_PORTS else set()
        if not WEIGHT_PORTS:
            iface_in -= weight_ifaces
            iface_out -= weight_ifaces

        # The interfaces win over the inference above — they are the partition
        # PREESM costed and generated glue code for.  A flat .pi has none, and
        # then the inferred boundary is all there is.
        boundary_in |= {t for t in iface_in if t not in mine_out}
        boundary_out |= iface_out

        if not any(not meta["actors"][a]["structural"] for a in actor_ids):
            print(f"  {name}: no compute actors (all structural) — no ONNX emitted")
            continue

        # The .pi stem is the name: AutoPartitionTask already encodes stage,
        # version and model in it, and renumbering to stage_<i> here is what
        # made a v2 run overwrite the v3 .onnx of the same model.
        stage_name = name
        model = build_stage(meta, weights, actor_ids, boundary_in, boundary_out,
                            shapes, stage_name, folded_io, synthetic,
                            raw_ports, weights_by_name)

        path = os.path.join(out_dir, f"{stage_name}.onnx")
        try:
            onnx.checker.check_model(model)
            status = "checked"
        except Exception as exc:
            status = f"checker: {str(exc).splitlines()[0][:90]}"
        onnx.save(model, path)
        written.append(path)
        ifaces = (f", {len(iface_in)} src / {len(iface_out)} snk iface(s)"
                  if (iface_in or iface_out) else "")
        if weight_ifaces and not WEIGHT_PORTS:
            ifaces += f" (+{len(weight_ifaces)} weight, kept as initializers)"
        print(f"  {stage_name}: {len(actor_ids)} actor(s) -> "
              f"{len(model.graph.node)} node(s), "
              f"{len(model.graph.initializer)} initializer(s){ifaces}, "
              f"{len(model.graph.input)} in / {len(model.graph.output)} out  "
              f"[{status}]")
    return written


if __name__ == "__main__":
    argv, options = [], {}
    for arg in sys.argv[1:]:
        if "=" in arg and not arg.startswith("-"):
            key, _, value = arg.partition("=")
            options[key.lstrip("-")] = value
        else:
            argv.append(arg)

    if len(argv) < 3:
        print(__doc__)
        sys.exit(1)

    out = argv[3] if len(argv) > 3 else paths.STAGES_ONNX
    convert(argv[0], argv[1], argv[2:3] or ["."], out)
