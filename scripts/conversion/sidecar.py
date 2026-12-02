"""
sidecar.py — the JSON companion to a generated .pi.

The .pi is a lossy projection of the IRGraph: ONNX tensor names, node names,
weight values, float attributes and quantisation parameters are not in it at
all (../DOC/summary.md §2, §4, §8).  Everything a consumer needs to rebuild ONNX from
a .pi therefore has to travel beside it.

    <model>.pi
    <model>.meta.json     <- this file

Keyed on actor ids and "<actor_id>/<port_name>" pairs, because those are the
only identifiers that survive both the forward conversion and a PREESM split
unchanged.  One sidecar produced once serves every later split, whatever cuts
PREESM picks.

Schema (v1)
-----------
model      name, opset_version, ir_version, and the non-default domains used
graph_io   the model's own inputs and outputs, with the actor/port they sit on
actors     per actor: ONNX op, node name, domain, the RAW attribute dict, and
           port -> ONNX tensor name for every input, weight and output
tensors    per "<actor>/<port>": ONNX tensor name, shape, dtype
weights    per "<actor>/<port>" that is an initializer: where it lives in
           weights.bin (section, index, byte offset, size, element count)
quant      per "<actor>/<port>" carrying a quantised tensor: scale, zero_point,
           axis, per_channel  — what a fold removed from the graph
folded     per folded actor: which actor it came from and which Q/DQ actors
           were absorbed, so the original QDQ topology can be rebuilt

Rank is the one thing cfg params cannot give back (a rate of 6272 says nothing
about whether the tensor is [1,8,28,28] or [6272]), which is why `tensors`
carries the full shape rather than the size.
"""
from __future__ import annotations

import json
import os

import numpy as np
from onnx import numpy_helper

from structure import IRGraph, IRActor, OpType
from onnx_exporter import (OPTYPE_TO_ONNX_STR, NON_STANDARD_DOMAIN,
                           STRUCTURAL_OPS)

SCHEMA_VERSION = 1
SIDECAR_SUFFIX = ".meta.json"


def sidecar_path_for(pi_path: str, meta_dir: str = None) -> str:
    """<dir>/<name>.pi -> <dir>/<name>.meta.json, or <meta_dir>/<name>.meta.json."""
    stem = os.path.splitext(os.path.basename(pi_path))[0]
    folder = meta_dir if meta_dir else os.path.dirname(pi_path)
    return os.path.join(folder, stem + SIDECAR_SUFFIX)


def _port_index(port_name: str) -> int:
    """Absolute ONNX slot from a port name; -1 when it is not slot-shaped."""
    head, _, idx = port_name.rpartition("_")
    return int(idx) if idx.isdigit() and head in ("input", "output") else -1


def _jsonable(value):
    """ONNX attribute values are ints, floats, strings or lists of those."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# =============================================================================
# Quantisation parameters
# =============================================================================

def _initializer_values(model_data: dict) -> dict:
    """{tensor name: numpy array} for every initializer, read once."""
    values = {}
    for init in model_data.get("initializers", []):
        try:
            values[init["name"]] = numpy_helper.to_array(init["data"])
        except Exception:                      # unsupported dtype — skip it
            continue
    return values


def _scalar_or_list(arr):
    """A quantisation parameter as JSON: a number when per-tensor, else a list."""
    flat = np.asarray(arr).reshape(-1)
    if flat.size == 1:
        return flat[0].item()
    return [v.item() for v in flat]


def collect_quant(graph: IRGraph, model_data: dict) -> dict:
    """
    Quantisation parameters of every QuantizeLinear / DequantizeLinear, keyed by
    the ACTOR that carries them:

        {actor_id: {"scale", "zero_point", "axis", "per_channel", "dtype",
                    "quantised_tensor", "float_tensor"}}

    Read before the fold deletes those actors.  qdq_fold re-keys the result onto
    the surviving tensors once it knows which ones merged into which, because
    only it knows the order a requant chain was walked in.

    An entry is omitted when the scale is not an initializer: a computed scale
    cannot be recorded, so that Q/DQ must not be folded either.
    """
    values = _initializer_values(model_data)
    quant: dict = {}

    for actor in graph.actors:
        if actor.op_type not in (OpType.QUANTIZE_LINEAR, OpType.DEQUANTIZE_LINEAR):
            continue

        operands = {p.name: t for p, t in [*actor.inputs, *actor.weights]}
        data_in = operands.get("input_0")
        scale_t = operands.get("input_1")
        zp_t = operands.get("input_2")
        if data_in is None or not actor.outputs:
            continue
        if scale_t is None or scale_t.name not in values:
            print(f"  [WARN] {actor.unique_name}: scale '{getattr(scale_t, 'name', None)}' "
                  f"is not an initializer — not foldable, the actor stays")
            continue

        scale = values[scale_t.name]
        zero_point = values.get(zp_t.name) if zp_t is not None else None
        per_channel = np.asarray(scale).size > 1
        data_out = actor.outputs[0][1]

        is_q = actor.op_type is OpType.QUANTIZE_LINEAR
        quantised, floating = (data_out, data_in) if is_q else (data_in, data_out)

        quant[actor.unique_name] = {
            "scale": _scalar_or_list(scale),
            "zero_point": (_scalar_or_list(zero_point)
                           if zero_point is not None else 0),
            "axis": actor.attributes.get("axis", 1) if per_channel else None,
            "per_channel": bool(per_channel),
            "dtype": quantised.dtype,
            "quantised_tensor": quantised.name,
            "float_tensor": floating.name,
            "scale_tensor": scale_t.name,
            "zero_point_tensor": zp_t.name if zp_t is not None else None,
            "op": actor.op_type.name,
        }

    return quant


# =============================================================================
# Sidecar
# =============================================================================

def build_sidecar(graph: IRGraph, model_data: dict, offset_map: dict,
                  folded: dict | None = None,
                  quant: dict | None = None) -> dict:
    """
    Assemble the sidecar dictionary.  Pure dump — nothing is computed here.

    `folded` and `quant` default to what the fold left on the graph, so the
    normal call is just build_sidecar(graph, model_data, offset_map).
    """
    folded = folded if folded is not None else getattr(graph, "folded", {}) or {}
    quant = quant if quant is not None else getattr(graph, "quant_params", {}) or {}
    io_remap = getattr(graph, "io_remap", {}) or {}
    # Where each initializer lives in weights.bin, by tensor name.
    weight_home = {}
    for section, info in offset_map.items():
        for index, (name, entry) in enumerate(info["tensors"].items()):
            weight_home[name] = {
                "section": section,
                "index_in_section": index,
                "offset_in_file": entry["offset_in_file"],
                "size": entry["size"],
                "n_elems": entry["n_elems"],
            }

    actors: dict = {}
    tensors: dict = {}
    weights: dict = {}

    for actor in graph.actors:
        structural = actor.op_type in STRUCTURAL_OPS
        record = {
            "op_type": actor.op_type.name,
            # A GENERIC actor is not in the OpType map — its own string is the
            # only record of what the node was, and the reverse leg needs it.
            "onnx_op": actor.onnx_op or OPTYPE_TO_ONNX_STR.get(actor.op_type),
            "node_name": actor.name,
            "domain": NON_STANDARD_DOMAIN.get(actor.op_type, ""),
            "structural": structural,
            "attrs": {k: _jsonable(v) for k, v in actor.attributes.items()},
            "inputs": {},
            "outputs": {},
            "params": {p.name: prm.value for p, prm in actor.params},
        }

        for port, tensor in [*actor.inputs, *actor.weights]:
            name = graph.onnx_name(tensor.name)
            record["inputs"][port.name] = name
            key = f"{actor.unique_name}/{port.name}"
            tensors[key] = {"name": name, "shape": list(tensor.shape),
                            "dtype": tensor.dtype}
            if tensor.name in weight_home:
                weights[key] = {"name": name, "shape": list(tensor.shape),
                                "dtype": tensor.dtype, **weight_home[tensor.name]}

        for port, tensor in actor.outputs:
            name = graph.onnx_name(tensor.name)
            record["outputs"][port.name] = name
            tensors[f"{actor.unique_name}/{port.name}"] = {
                "name": name, "shape": list(tensor.shape), "dtype": tensor.dtype}

        actors[actor.unique_name] = record

    # ── graph I/O, located on the LOAD_INPUT / OUTPUT actor that carries it ──
    def _io_entries(specs, want_op, port_list):
        """
        One entry per model input / output.

        When the fold deleted the boundary Q/DQ, the actor now carries the
        quantised survivor while ONNX still declares the float tensor, so both
        are recorded: `tensor`/`dtype` is what ONNX must expose, `folded_tensor`
        is what the .pi carries, and `restore` says which node to put back
        between them.
        """
        entries = []
        for spec in specs:
            wanted = io_remap.get(spec["name"], spec["name"])
            for actor in graph.actors:
                if actor.op_type is not want_op:
                    continue
                for port, tensor in port_list(actor):
                    if graph.onnx_name(tensor.name) != wanted:
                        continue
                    entry = {"actor": actor.unique_name,
                             "port": port.name,
                             "tensor": spec["name"],
                             "shape": list(tensor.shape),
                             "dtype": tensor.dtype}
                    if wanted != spec["name"]:
                        # The graph's own I/O must stay float on export.
                        entry["folded_tensor"] = wanted
                        entry["folded_dtype"] = tensor.dtype
                        entry["restore"] = ("QuantizeLinear" if want_op is OpType.LOAD_INPUT
                                            else "DequantizeLinear")
                        entry["dtype"] = "float"
                    entries.append(entry)
        return entries

    domains = sorted({NON_STANDARD_DOMAIN[a.op_type] for a in graph.actors
                      if a.op_type in NON_STANDARD_DOMAIN})

    return {
        "schema": SCHEMA_VERSION,
        "model": {
            "name": graph.name,
            "opset_version": graph.opset_version,
            "ir_version": graph.ir_version,
            "domains": domains,
            "dropped_nodes": [list(d) for d in getattr(graph, "dropped_nodes", [])],
        },
        "graph_io": {
            "inputs": _io_entries(model_data.get("inputs", []),
                                  OpType.LOAD_INPUT, lambda a: a.outputs),
            "outputs": _io_entries(model_data.get("outputs", []),
                                   OpType.OUTPUT, lambda a: a.inputs),
        },
        "actors": actors,
        "tensors": tensors,
        "weights": weights,
        "quant": quant,
        "folded": folded,
        "io_remap": io_remap,
    }


def write_sidecar(graph: IRGraph, model_data: dict, offset_map: dict,
                  pi_path: str, folded: dict | None = None,
                  quant: dict | None = None, meta_dir: str = None) -> str:
    """Write <name>.meta.json, beside the .pi or in `meta_dir`.  Returns the path."""
    data = build_sidecar(graph, model_data, offset_map, folded, quant)
    path = sidecar_path_for(pi_path, meta_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print(f"Sidecar written to {path}")
    return path


def read_sidecar(path: str) -> dict:
    """Load a sidecar, checking the schema version."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema {data.get('schema')}, "
                         f"this build reads {SCHEMA_VERSION}")
    return data
