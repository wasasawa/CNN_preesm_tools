"""
qdq_fold.py — delete every Q/DQ actor and let the edge dtype carry the quantisation.

WHY (../DOC/split_pisdf_to_onnx.md §1.1).  PREESM's cut heuristic reads the graph it is
given.  `getCutMemoryCost` sums the bit width of the fifos in a candidate cut,
and in a QDQ graph the activations *between* a DQ and the next Q are typed float
even though the model is int8 — cut memory is overestimated ~4x, and
non-uniformly, since the edges next to a Q/DQ are int8 and the rest are not.
`rankWCETs` then weights every rank by its timings, counting Q/DQ actors as real
work although a fused backend never executes them.  Cuts end up chosen on a cost
model that does not describe what runs.

WHAT.  The folded graph is not an ONNX model and never has to be.  It is a PiSDF
graph whose jobs are to carry the right topology, the right dtype on every edge,
honest per-actor work, and enough recorded state to be reversible.  None of that
needs an ONNX QLinear counterpart, so the fold is total and op-agnostic:

    1. delete every QUANTIZE_LINEAR and DEQUANTIZE_LINEAR actor
    2. the edges they bracketed now carry the quantised tensor, hence the
       quantised C type
    3. record scale/zero_point/axis/per_channel/dtype per surviving tensor
    4. record, per actor port, what the ONNX dtype used to be

Step 4 is what makes the reverse leg work.  `stages_to_onnx.py` walks the ports
whose recorded dtype differs from the folded one and re-inserts a DequantizeLinear
in front (input side) or a QuantizeLinear behind (output side).  That covers all
four patterns of §1.4 with one rule — including the model's own float I/O and a
tensor that is both consumed by a folded op and exposed as a float output.

Operators themselves are untouched: a float op is converted exactly as it is
today, and a quantised Conv is just CONV2D with `int8_t` on its edges.  Ops in a
genuinely float region keep float edges, so a mixed-precision model stays mixed.

Run it on the partitioning path only.  The generated kernels are not type-generic
(../DOC/summary.md §10.3), so folding on the codegen path would ask for int8 kernel
bodies that do not exist.
"""
from __future__ import annotations

from collections import defaultdict

from structure import IRGraph, IRActor, OpType

QDQ_OPS = (OpType.QUANTIZE_LINEAR, OpType.DEQUANTIZE_LINEAR)

# The exact spellings PREESM resolves through
# default_type_sizes_ubuntu_18.04_x64_gcc_7.4.0.csv.  An unknown type name
# silently falls back to DEFAULT_MISSING_DATA_TYPE, which quietly reintroduces
# the very cost-model bug this pass exists to fix.
PREESM_TYPE_SIZES = {
    "int8_t": 8, "uint8_t": 8, "int16_t": 16, "uint16_t": 16,
    "int32_t": 32, "uint32_t": 32, "int64_t": 64, "uint64_t": 64,
    "float": 32, "double": 64, "char": 8, "short": 16, "int": 32, "long": 64,
}


def orphaned_quant_initializers(model_data: dict) -> set:
    """
    The scale / zero_point initializers the fold is about to strand.

    Every Q/DQ actor disappears in the fold, so nothing reads its scale or its
    zero_point any more.  `weights.bin` is written a stage earlier, from every
    initializer in the model, and `add_weight_fork_actors` emits one fork output
    port per entry in that offset_map, so a stranded initializer surfaces as a
    `weight_N_to_unused` port with no fifo attached.  Such a port is not inert:
    SPLIT_WEIGHTS is a PREESM fork and a fork slices its input in port order, so
    the port is also the run of bytes the connected slices skip over.  Keep
    these initializers out of the binary instead; in a folded graph their values
    live in the sidecar's `quant`.

    Call this before the weights are written.  It reads the parsed nodes rather
    than the IR, since the fold has not run yet.

    Two kinds of initializer are deliberately NOT stranded:

      * a Q/DQ whose scale is not an initializer.  `collect_quant` refuses it
        (sidecar.py), so that actor survives the fold and still needs feeding.
      * an initializer used anywhere else — as a real weight, or by a Q/DQ that
        stays.  Sharing is common in a QDQ graph, so this is subtracted, not
        assumed away.
    """
    initializers = model_data.get("initializer_names") or set()
    quant_params: set = set()
    read_elsewhere: set = set()

    for node in model_data.get("nodes", []):
        inputs = node.get("inputs", [])
        # Slot 1 is the scale, slot 2 the optional zero_point.  A Q/DQ only
        # folds when its scale is an initializer.
        foldable = (node.get("op_type") in ("QuantizeLinear", "DequantizeLinear")
                    and len(inputs) > 1 and inputs[1] in initializers)
        for slot, name in enumerate(inputs):
            if name not in initializers:
                continue
            if foldable and slot in (1, 2):
                quant_params.add(name)
            else:
                read_elsewhere.add(name)

    return quant_params - read_elsewhere


def _consumers_of(graph: IRGraph) -> dict:
    consumers = defaultdict(list)
    for actor in graph.actors:
        for port, tensor in [*actor.inputs, *actor.weights]:
            consumers[tensor.name].append((actor, port))
    return consumers


def _producer_of(graph: IRGraph) -> dict:
    return {t.name: (a, p) for a in graph.actors for p, t in a.outputs}


def _operands(actor: IRActor) -> dict:
    return {p.name: t for p, t in [*actor.inputs, *actor.weights]}


def _is_weight_port(actor: IRActor, port_name: str) -> bool:
    return any(p.name == port_name for p, _ in actor.weights)


def snapshot_ports(graph: IRGraph) -> dict:
    """
    {"<actor>/<port>": (tensor_name, dtype)} for every port, before folding.

    The reverse leg compares this against the folded graph: a port whose dtype
    changed is a port that needs its Q or DQ put back.
    """
    snapshot = {}
    for actor in graph.actors:
        for port, tensor in [*actor.inputs, *actor.weights, *actor.outputs]:
            snapshot[f"{actor.unique_name}/{port.name}"] = (tensor.name, tensor.dtype)
    return snapshot


def _repoint_consumer(actor: IRActor, port_name: str, new_tensor):
    """Point one input/weight port at a different tensor, keeping its slot."""
    for lst, adder in ((actor.inputs, actor.add_input),
                       (actor.weights, actor.add_weight)):
        for i, (port, _) in enumerate(lst):
            if port.name == port_name:
                lst.pop(i)
                adder(port_name, new_tensor)
                return actor.get_port(port_name)
    return None


def _repoint_producer(actor: IRActor, port_name: str, new_tensor):
    """Point one output port at a different tensor, keeping its slot."""
    for i, (port, _) in enumerate(actor.outputs):
        if port.name == port_name:
            actor.outputs.pop(i)
            actor.add_output(port_name, new_tensor)
            return actor.get_port(port_name)
    return None


def fold_qdq(graph: IRGraph, quant_by_actor: dict, verbose: bool = True) -> dict:
    """
    Delete every foldable Q/DQ actor in place.

    Must run BEFORE add_io_actors / add_weight_fork_actors / add_broadcast_actors,
    while every tensor still has direct producer/consumer links and no BROADCAST
    sits between a Q/DQ and its consumer.

    quant_by_actor  sidecar.collect_quant(graph, model_data), read before this.

    Returns {"quant": {...}, "folded": {...}, "io_remap": {...},
             "port_snapshot": {...}, "merged": {...}}
    """
    snapshot = snapshot_ports(graph)

    qdq_actors = [a for a in graph.actors if a.op_type in QDQ_OPS]
    if not qdq_actors:
        if verbose:
            print("  QDQ fold: no Quantize/DequantizeLinear actors — nothing to fold")
        return {"quant": {}, "folded": {}, "io_remap": {},
                "port_snapshot": snapshot, "merged": {}}

    # tensor name -> the tensor it has been merged into (path-compressed)
    merged: dict[str, str] = {}

    def resolve(name: str) -> str:
        seen = set()
        while name in merged and name not in seen:
            seen.add(name)
            name = merged[name]
        return name

    # Ordered history of quantisations seen on each surviving tensor.  A requant
    # chain (Q(s1) -> DQ(s1) -> Q(s2) -> DQ(s2) with no operator between) folds
    # to nothing at all, and this list is the only place the scale change
    # survives.
    history: dict[str, list] = defaultdict(list)
    removed: list[str] = []
    skipped: list[str] = []

    # Actors are created in ONNX node order, which is topological, so walking
    # them in order walks each Q/DQ chain from its float end to its last
    # quantised tensor — that last one is the survivor.
    for actor in qdq_actors:
        info = quant_by_actor.get(actor.unique_name)
        if info is None:
            skipped.append(actor.unique_name)      # computed scale — not foldable
            continue

        operands = _operands(actor)
        data_in = operands.get("input_0")
        if data_in is None or not actor.outputs:
            skipped.append(actor.unique_name)
            continue
        data_out = actor.outputs[0][1]

        src = graph.get_tensor(resolve(data_in.name)) or data_in
        dst = graph.get_tensor(resolve(data_out.name)) or data_out
        if src is dst:
            continue

        is_q = actor.op_type is OpType.QUANTIZE_LINEAR
        # The quantised tensor survives; the float one is merged into it.
        keep, drop = (dst, src) if is_q else (src, dst)

        producers = _producer_of(graph)
        consumers = _consumers_of(graph)

        # Everything that read the dropped tensor now reads the kept one.
        for consumer, port in consumers.get(drop.name, []):
            if consumer is actor:
                continue
            _repoint_consumer(consumer, port.name, keep)
            graph.link(keep, keep.producer, consumer.get_port(port.name))

        # And whatever wrote it now writes the kept one.
        producer = producers.get(drop.name)
        if producer is not None:
            prod_actor, prod_port = producer
            if prod_actor is not actor:
                _repoint_producer(prod_actor, prod_port.name, keep)
                graph.link(keep, prod_actor.get_port(prod_port.name), None)

        merged[drop.name] = keep.name
        history[keep.name].append({
            "scale": info["scale"], "zero_point": info["zero_point"],
            "axis": info["axis"], "per_channel": info["per_channel"],
            "dtype": info["dtype"], "via": actor.unique_name, "op": info["op"],
            # The original initializer names, so the unfold rebuilds the model's
            # own scale/zero_point tensors instead of inventing new ones.
            "scale_tensor": info["scale_tensor"],
            "zero_point_tensor": info["zero_point_tensor"],
        })
        removed.append(actor.unique_name)
        graph._actors.pop(actor.unique_name, None)

    # ── drop the dangling ports of every deleted actor ────────────────────
    alive = set(graph._actors)
    for tensor in graph.tensors:
        tensor.consumers = [c for c in tensor.consumers
                            if c.actor is None or c.actor.unique_name in alive]
        if (tensor.producer is not None and tensor.producer.actor is not None
                and tensor.producer.actor.unique_name not in alive):
            tensor.producer = None

    # ── what the reverse leg needs ────────────────────────────────────────
    # quant: the live quantisation of each surviving tensor (the LAST one seen
    #        along a requant chain), plus the full history when it requantised.
    quant: dict = {}
    for name, entries in history.items():
        final = entries[-1]
        quant[name] = {
            "scale": final["scale"], "zero_point": final["zero_point"],
            "axis": final["axis"], "per_channel": final["per_channel"],
            "dtype": final["dtype"],
            "scale_tensor": final["scale_tensor"],
            "zero_point_tensor": final["zero_point_tensor"],
        }
        if len({(str(e["scale"]), str(e["zero_point"])) for e in entries}) > 1:
            quant[name]["requant"] = entries

    # folded: per surviving actor, which of its ports were bracketed by a Q/DQ,
    #         and what dtype that port used to carry.
    folded: dict = {}
    for actor in graph.actors:
        changed = {}
        for port, tensor in [*actor.inputs, *actor.weights, *actor.outputs]:
            key = f"{actor.unique_name}/{port.name}"
            was = snapshot.get(key)
            if was is None:
                continue
            old_name, old_dtype = was
            if old_dtype != tensor.dtype or old_name != tensor.name:
                changed[port.name] = {"was_tensor": old_name, "was_dtype": old_dtype,
                                      "now_tensor": tensor.name, "now_dtype": tensor.dtype}
        if changed:
            folded[actor.unique_name] = {"restore_as": "qdq", "ports": changed}

    # io_remap: a model input/output tensor that was merged away.  add_io_actors
    # has to attach LOAD_INPUT / OUTPUT to the survivor instead, and the export
    # has to put the boundary Q/DQ back to keep the sub-model's I/O float.
    io_remap = {old: resolve(old) for old in merged}

    _check_edge_types(graph, verbose)

    if verbose:
        requant = sum(1 for e in quant.values() if "requant" in e)
        print(f"  QDQ fold: {len(removed)} Q/DQ actor(s) removed, "
              f"{len(quant)} tensor(s) now carry their quantisation on the edge"
              + (f", {requant} requant chain(s) recorded" if requant else "")
              + (f", {len(skipped)} left (scale not an initializer)" if skipped else ""))

    return {"quant": quant, "folded": folded, "io_remap": io_remap,
            "port_snapshot": {k: {"tensor": v[0], "dtype": v[1]}
                              for k, v in snapshot.items()},
            "merged": merged}


def _check_edge_types(graph: IRGraph, verbose: bool = True):
    """
    Every fifo type must be a name PREESM can size.  An unknown spelling does not
    raise there — it falls back to a constant, and the cut memory cost silently
    goes wrong again.
    """
    unknown = defaultdict(int)
    for _src, _dst, dtype in graph.get_fifo_edges():
        if dtype not in PREESM_TYPE_SIZES:
            unknown[dtype] += 1
    if unknown and verbose:
        for dtype, count in sorted(unknown.items(), key=lambda kv: -kv[1]):
            print(f"  [WARN] fifo type '{dtype}' ({count} edge(s)) is not in "
                  f"PREESM's default type sizes — it will fall back to a "
                  f"constant and the cut memory cost will be wrong")
    return dict(unknown)
