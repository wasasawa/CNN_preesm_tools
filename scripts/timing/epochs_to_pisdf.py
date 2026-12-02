#!/usr/bin/env python3
"""
Build a PiSDF whose actors are the NPU's *epochs*, from network_c_info.json.

Why this exists
---------------
actor_timings.py prices ONNX-level actors, and it cannot do better than share
an epoch's cycles equally between the actors that epoch covers - the compiler
reports one number per epoch and breaks it down no further.  On
yolodv2tiny_192 only 19 of 126 epochs hold a single node, so ~85% of the sheet
rests on that split, and the costliest epoch alone is 9.9% of the model spread
over 4 nodes.

At epoch granularity the split disappears.  `power_estimates` carries one
`max_cycles` per epoch and the epochs are exactly what the NPU executes, so
every actor gets its own measured-against-the-schedule number with nothing
assumed.  Cutting the pipeline here means cutting where the cost is known.

    python scripts/epochs_to_pisdf.py models/foo.onnx
    python scripts/epochs_to_pisdf.py build/stedgeai/foo__n6-allmems-O3/st_ai_output/network_c_info.json
    python scripts/epochs_to_pisdf.py models/*.onnx -o somewhere/

Reading c_info.json
-------------------
`graphs[0].nodes` is one node per epoch, named `epoch_N`, carrying `mapping`
(NODE_HW / NODE_SW_HW / NODE_NO_X), `macc`, the compiler nodes fused into it
(`subgraph_nodes`), and buffer ids in `inputs` / `outputs`.  `buffers` gives
each buffer's `size_bytes`, `shape`, `format`, `nbits`, `is_param`, `mpool_id`
and liveness `epochs: {start, end}`.  `power_estimates` is keyed by the same
node id.

Three traps, all of which cost real debugging:

1. IGNORE the `epoch_dep_N_N+1` edges in `graphs[0].edges`.  All of them carry
   `buffer: 0` as a placeholder and encode only "epoch N runs before epoch
   N+1" - a schedule, not dataflow.  Building from them yields a 127-long
   chain with no parallelism at all, where the real graph has depth 47.
2. Buffer ids are 1-BASED.  `buffers[id]` reads the neighbouring buffer and
   the result looks entirely plausible - wrong names, wrong sizes, no error.
3. An epoch's `inputs` repeats a buffer once per consuming subgraph node, and
   mixes weights in with activations.  Dedupe, and split on `is_param`.

Concat aliasing
---------------
12 activation buffers are read but appear in no epoch's `outputs`: the
compiler forms a Concat by having each producer write into a sub-region of the
parent buffer, so the parent has no writer of its own.  Two rules recover the
producers, and they are complementary - each resolves a disjoint half:

    A. parts share the parent's EXACT liveness, and their sizes sum exactly to
       the parent's                                              (6 of 12)
    B. parts' liveness ENDS where the parent's begins - they die as the concat
       is formed - and they tile the parent's address range       (5 of 12)

Rule A deliberately does NOT check contiguity.  Those parts carry an
`_inserted_out*` suffix and their `offset_start` is skewed by 1, 96 or 192
bytes against the parent, so they appear to overlap; requiring a clean tiling
throws all six away.  The exact-sum plus identical-liveness pair is the safe
signature there.  Rule B's parts are contiguous and are checked as such.

Either way a set that does not account for the parent exactly is reported,
never guessed at.  The 12th is the model input, which becomes LOAD_INPUT_0.

Output
------
    build/pi/<name>_epochs.pi          the graph
    build/timings/<name>_epochs.xls    max_cycles per epoch, for the scenario
    build/generated/include/<name>_epochs.h    one prototype per epoch

One C function per epoch rather than one shared `run_epoch`: every epoch has
a different port count, and a single name cannot have two signatures in the
C99 that PREESM emits.  Bodies are left to you - these are partitioning
artefacts, and PREESM costs a cut from FIFO rates and the scenario, not from
anything that runs.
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
import collections
import glob
import json
import os
import sys
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom


import paths
import actor_timings as at
import npu_cost


def _measured_for(name: str):
    """
    {epoch index: measured NPU cycles} for `name`, or None when no on-target
    report exists.

    Looks for the report actor_timings.py writes. Deliberately does NOT run
    the board: this script takes a c_info.json, and silently flashing hardware
    from it would be a surprise. Run `actor_timings.py <model>` first to
    produce the report, then this picks it up.
    """
    import os as _os
    # `name` is "<stem>_epochs" (this graph's own name); the report that
    # actor_timings.py writes is keyed by the plain model stem.
    stem = name[:-len("_epochs")] if name.endswith("_epochs") else name
    path = _os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}__ec_off.txt")
    if not _os.path.exists(path):
        return None
    rows = npu_cost.measured_cycles(path)
    return {k: v["npu_cycles"] for k, v in rows.items() if v["kind"] == "HW"}

# STAI format + width -> C element type.  STAI_FORMAT_Q is the compiler's
# generic fixed point; only its width matters to a FIFO rate.
# The target column header in the timings sheet; PREESM matches rows by it.
TARGETS = ["x86"]

C_TYPE = {("STAI_FORMAT_S8", 8): "int8_t", ("STAI_FORMAT_U8", 8): "uint8_t",
          ("STAI_FORMAT_Q", 8): "int8_t", ("STAI_FORMAT_Q", 16): "int16_t",
          ("STAI_FORMAT_Q", 32): "int32_t", ("STAI_FORMAT_F32", 32): "float"}


def c_type(buf: dict) -> str:
    return C_TYPE.get((buf["format"], buf["nbits"]),
                      f"int{max(buf['nbits'], 8)}_t")


def elements(buf: dict) -> int:
    """FIFO rate in elements, which is what the .pi wants - not bytes."""
    return buf["size_bytes"] // max(buf["nbits"] // 8, 1)


# ---------------------------------------------------------------------------
# Reading c_info.json
# ---------------------------------------------------------------------------

def load_c_info(path: str) -> dict:
    """The parsed c_info.json for a c_info path, or for a model to compile."""
    if path.endswith(".json"):
        return json.load(open(path))

    import actor_timings                       # compiles and caches the build
    stem = os.path.splitext(os.path.basename(path))[0]
    workspace, _q = actor_timings.cached_build(path, stem, "n6-allmems-O3",
                                               recompile=False)
    # workspace is .../st_ai_ws/neural_art__network; c_info sits in st_ai_output
    root = os.path.dirname(os.path.dirname(workspace))
    found = glob.glob(os.path.join(root, "st_ai_output", "network_c_info.json"))
    if not found:
        raise SystemExit(f"no network_c_info.json under {root}")
    return json.load(open(found[0]))


def tiles_exactly(parts, parent) -> bool:
    """Do `parts` cover the parent's address range with no overlap and no gap?"""
    if not parts:
        return False
    at = parent["offset_start"]
    for b in sorted(parts, key=lambda b: b["offset_start"]):
        if b["offset_start"] != at:
            return False
        at += b["size_bytes"]
    return at == parent["offset_start"] + parent["size_bytes"]


def concat_parts(parent: dict, buffers: dict, written: dict) -> list:
    """
    The buffers a Concat parent is assembled from, or [] when unresolved.

    Rule A then rule B (see the module docstring).  A candidate is always a
    written activation in the parent's pool within its address range; what
    differs is the liveness test and how the set is accepted.
    """
    lo = parent["offset_start"]
    hi = lo + parent["size_bytes"]
    born = parent["epochs"]["start"]
    # The `_inserted_out*` parts sit a few bytes outside the parent; measured
    # skews are 1, 96 and 192 bytes, so allow one page either side.
    SKEW = 4096

    def candidates(match):
        return [b for b in buffers.values()
                if b["id"] != parent["id"] and not b["is_param"]
                and b["id"] in written
                and b["mpool_id"] == parent["mpool_id"]
                and b["offset_start"] >= lo - SKEW
                and b["offset_start"] + b["size_bytes"] <= hi + SKEW
                and b["size_bytes"] <= parent["size_bytes"]
                and match(b)]

    def exact_sum(cand):
        """Largest-first subset whose sizes total the parent exactly."""
        target, taken = parent["size_bytes"], []
        for b in sorted(cand, key=lambda b: -b["size_bytes"]):
            if b["size_bytes"] <= target:
                taken.append(b)
                target -= b["size_bytes"]
            if target == 0:
                return sorted(taken, key=lambda b: b["offset_start"])
        return []

    def tiling(cand):
        """Non-overlapping, largest-first, then required to tile the parent."""
        taken = []
        for b in sorted(cand, key=lambda b: (-b["size_bytes"], b["offset_start"])):
            s, e = b["offset_start"], b["offset_start"] + b["size_bytes"]
            if all(e <= t["offset_start"]
                   or s >= t["offset_start"] + t["size_bytes"] for t in taken):
                taken.append(b)
        taken = sorted(taken, key=lambda b: b["offset_start"])
        return taken if tiles_exactly(taken, parent) else []

    # A: same liveness as the parent, sizes accounting for it exactly.
    parts = exact_sum(candidates(lambda b: b["epochs"] == parent["epochs"]))
    if len(parts) >= 1:
        return parts
    # B: the parts die exactly as the concat is formed, and tile it.
    return tiling(candidates(lambda b: b["epochs"]["end"] == born))


# ---------------------------------------------------------------------------
# The epoch graph
# ---------------------------------------------------------------------------

class EpochGraph:
    """Actors, FIFOs and per-actor cycles, derived from one c_info.json."""

    def __init__(self, info: dict, name: str):
        self.name = name
        g = info["graphs"][0]
        self.buffers = {b["id"]: b for b in info["buffers"]}
        self.nodes = {n["id"]: n for n in g["nodes"]}
        # Per-epoch cycles.  This graph's actors ARE epochs, so whichever
        # source is used maps one-to-one and nothing has to be shared out.
        #
        # `raw_cycles` keeps the compiler's max_cycles for reference only.  It
        # is a worst-case BOUND, measured at 0.154x-2.317x of reality over 11
        # networks (DOC/npu_cost_model.md), so it is never what `cycles` holds.
        #
        # `cycles` prefers an on-target measurement and falls back to the
        # calibrated model.  `cycle_source` records which, so the caller can
        # say so in the .meta.json rather than leave it ambiguous.
        self.raw_cycles = {p["node_id"]: p["max_cycles"]
                           for p in info["power_estimates"]}
        measured = _measured_for(name)
        if measured:
            # measured is keyed by epoch index; self.index maps node id -> index
            idx = {nid: int(n["name"].split("_")[1])
                   for nid, n in self.nodes.items()
                   if n.get("name", "").startswith("epoch_")}
            self.cycles = {nid: round(measured.get(k, 0.0))
                           for nid, k in idx.items()}
            self.cycle_source = "measured on target (EC off)"
            missing = [k for k in idx.values() if k not in measured]
            if missing:
                print(f"  [warn] {len(missing)} epoch(s) absent from the "
                      f"measurement: {missing[:6]} - priced 0")
        else:
            pred = npu_cost.predicted_epoch_cycles_by_node(info)
            self.cycles = {nid: round(pred.get(nid, 0.0)) for nid in self.nodes}
            self.cycle_source = "calibrated model (no on-target report found)"
        print(f"  cycles: {self.cycle_source}")
        self.pools = {p["id"]: p["name"] for p in info["memory_pools"]}
        self.io = (g.get("original_inputs") or [], g.get("original_outputs") or [])
        self.warnings = []

        self.index = {nid: int(n["name"].split("_")[1])
                      for nid, n in self.nodes.items()}
        self._resolve()

    # -- helpers ----------------------------------------------------------
    def actor(self, nid: int) -> str:
        return f"EPOCH_{self.index[nid]}"

    def _resolve(self):
        written, read = {}, collections.defaultdict(list)
        self.weight_bytes = collections.defaultdict(int)

        for nid, n in self.nodes.items():
            for b in sorted(set(n["outputs"])):
                written[b] = nid                # no buffer has two producers
            for b in sorted(set(n["inputs"])):
                if self.buffers[b]["is_param"]:
                    self.weight_bytes[nid] += self.buffers[b]["size_bytes"]
                else:
                    read[b].append(nid)

        # buffer id -> [(producing node, the buffer that carries the bytes)]
        sources = {}
        for b in read:
            if b in written:
                sources[b] = [(written[b], self.buffers[b])]
                continue
            parts = concat_parts(self.buffers[b], self.buffers, written)
            if parts:
                sources[b] = [(written[p["id"]], p) for p in parts]
            else:
                sources[b] = []                 # graph input, or unresolved

        # FIFOs.  A concat parent becomes one FIFO per part, so the rates sum
        # to the parent and no JOIN actor is needed.
        self.fifos = []
        self.inputs = []                        # (consumer, buffer) with no producer
        for b, srcs in sources.items():
            if not srcs:
                self.inputs.append((read[b][0], self.buffers[b]))
                continue
            for producer, carrier in srcs:
                for consumer in read[b]:
                    if consumer != producer:
                        self.fifos.append((producer, consumer, carrier))

        produced = {c["id"] for s in sources.values() for _, c in s}
        self.outputs = [(written[b], self.buffers[b]) for b in written
                        if b not in read and b not in produced
                        and not self.buffers[b]["is_param"]
                        and self.buffers[b]["epochs"]["end"] >= max(self.index.values())]

        # Epochs with no ports and no cost are buffer-materialisation markers;
        # the concat rules above already absorbed what they stood for.
        live = {n for f in self.fifos for n in (f[0], f[1])}
        live |= {n for n, _ in self.inputs} | {n for n, _ in self.outputs}
        self.dropped = sorted(self.index[n] for n in self.nodes
                              if n not in live and not self.cycles.get(n))
        self.actors = sorted(live, key=lambda n: self.index[n])

        unresolved = [self.buffers[b]["name"] for b, s in sources.items()
                      if not s and (b, ) and len(self.inputs) > 1]
        if len(self.inputs) > len(self.io[0]):
            self.warnings.append(
                f"{len(self.inputs)} unproduced activation buffers but the model "
                f"declares {len(self.io[0])} input(s); the extra ones are "
                f"unresolved aliases and their FIFOs are missing: "
                + ", ".join(sorted(self.buffers[b]['name']
                                   for b, s in sources.items() if not s)[:6]))

    # -- reporting --------------------------------------------------------
    def stats(self) -> dict:
        succ = collections.defaultdict(set)
        pred = collections.defaultdict(set)
        for p, c, _ in self.fifos:
            succ[p].add(c)
            pred[c].add(p)
        depth = {}
        for nid in sorted(self.actors, key=lambda n: self.index[n]):
            depth[nid] = max((depth[p] + 1 for p in pred[nid] if p in depth),
                             default=0)
        mapping = collections.Counter(self.nodes[n]["mapping"] for n in self.actors)
        return {
            "actors": len(self.actors),
            "fifos": len(self.fifos),
            "weight_MB": sum(self.weight_bytes.values()) / 1e6,
            "depth": max(depth.values()) + 1 if depth else 0,
            "width": max(collections.Counter(depth.values()).values()) if depth else 0,
            "forks": sum(1 for n in succ if len(succ[n]) > 1),
            "cycles": sum(self.cycles.get(n, 0) for n in self.actors),
            "mapping": dict(mapping),
            "dropped": len(self.dropped),
        }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def write_pi(eg: EpochGraph, path: str) -> None:
    """The .pi, in the same GraphML dialect converter.py emits."""
    root = Element("graphml", {"xmlns": "http://graphml.graphdrawing.org/xmlns"})
    graph = SubElement(root, "graph", {"edgedefault": "directed"})
    SubElement(graph, "data", {"key": "name"}).text = eg.name

    header = f"Code/include/{eg.name}_epochs.h"
    params = {}

    def param(name: str, value: int) -> str:
        pid = f"{name}_{value}"
        if pid not in params:
            params[pid] = SubElement(graph, "node",
                                     {"id": pid, "kind": "param",
                                      "expr": str(value)})
        return pid

    # ports per actor, in a fixed order so the .pi and the header agree
    ins = collections.defaultdict(list)
    outs = collections.defaultdict(list)
    for i, (producer, consumer, buf) in enumerate(eg.fifos):
        outs[producer].append((f"output_{len(outs[producer])}", buf, i))
        ins[consumer].append((f"input_{len(ins[consumer])}", buf, i))
    for consumer, buf in eg.inputs:
        ins[consumer].append((f"input_{len(ins[consumer])}", buf, -1))
    for producer, buf in eg.outputs:
        outs[producer].append((f"output_{len(outs[producer])}", buf, -2))

    def actor_node(aid: str, loop: str, cfg, data_in, data_out, src=header):
        node = SubElement(graph, "node",
                          {"id": aid, "kind": "actor", "period": "0"})
        SubElement(node, "data", {"key": "graph_desc"}).text = src
        loop_el = SubElement(node, "loop", {"name": loop})
        for pname, _ in cfg:
            SubElement(loop_el, "param", {"direction": "IN", "isConfig": "true",
                                          "name": pname, "type": "int"})
        for pname, buf in data_in:
            SubElement(loop_el, "param", {"direction": "IN", "isConfig": "false",
                                          "name": pname, "type": c_type(buf)})
        for pname, buf in data_out:
            SubElement(loop_el, "param", {"direction": "OUT", "isConfig": "false",
                                          "name": pname, "type": c_type(buf)})
        for pname, _ in cfg:
            SubElement(node, "port", {"kind": "cfg_input", "name": pname})
        for pname, buf in data_in:
            SubElement(node, "port", {"kind": "input", "name": pname,
                                      "expr": str(elements(buf)),
                                      "annotation": "NONE"})
        for pname, buf in data_out:
            SubElement(node, "port", {"kind": "output", "name": pname,
                                      "expr": str(elements(buf)),
                                      "annotation": "NONE"})
        return node

    # LOAD_INPUT / OUTPUT, named as the rest of the toolchain expects
    for n, (consumer, buf) in enumerate(eg.inputs):
        actor_node(f"LOAD_INPUT_{n}", f"load_cifar_image"
                   + ("" if c_type(buf) == "float" else "_" + c_type(buf).replace("_t", "")),
                   [("InputSize", elements(buf))], [], [("output", buf)],
                   src="Code/include/load_input.h")
        param("InputSize", elements(buf))
    for n, (producer, buf) in enumerate(eg.outputs):
        actor_node(f"OUTPUT_{n}", "print_result"
                   + ("" if c_type(buf) == "float" else "_" + c_type(buf).replace("_t", "")),
                   [("OutputSize", elements(buf))], [("input", buf)], [],
                   src="Code/include/output.h")
        param("OutputSize", elements(buf))

    # one LOAD_WEIGHTS per epoch that consumes parameters, offsets cumulative
    offset = 0
    weight_of = {}
    for nid in eg.actors:
        size = eg.weight_bytes.get(nid, 0)
        if not size:
            continue
        wid = f"LOAD_WEIGHTS_{eg.index[nid]}"
        weight_of[nid] = (wid, offset, size)
        node = SubElement(graph, "node", {"id": wid, "kind": "actor", "period": "0"})
        SubElement(node, "data", {"key": "graph_desc"}).text = \
            "Code/include/load_weights.h"
        loop_el = SubElement(node, "loop", {"name": "loadWeights"})
        for pname in ("offset", "size"):
            SubElement(loop_el, "param", {"direction": "IN", "isConfig": "true",
                                          "name": pname, "type": "int"})
        SubElement(loop_el, "param", {"direction": "OUT", "isConfig": "false",
                                      "name": "output", "type": "int8_t"})
        SubElement(node, "port", {"kind": "cfg_input", "name": "offset"})
        SubElement(node, "port", {"kind": "cfg_input", "name": "size"})
        SubElement(node, "port", {"kind": "output", "name": "output",
                                  "expr": str(size), "annotation": "NONE"})
        param("offset", offset)
        param("size", size)
        offset += size

    # the epoch actors
    for nid in eg.actors:
        data_in = [(p, b) for p, b, _ in ins[nid]]
        data_out = [(p, b) for p, b, _ in outs[nid]]
        if nid in weight_of:
            data_in = data_in + [("weights_0", {"format": "STAI_FORMAT_S8",
                                                "nbits": 8,
                                                "size_bytes": weight_of[nid][2]})]
        actor_node(eg.actor(nid), f"epoch_{eg.index[nid]}", [], data_in, data_out)

    # FIFOs
    for producer, consumer, buf in eg.fifos:
        pport = next(p for p, b, i in outs[producer]
                     if b is buf and any(pp for pp, bb, ii in ins[consumer] if bb is buf))
        cport = next(p for p, b, i in ins[consumer] if b is buf)
        SubElement(graph, "edge", {
            "kind": "fifo", "source": eg.actor(producer), "sourceport": pport,
            "target": eg.actor(consumer), "targetport": cport,
            "type": c_type(buf)})
    for n, (consumer, buf) in enumerate(eg.inputs):
        cport = next(p for p, b, i in ins[consumer] if b is buf)
        SubElement(graph, "edge", {"kind": "fifo", "source": f"LOAD_INPUT_{n}",
                                   "sourceport": "output",
                                   "target": eg.actor(consumer),
                                   "targetport": cport, "type": c_type(buf)})
    for n, (producer, buf) in enumerate(eg.outputs):
        pport = next(p for p, b, i in outs[producer] if b is buf)
        SubElement(graph, "edge", {"kind": "fifo", "source": eg.actor(producer),
                                   "sourceport": pport, "target": f"OUTPUT_{n}",
                                   "targetport": "input", "type": c_type(buf)})
    for nid, (wid, off, size) in weight_of.items():
        SubElement(graph, "edge", {"kind": "fifo", "source": wid,
                                   "sourceport": "output",
                                   "target": eg.actor(nid),
                                   "targetport": "weights_0", "type": "int8_t"})
        SubElement(graph, "edge", {"kind": "dependency", "source": f"offset_{off}",
                                   "target": wid, "targetport": "offset"})
        SubElement(graph, "edge", {"kind": "dependency", "source": f"size_{size}",
                                   "target": wid, "targetport": "size"})
    for n, (consumer, buf) in enumerate(eg.inputs):
        SubElement(graph, "edge", {"kind": "dependency",
                                   "source": f"InputSize_{elements(buf)}",
                                   "target": f"LOAD_INPUT_{n}",
                                   "targetport": "InputSize"})
    for n, (producer, buf) in enumerate(eg.outputs):
        SubElement(graph, "edge", {"kind": "dependency",
                                   "source": f"OutputSize_{elements(buf)}",
                                   "target": f"OUTPUT_{n}",
                                   "targetport": "OutputSize"})

    paths.ensure(path)
    with open(path, "w") as f:
        f.write(minidom.parseString(tostring(root)).toprettyxml(indent="  "))


def write_header(eg: EpochGraph, path: str) -> None:
    """One prototype per epoch - each has its own port count, so its own name."""
    ins = collections.defaultdict(list)
    outs = collections.defaultdict(list)
    for producer, consumer, buf in eg.fifos:
        outs[producer].append(buf)
        ins[consumer].append(buf)
    for consumer, buf in eg.inputs:
        ins[consumer].append(buf)
    for producer, buf in eg.outputs:
        outs[producer].append(buf)

    lines = [
        f"// Auto-generated by epochs_to_pisdf.py for '{eg.name}' - do not edit.",
        "//",
        "// One function per NPU epoch.  Bodies are yours to write: this is the",
        "// partitioning graph, and PREESM costs a cut from the FIFO rates here",
        "// plus the cycles in the scenario, not from anything that executes.",
        "//",
        "// An epoch maps to LL_ATON_RT_RunEpochBlock() on the target; the ports",
        "// are the activation buffers the compiler gave that epoch.",
        "#ifndef " + eg.name.upper().removesuffix("_EPOCHS").replace("-", "_").replace(".", "_") + "_EPOCHS_H",
        "#define " + eg.name.upper().removesuffix("_EPOCHS").replace("-", "_").replace(".", "_") + "_EPOCHS_H",
        "", "#include <stdint.h>", "",
        "#ifdef __cplusplus", 'extern "C" {', "#endif", "",
    ]
    for nid in eg.actors:
        args = []
        for i, buf in enumerate(ins[nid]):
            args.append(f"{c_type(buf)}* input_{i}")
        if eg.weight_bytes.get(nid):
            args.append("int8_t* weights_0")
        for i, buf in enumerate(outs[nid]):
            args.append(f"{c_type(buf)}* output_{i}")
        cyc = eg.cycles.get(nid, 0)
        lines.append(f"/* {eg.nodes[nid]['mapping']}, {cyc:,} cycles, "
                     f"macc {eg.nodes[nid]['macc']:,} */")
        lines.append(f"void epoch_{eg.index[nid]}({', '.join(args) or 'void'});")
    lines += ["", "#ifdef __cplusplus", "}", "#endif", "", "#endif", ""]
    paths.ensure(path)
    open(path, "w").write("\n".join(lines))


def write_timings(eg: EpochGraph, path: str, targets) -> None:
    """max_cycles per epoch actor - one exact number each, nothing shared."""
    rows = [(f"{eg.name}/{eg.actor(n)}", eg.cycles.get(n, 0)) for n in eg.actors]
    paths.ensure(path)
    if path.endswith(".csv"):
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Actors", *targets])
            for a, c in rows:
                w.writerow([a, *[str(c)] * len(targets)])
        return
    import xlwt
    book = xlwt.Workbook()
    sheet = book.add_sheet("Timings")
    sheet.write(0, 0, "Actors")
    for col, t in enumerate(targets, start=1):
        sheet.write(0, col, t)
    for line, (a, c) in enumerate(rows, start=1):
        sheet.write(line, 0, a)
        for col in range(1, len(targets) + 1):
            sheet.write(line, col, str(c))
    book.save(path)


def write_meta(eg: EpochGraph, path: str) -> None:
    """Per-actor mapping/cycles and per-FIFO pool - the bank view, for free."""
    meta = {
        "schema": "epoch-pisdf/1",
        "model": eg.name,
        "stats": eg.stats(),
        "warnings": eg.warnings,
        "dropped_epochs": eg.dropped,
        "actors": {eg.actor(n): {
            "epoch": eg.index[n],
            "mapping": eg.nodes[n]["mapping"],
            "cycles": eg.cycles.get(n, 0),
            "macc": eg.nodes[n]["macc"],
            "weight_bytes": eg.weight_bytes.get(n, 0),
            "nodes": [s["name"] for s in eg.nodes[n]["subgraph_nodes"]],
        } for n in eg.actors},
        "fifos": [{
            "from": eg.actor(p), "to": eg.actor(c), "buffer": b["name"],
            "bytes": b["size_bytes"], "elements": elements(b),
            "type": c_type(b), "pool": eg.pools.get(b["mpool_id"], b["mpool_id"]),
        } for p, c, b in eg.fifos],
    }
    paths.ensure(path)
    json.dump(meta, open(path, "w"), indent=1)


# ---------------------------------------------------------------------------

def convert_one(src: str, out_dir: str, targets) -> bool:
    info = load_c_info(src)
    stem = os.path.splitext(os.path.basename(src))[0]
    if stem == "network_c_info":                 # named after the build dir
        # .../<model>__<profile>/st_ai_output/network_c_info.json
        stem = os.path.basename(
            os.path.dirname(os.path.dirname(src))).split("__")[0]
    name = f"{stem}_epochs"

    eg = EpochGraph(info, name)
    s = eg.stats()

    pi = os.path.join(out_dir or paths.PI, f"{name}.pi")
    write_pi(eg, pi)
    write_header(eg, os.path.join(paths.GENERATED_INCLUDE, f"{name}.h"))
    write_timings(eg, os.path.join(paths.TIMINGS, f"{name}.xls"), targets)
    write_meta(eg, os.path.join(paths.META, f"{name}.meta.json"))

    print(f"  {stem}")
    print(f"    actors {s['actors']:4d}   fifos {s['fifos']:4d}   "
          f"weights {s['weight_MB']:.2f} MB   {s['cycles']:,} cycles")
    print(f"    depth  {s['depth']:4d}   width {s['width']:4d}   "
          f"forks {s['forks']:3d}   mapping {s['mapping']}")
    if s["dropped"]:
        print(f"    dropped {s['dropped']} empty buffer-materialisation epoch(s)")
    for w in eg.warnings:
        print(f"    [WARN] {w}")
    print(f"    -> {pi}")
    return not eg.warnings


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", metavar="SRC",
                   help="an .onnx model, or a network_c_info.json; globs work")
    p.add_argument("-o", "--out", default="",
                   help=f"directory for the .pi (default {paths.PI})")
    a = p.parse_args(argv)

    srcs = [s for pat in a.sources
            for s in (sorted(glob.glob(pat))
                      if any(c in pat for c in "*?[") else [pat])]
    missing = [s for s in srcs if not os.path.exists(s)]
    if missing:
        sys.exit(f"no such file: {missing[0]}")

    ok = all(convert_one(s, a.out, TARGETS) for s in srcs)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
