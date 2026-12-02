#!/usr/bin/env python3
"""
ONNX -> PREESM actor timings spreadsheet, measured on the STM32N6570-DK.

PREESM needs a cost per actor before it can place pipeline cuts: its
partitioner balances stages by summing actor times, so the *ratios* between
actors are what decide where the cuts land.

By default this MEASURES those costs on the board: it flashes the network,
runs it under the AiRunner validation app with the epoch controller OFF, and
reads NPU-busy cycles per epoch off the profiler.  EC-off is not a compromise
- it is the only configuration that reports per-epoch data at all (EC-on
collapses the whole network into one row), and its per-epoch cycles already
equal what an EC-ON deployment delivers, to +0.2%/+2.7% measured across five
networks, because the MCU setup the epoch controller removes is in columns the
reader discards.

    python scripts/actor_timings.py models/foo.onnx            # measures on target
    python scripts/actor_timings.py models/foo.onnx --estimate-only
    python scripts/actor_timings.py 'models/*.onnx' -o build/timings

The board is required unless --estimate-only is given, and any failure to
program or read it is fatal rather than a silent fall back: a sheet that looks
measured but is not is worse than no sheet.  --estimate-only prices epochs with
the calibrated model in npu_cost.py instead (held-out median error 4.7%).

Why not the compiler's own numbers: `stedgeai analyze` prints `max_cycles`,
which is a worst-case BOUND, not an estimate.  Measured against 11 networks it
runs 0.154x to 2.317x of reality - a 15x range that changes sign - so it cannot
rank stages.  See DOC/npu_cost_model.md.

Output matches the sheet PREESM imports: one "Timings" sheet, an "Actors"
column holding "<graph>/<ACTOR_ID>", and one column per target.  The actor ids
come from the same IR that writes the .pi, so they line up with the graph by
construction rather than by a naming convention this script would have to
keep in sync.

The cost model
--------------
Deliberately crude - a ratio is all PREESM needs:

    cost = work * PRICE[class] + fixed

`work` is MACs for conv and matmul (output elements x kernel taps x input
channels / groups), elements touched for everything else.  `PRICE` prices one
unit of work per class, and the classes differ because the memory system does:
a MAC in a blocked convolution reuses its operands and is cheap per unit, while
an elementwise pass reads and writes a whole tensor to do one comparison.  A
reshape only rewrites a descriptor, so it is nearly free; the boundary actors
are nearly all fixed cost and are charged a constant.

Parameters come from the IR rather than the raw ONNX: it already exposes them
normalised (M/K/N on a matmul, poolHeight on a pool) and, more to the point, it
carries the actor ids.  Those ids are the half that has to match the .pi
exactly, so building the IR is less work than reading ONNX attributes and then
re-deriving the numbering.

Checked against the measured x86 run in test.xls: median 1.00x, 11 of 15 actors
inside 2x, worst 4.6x.  That worst case is CONV2D_1, which does 4x the MACs of
CONV2D_0 and measured the same time because 8 input channels vectorise where 1
does not - kernel efficiency belongs to the implementation, not the op, so the
estimate keeps reporting the work actually done.  Retune PRICE for another
target; the ordering is what matters, not the scale.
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
import json as _json
import os
import re
import sys
import tempfile


from parser import parse_onnx_model, infer_tensor_shapes, \
    create_weights_file_sectioned                                  # noqa: E402
from converter import fill_IRGraph                                 # noqa: E402
from structure import ONNX_TO_OPTYPE, OpType                                       # noqa: E402
import paths                                                       # noqa: E402
import npu_cost                                                     # noqa: E402


# Work is counted in "primitive operations" (MACs, or elements touched), then
# priced per class.  The prices differ because the memory system does: a MAC in
# a blocked convolution reuses its operands and is cheap per unit, while an
# elementwise pass reads and writes a whole tensor to do one comparison and is
# bound by bandwidth.  Rounded from a measured x86 run (test.xls); retune for
# another target, the ordering is what matters.
PRICE = {
    "mac":         0.05,   # per multiply-accumulate
    "pool":        0.75,   # per element x window tap
    "elementwise": 0.25,   # per element
    "metadata":    0.002,  # a reshape rewrites a descriptor, not the data
    "copy":        2.00,   # a real move, nothing reused
}

CLASS = {
    OpType.CONV2D: "mac", OpType.CONV2D_BIAS: "mac", OpType.QLINEAR_CONV: "mac",
    OpType.MATMUL: "mac", OpType.GEMM: "mac", OpType.QLINEAR_MATMUL: "mac",

    OpType.MAXPOOL2D: "pool", OpType.AVGPOOL2D: "pool",

    OpType.RESHAPE: "metadata", OpType.FLATTEN: "metadata",
    OpType.SQUEEZE: "metadata", OpType.UNSQUEEZE: "metadata",
    OpType.SHAPE: "metadata",

    OpType.TRANSPOSE: "copy", OpType.CONCAT: "copy", OpType.SLICE: "copy",
    OpType.PAD: "copy", OpType.RESIZE: "copy", OpType.GATHER: "copy",
    OpType.LOAD_INPUT: "copy", OpType.OUTPUT: "copy",
}
# everything else - relu, the adds, quantise, softmax, batchnorm, forks - is
# one pass over its tensor
DEFAULT_CLASS = "elementwise"

# Weights are read once from a contiguous blob, far cheaper per element than a
# general copy.
CLASS.update({OpType.LOAD_WEIGHTS: "weights", OpType.SPLIT_WEIGHTS: "weights"})
PRICE["weights"] = 0.12

# Cost of streaming one weight byte in, in MAC-equivalents.  A convolution is
# only MAC-bound while its arithmetic intensity is high, and intensity here is
# exactly the output spatial area: MACs = weight_bytes x outH x outW.  So an
# early layer on a 96x96 map does ~1400 MACs per weight byte and is compute
# bound, while a deep 1x1 on a 12x12 map does ~120 and is bound by how fast its
# weights arrive.  Ignoring that is what made a 36/64 ms split look like 47/53.
#
# This is a target property, not a model property: fitted to 78 MAC-equivalents
# measured 9/16 ms split of yolodv2tiny_192 on a flash-resident MCU.  Set it to
# 0 for a host where weights sit in cache - that reproduces the pure-MAC model,
# which is what matched the x86 sheet.
WEIGHT_TRAFFIC = 78.0

# Charged per firing, before any data is touched: dispatch and port
# bookkeeping.  Without it a graph of many tiny actors reads as free and PREESM
# packs hundreds of them against one convolution.
OVERHEAD = 8

# The boundary actors are almost pure fixed cost - the reference sheet has
# OUTPUT_0 at 3424 for a ten-element tensor, and a four-element LOAD_WEIGHTS at
# 350.  Buffer and stream setup does not scale with the tensor, so it is
# charged as a constant rather than fitted to a size that does not explain it.
SETUP = {OpType.OUTPUT: 2000, OpType.LOAD_INPUT: 300, OpType.LOAD_WEIGHTS: 300}

POOL_OPS = {OpType.MAXPOOL2D, OpType.AVGPOOL2D}


def params_of(actor) -> dict:
    """{param name: value} for one actor."""
    return {param.name: param.value for _, param in actor.params}


def elements(ports) -> int:
    return sum(tensor.size for _, tensor in ports)


def weight_bytes(actor) -> int:
    """Bytes of filter data a kernel has to read, from its own parameters."""
    p = params_of(actor)
    if "CONV2D" not in actor.op_type.name and "CONV" not in actor.op_type.name:
        return 0
    groups = max(1, p.get("groups", 1))
    return (p.get("depthOutput", 1) * max(1, p.get("depthInput", 1) // groups)
            * p.get("sizeKernelHeight", 1) * p.get("sizeKernelWidth", 1))


def work_of(actor) -> tuple[int, str]:
    """
    (primitive operations, how it was counted) for one actor.

    Output elements are the base measure because that is what a kernel writes;
    the MAC and pooling kernels then multiply by the reuse factor their
    parameters imply.
    """
    p = params_of(actor)
    out = elements(actor.outputs)
    op = actor.op_type

    if op in (OpType.CONV2D, OpType.CONV2D_BIAS, OpType.QLINEAR_CONV):
        # one MAC per output element per input channel per kernel tap
        taps = p.get("sizeKernelHeight", 1) * p.get("sizeKernelWidth", 1)
        in_c = p.get("depthInput", 1)
        groups = max(1, p.get("groups", 1))
        return out * taps * max(1, in_c // groups), "MACs"

    if op in (OpType.MATMUL, OpType.GEMM, OpType.QLINEAR_MATMUL):
        if {"M", "K", "N"} <= p.keys():
            return max(1, p["M"] * p["K"] * p["N"]), "MACs"
        # no M/K/N: the contracted dimension is the flattened left operand
        # divided by the rows it covers
        inner = p.get("size1") or p.get("size") or 0
        rows = max(1, out // max(1, p.get("size2", 1)))
        return out * max(1, inner // rows), "MACs"

    if op in POOL_OPS:
        taps = p.get("poolHeight", 1) * p.get("poolWidth", 1)
        return out * max(1, taps), "elem x window"

    if op is OpType.GLOBAL_AVGPOOL:
        return max(elements(actor.inputs), out), "elements"

    if op in (OpType.LOAD_INPUT, OpType.LOAD_WEIGHTS, OpType.SPLIT_WEIGHTS):
        return max(out, elements(actor.inputs), elements(actor.weights)), "elements"

    return max(out, elements(actor.inputs)), "elements"


# =============================================================================
# running the compiler
# =============================================================================

# Both come from paths.py, which resolves the ST install from STEDGEAI_ROOT
# (default ~/STEdgeAI/4.0) so this file carries no machine-specific path.
NEURALART_JSON = paths.NEURALART_JSON
N6_SCRIPTS = paths.N6_SCRIPTS


def mpool_of(profile: str) -> str | None:
    """
    The .mpool file a profile points at, relative to STEDGEAI_ROOT.

    Recorded in the cost sidecar so a consumer can tell which memory map the
    per-actor footprints were measured under: comparing a figure measured with
    flexMEM available against a budget that excludes it is how you end up
    splitting a model that already fitted.

    Relative, not absolute, because the sidecar is a shared artefact and the
    install prefix is machine-specific noise - it leaked a home directory into
    every published cost.json.  Relative, not a basename, for the reason given
    at the return below.
    """
    import json as _json
    try:
        src = _json.loads(re.sub(r"//.*", "",
                                 open(paths.require_stedgeai()).read()))
        pool = src["Profiles"][profile].get("memory_pool", "")
    except (OSError, ValueError, KeyError):
        return None
    if not pool:
        return None
    # the full path, not the basename: my_mpools/stm32n6.mpool (2.75 MiB) and the DK
    # application's stm32n6.mpool (4.00 MiB) share a name and differ by 1.25 MiB
    full = os.path.normpath(os.path.join(N6_SCRIPTS, pool[2:])
                            if pool.startswith(".") else pool)
    # ...but anchored at the install, so the recorded value is the same on every
    # machine.  A pool from outside the install keeps its absolute path - there
    # is nothing to anchor it to, and silently returning a bare name would be
    # the ambiguity the comment above warns about.
    rel = os.path.relpath(full, paths.STEDGEAI_ROOT)
    return full if rel.startswith(os.pardir) else rel


def compile_model(model: str, out_dir: str, profile: str = "n6-allmems-O3",
                  target: str = "stm32n6", timeout: int = 1800) -> tuple:
    """
    Run `stedgeai analyze`, keeping what the timing map needs.

    (workspace, optimised_onnx).  Two things have to be forced and neither is
    on by default: `--csv-file network.csv` makes the NPU compiler write its
    per-epoch report, and running in a directory we own keeps the workspace
    (`st_ai_ws/`) rather than letting the front end clean it up.  The profile
    is copied to a temp json with that option appended so the installed
    user_neuralart.json is never edited.
    """
    import json as _json
    import subprocess

    os.makedirs(out_dir, exist_ok=True)
    source = _json.loads(re.sub(r"//.*", "",
                               open(paths.require_stedgeai()).read()))
    entry = dict(source["Profiles"][profile])
    if "--csv-file" not in entry.get("options", ""):
        entry["options"] = entry.get("options", "") + " --csv-file network.csv"
    pool = entry.get("memory_pool", "")
    if pool.startswith("."):                       # relative to the install
        entry["memory_pool"] = os.path.join(N6_SCRIPTS, pool[2:])
    patched = os.path.join(out_dir, "profile.json")
    _json.dump({**source, "Profiles": {profile: entry}}, open(patched, "w"), indent=1)

    command = ["stedgeai", "analyze", "--target", target, "-m",
               os.path.abspath(model), "--st-neural-art",
               f"{profile}@{patched}", "--no-report"]
    log = open(os.path.join(out_dir, "stedgeai.log"), "w")
    result = subprocess.run(command, cwd=out_dir, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, timeout=timeout)
    log.close()
    if result.returncode != 0:
        raise SystemExit(f"stedgeai failed ({result.returncode}); see "
                         f"{os.path.join(out_dir, 'stedgeai.log')}")

    workspace = os.path.join(out_dir, "st_ai_ws", "neural_art__network")
    output = os.path.join(out_dir, "st_ai_output")
    reports = [f for f in os.listdir(output) if f.endswith("_Q.json")]
    if not reports:
        raise SystemExit("the compiler produced no _Q.json to read")
    return workspace, os.path.join(output, reports[0])


# =============================================================================
# real timings, from the NPU compiler
# =============================================================================

def stedgeai_cycles(workspace: str) -> dict:
    """
    {epoch: max_cycles} from the NPU compiler's own per-epoch report.

    Needs `--csv-file network.csv` on the neural-art options and the workspace
    kept (KEEP_BUILD).  These are the compiler's cycle counts for the epochs it
    actually built, which is the thing an analytic model cannot reach: measured
    across yolodv2tiny_192 they run from 0.01 to 2.5 cycles per MAC, a 240x
    spread that no formula over op parameters will reproduce.
    """
    import csv as _csv
    path = os.path.join(workspace, "network.csv")
    rows = list(_csv.DictReader(open(path)))
    if not rows:
        return {}
    column = next(c for c in rows[0] if c.strip() == "max (cycles)")
    return {int(r["epochs"].strip()): float(r[column])
            for r in rows if r["epochs"].strip().isdigit()}


def stedgeai_epochs(workspace: str) -> dict:
    """
    {epoch: [compiler node names]} from the scheduling graph the compiler drops
    in its workspace.  This is the only artefact that says which nodes an epoch
    covers - c_info.json's `original_nodes` is empty and the log's Details
    column is blank.
    """
    path = os.path.join(workspace, "tmp_s.dot")
    text = open(path).read()
    pattern = (r'subgraph cluster_(\d+)_nodes \{ label="nodes "; '
               r'peripheries=0;\s*([^}]*)\}')
    return {int(m.group(1)): [n.strip() for n in m.group(2).split(";") if n.strip()]
            for m in re.finditer(pattern, text)}


def mangle(name: str) -> str:
    """The compiler's spelling of an ONNX tensor name: non-identifier -> _."""
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def manglings(name: str) -> set:
    """
    Every spelling the compiler might use for one ONNX tensor name.

    Two are needed because the compiler is not consistent about the ":0" suffix
    a TensorFlow export puts on tensor names.  `mangle` turns the colon into an
    underscore, giving `..._Relu_0`, but _Q.json spells the same tensor
    `..._Relu0` with the colon simply gone.  A PyTorch export has no colons, so
    for a long time only the first spelling mattered and every epoch of
    st_yololcv1_224 came back unmapped - 0% of cycles, a whole timing sheet
    filled by the analytic fallback with nothing saying so.
    """
    return {mangle(name), mangle(name.replace(":", ""))}


def original_nodes(q_json: str, model_path: str) -> dict:
    """
    {compiler node name: original ONNX node name}, from the compiler's own
    record rather than from matching shapes or positions.

    The NPU compiler rewrites the graph before scheduling it - fusing Q/DQ,
    hoisting pads, renaming everything to Conv2D_4 - and reports the result as
    the *_OE_*.onnx.  That file is an output, not an input: feeding it back to
    stedgeai maps every epoch to software.  So the original model stays the
    thing we convert, and the epoch timings have to be carried back onto it.

    `_Q.json`'s `nodes` section is what makes that exact.  Each rewritten node
    lists the original tensor names it came from, with "/" and "." mangled to
    "_".  Indexing the original graph forward - every tensor's mangled name to
    the node that produces it - turns that into a lookup with nothing to guess.
    Nodes the front end invented say so, with `__FE_GENERATED__`, and are
    simply absent here.

    EVERY resolving candidate is returned, not just the first.  Which one is the
    node itself varies by exporter: a PyTorch export lists the conv's own output
    first, while a TF/Keras one can list the DequantizeLinear feeding it - and
    that DQ is deleted by fold_qdq, so a single first-match answer left every
    epoch of st_yololcv1_224 unmapped (0% of cycles).  The caller knows which
    names survived as actors, so it does the choosing.
    """
    import json as _json
    import onnx

    model = onnx.load(model_path)
    produced_by = {}
    for node in model.graph.node:
        for tensor in node.output:
            for spelling in manglings(tensor):
                produced_by.setdefault(spelling, node.name)

    out = {}
    for name, info in _json.load(open(q_json)).get("nodes", {}).items():
        names = info.get("names") or []
        if names == ["__FE_GENERATED__"]:
            continue
        origins = []
        for candidate in names:
            for spelling in manglings(candidate):
                origin = produced_by.get(spelling)
                if origin and origin not in origins:
                    origins.append(origin)
        if origins:
            out[name] = origins
    return out


def resolve_node(name: str, table: dict):
    """
    The original node names a compiler node belongs to, as a list.

    One layer becomes several compiler nodes - `Conv2D_7` turns into
    `Conv2D_7_subm_0`, `_ca_pipe_1`, `_off_bias_42` - so the longest prefix
    that is a known node is the one it came from.  Matching on the longest
    prefix avoids keeping a catalogue of the compiler's suffixes, which is
    documented nowhere.
    """
    parts = name.split("_")
    for size in range(len(parts), 0, -1):
        hit = table.get("_".join(parts[:size]))
        if hit is not None:
            return hit
    return []


# ---------------------------------------------------------------------------
# Where an epoch's cycles come from
#
# Two sources, and the default is the board.
#
#   on target (default)   npu_cost.target_epoch_cycles() - flash the network,
#                         run it, read NPU-busy cycles per epoch off the
#                         profiler.  These already equal what an EC-ON
#                         deployment delivers, to +0.2%/+2.7% measured over
#                         five networks, so nothing is applied to them.
#
#   --estimate-only       npu_cost.predicted_epoch_cycles() - the calibrated
#                         two-variable model, max(1.04*compute_cycles,
#                         2.62*octoFlash_read_bytes), held-out median error
#                         4.7%.
#
# What used to be here was the compiler's own `max_cycles` scaled by a pair of
# constants (0.479 weight-bound / 0.876 compute-bound) fitted to three stage
# measurements of one model.  It is gone because the on-target campaign of
# 2026-10-16 (11 networks, 695 epochs, DOC/npu_cost_model.md) showed
# max_cycles/measured spans 0.154x-2.317x - a 15x range that changes SIGN:
# pessimistic for networks that fit on chip, wildly optimistic for ones that
# spill to hyperRAM.  No scalar pair can correct that, and the three points it
# was fitted on all came from the same model.
#
# max_cycles is still used as a last resort inside predicted_epoch_cycles, for
# hyperRAM-touching epochs only, where nothing better exists.


def unique_by_optype(graph) -> dict:
    """
    {compiler op-type prefix: actor name} for op types the graph has exactly one
    of.

    A last resort for compiler nodes _Q.json does not record at all.  It happens:
    on mobilenetv2_article_224_qdq_int8 the classifier Gemm is absent from the
    `nodes` section, and that one epoch is 24.7% of the model's cycles - a
    quarter of the cost silently falling back to the analytic estimate.

    Safe only because of the uniqueness test.  The compiler names its nodes
    `<OpType>_<n>` (Gemm_209, Conv2D_4, MaxPool_32), so the prefix gives the
    operator; when the graph holds exactly one actor of that operator there is
    nothing to choose between and no ordering to guess.  A model with 52
    convolutions gets no Conv entry here, which is the point - an ambiguous
    match would be worse than no match.
    """
    by_type = {}
    for actor in graph.actors:
        if actor.name:
            by_type.setdefault(actor.op_type, []).append(actor.name)
    unique = {op: names[0] for op, names in by_type.items() if len(names) == 1}

    out = {}
    for prefix, op in ONNX_TO_OPTYPE.items():
        if op in unique:
            out[prefix] = unique[op]
    return out


def measured(graph, workspace: str, q_json: str, model_path: str,
             cycles: dict) -> tuple:
    """
    ({actor: cycles}, coverage) from per-epoch cycle counts, carried back onto
    the actors of the *original* model.

    `cycles` is {epoch index: cycles} and comes from either the board or the
    calibrated model - see "Where an epoch's cycles come from" above.  Keyed
    the same way by both: the profiler's `EpochBlock_k`, the compiler's
    `epoch_k` in c_info, the `epochs` column of network.csv and tmp_s.dot's
    `cluster_k` all agree on k (verified 56/56 on mobilenetv2_article).

    An epoch's cycles are shared equally between the distinct actors it
    covers, because the compiler reports one number per epoch and breaks it
    down no further.  Where one convolution is split across several epochs the
    parts are summed back onto that actor, so the split is priced - which a
    per-layer model cannot do.
    """
    to_original = original_nodes(q_json, model_path)
    by_name = {a.name: a.unique_name for a in graph.actors if a.name}
    epochs = stedgeai_epochs(workspace)
    fallback = unique_by_optype(graph)

    out, seen = {}, 0.0
    for epoch, names in epochs.items():
        cost = cycles.get(epoch, 0.0)
        if not cost:
            continue
        # A compiler node can name several original nodes; take the ones that
        # are still actors, since fold_qdq deletes the Q/DQ some of them name.
        actors = {by_name[o] for n in names
                  for o in resolve_node(n, to_original) if o in by_name}
        if not actors:
            # Nothing recorded for this epoch: fall back to the op type, but
            # only where it identifies a single actor.  See unique_by_optype.
            actors = {by_name[fallback[m.group(0).lower()]]
                      for n in names
                      for m in [re.match(r"[A-Za-z]+", n)]
                      if m and m.group(0).lower() in fallback
                      and fallback[m.group(0).lower()] in by_name}
        if not actors:
            continue
        seen += cost
        for actor in actors:
            out[actor] = out.get(actor, 0.0) + cost / len(actors)
    total = sum(cycles.values()) or 1.0
    return out, seen / total


# converter._generate_actor_node writes these as PREESM special nodes rather
# than actors, and a special node takes no timing from the scenario.  Mirrored
# from there rather than guessed, so a row never names something the .pi does
# not contain as kind="actor".
NOT_ACTORS = {OpType.SPLIT_WEIGHTS, OpType.BROADCAST}


def estimate(graph, scale: float = 1.0, real=None) -> list:
    """
    [{actor, op, work, basis, cost, source}] for every timed actor.

    With `real` (the compiler's cycles per actor) those numbers are used
    directly and the analytic model only fills the gaps - the Q/DQ and reshape
    glue the NPU never gave an epoch to.  The fallbacks are rescaled so the
    analytic total over the actors that *do* have cycles equals their real
    total, keeping one unit across the sheet instead of mixing cycles with
    arbitrary points.
    """
    rows = []
    for actor in graph.actors:
        if actor.op_type in NOT_ACTORS:
            continue
        work, basis = work_of(actor)
        price = PRICE[CLASS.get(actor.op_type, DEFAULT_CLASS)]
        fixed = OVERHEAD + SETUP.get(actor.op_type, 0)
        traffic = weight_bytes(actor) * WEIGHT_TRAFFIC * price
        cost = max(1, round((work * price + traffic + fixed) * scale))
        rows.append({"actor": actor.unique_name, "source": "model",
                     "op": actor.op_type.name,
                     "work": work, "basis": basis, "cost": cost})

    if real:
        matched = [r for r in rows if r["actor"] in real]
        analytic = sum(r["cost"] for r in matched) or 1.0
        ratio = sum(real[r["actor"]] for r in matched) / analytic
        for row in rows:
            if row["actor"] in real:
                row["cost"] = max(1, round(real[row["actor"]]))
                row["source"] = "compiler"
            else:
                row["cost"] = max(1, round(row["cost"] * ratio))
    return rows


def build_graph(model_path: str, graph_name: str, fold_qdq: bool):
    """The same IR the .pi is written from, so the actor ids agree."""
    model_data = parse_onnx_model(model_path)
    shapes = infer_tensor_shapes(model_data["model"], model_data["initializers"])
    # fill_IRGraph needs weight offsets, and the only way to get them is to
    # write the binary; it is not wanted here, so it goes to a temp file.
    with tempfile.TemporaryDirectory() as tmp:
        offsets = create_weights_file_sectioned(
            model_data["initializers"], os.path.join(tmp, "weights.bin"))
        return fill_IRGraph(model_data, shapes, offsets, 0, graph_name,
                            fold_qdq=fold_qdq)


# The target column header in the sheet.  PREESM matches rows by it, so it has
# to equal the operator type in the .scenario - "x86" for the 4CoresX86 archi
# this repo partitions against.
TARGETS = ["x86"]


def write_xls(rows, path, graph_name, targets) -> None:
    import xlwt
    book = xlwt.Workbook()
    sheet = book.add_sheet("Timings")
    sheet.write(0, 0, "Actors")
    for column, target in enumerate(targets, start=1):
        sheet.write(0, column, target)
    for line, row in enumerate(rows, start=1):
        sheet.write(line, 0, f"{graph_name}/{row['actor']}")
        for column in range(1, len(targets) + 1):
            # PREESM reads these as text, the way the reference sheet stores them
            sheet.write(line, column, str(row["cost"]))
    book.save(path)


def write_xlsx(rows, path, graph_name, targets) -> None:
    import openpyxl
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Timings"
    sheet.append(["Actors", *targets])
    for row in rows:
        sheet.append([f"{graph_name}/{row['actor']}",
                      *[str(row["cost"])] * len(targets)])
    book.save(path)


def write_csv(rows, path, graph_name, targets) -> None:
    import csv
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Actors", *targets])
        for row in rows:
            writer.writerow([f"{graph_name}/{row['actor']}",
                             *[row["cost"]] * len(targets)])


WRITERS = {"xls": write_xls, "xlsx": write_xlsx, "csv": write_csv}


def has_qdq(model_path: str) -> bool:
    """Whether the model carries Q/DQ pairs, so folding them is the right call."""
    import onnx
    return any(n.op_type in ("QuantizeLinear", "DequantizeLinear")
               for n in onnx.load(model_path).graph.node)


def cached_build(model_path: str, stem: str, profile: str, recompile: bool):
    """
    (workspace, q_json) for a model, compiling only when needed.

    A compile costs about a minute, and nothing about it changes unless the
    model or the profile does - so the build lives under build/stedgeai/<model>
    and is reused when it is newer than the model.  --recompile forces it.
    """
    out_dir = os.path.join(paths.STEDGEAI, f"{stem}__{profile}")
    workspace = os.path.join(out_dir, "st_ai_ws", "neural_art__network")
    output = os.path.join(out_dir, "st_ai_output")
    reports = (sorted(f for f in os.listdir(output) if f.endswith("_Q.json"))
               if os.path.isdir(output) else [])

    fresh = (reports and os.path.isdir(workspace)
             and os.path.getmtime(os.path.join(output, reports[0]))
             >= os.path.getmtime(model_path))
    if fresh and not recompile:
        print(f"  reusing {out_dir}")
        return workspace, os.path.join(output, reports[0])

    print(f"  compiling -> {out_dir}")
    return compile_model(model_path, out_dir, profile)


def convert_one(model_path: str, out_path: str, profile: str,
                recompile: bool, *, estimate_only: bool = False,
                port: str = None, build_config: str = "N6-DK",
                skip_load: bool = False) -> bool:
    """One model: time it, write the sheet, report.  True when it worked."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    # The graph name is the model stem, which is what main.py names the .pi.
    # PREESM matches each row by "<graph>/<ACTOR>", so these have to agree.
    name = stem
    fold = has_qdq(model_path)          # what PREESM needs; not a choice

    workspace, q_json = cached_build(model_path, stem, profile, recompile)
    out_root = os.path.dirname(os.path.dirname(workspace))
    c_info = os.path.join(out_root, "st_ai_output", "network_c_info.json")
    network_c = os.path.join(out_root, "st_ai_output", "network.c")

    if estimate_only:
        cycles = npu_cost.predicted_epoch_cycles(c_info)
        print(f"  estimated {len(cycles)} epoch(s) from the calibrated model "
              f"(median error 4.7%, p90 59% - profile on target to do better)")
        origin = "model"
    else:
        # The board is the default, and a failure here is fatal rather than a
        # silent fall back to the estimate: a sheet that looks measured but is
        # not is worse than no sheet.
        report = os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}__ec_off.txt")
        expect = set(npu_cost.epoch_features(c_info))
        cycles = npu_cost.target_epoch_cycles(
            network_c, report, port=port, build_config=build_config,
            load=not skip_load,
            load_log=os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}.load.log"),
            expect_epochs=expect)
        print(f"  measured {len(cycles)} epoch(s) on target, "
              f"{sum(cycles.values())/1e6:.3f} Mcycles -> {report}")
        origin = "target"

    graph = build_graph(model_path, name, fold)
    real, coverage = measured(graph, workspace, q_json, model_path, cycles)
    print(f"  {origin} cycles on {len(real)} actor(s), "
          f"{coverage:.1%} of epoch cycles mapped")

    # estimate() fills the actors no epoch covered - the Q/DQ and reshape glue -
    # rescaled so its total over the mapped actors matches their real cycles.
    rows = estimate(graph, 1.0, real)
    if not rows:
        print(f"  no actors in {stem}")
        return False

    if os.path.isdir(out_path) or not os.path.splitext(out_path)[1]:
        os.makedirs(out_path, exist_ok=True)
        out_path = os.path.join(out_path, f"{stem}.xls")
    paths.ensure(out_path)
    WRITERS[os.path.splitext(out_path)[1].lstrip(".") or "xls"](
        rows, out_path, name, TARGETS)

    total = sum(r["cost"] for r in rows)
    from_real = sum(r["cost"] for r in rows if r["source"] == "compiler")
    print(f"  {len(rows)} actors, {from_real / total:.0%} of the cost from the "
          f"{origin} -> {out_path}")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", metavar="MODEL",
                        help="ONNX file(s); a shell glob works")
    parser.add_argument("-o", "--out", default=paths.TIMINGS,
                        help="output file, or a directory to fill "
                             f"(default: {paths.TIMINGS})")
    parser.add_argument("--recompile", action="store_true",
                        help="ignore a cached build under build/stedgeai")
    parser.add_argument("--profile", default="n6-allmems-O3",
                        help="neural-art memory profile")
    parser.add_argument("--estimate-only", action="store_true",
                        help="do not touch the board; price epochs with the "
                             "calibrated model instead (median error 4.7%%, "
                             "p90 59%%). The default measures on target.")
    parser.add_argument("--port", metavar="DEV",
                        help="serial port of the DK (default: autodetect "
                             "/dev/ttyACM*)")
    parser.add_argument("--build-config", default="N6-DK",
                        choices=npu_cost.BUILD_CONFIGS,
                        help="validation-app build config (default: N6-DK)")
    parser.add_argument("--skip-load", action="store_true",
                        help="profile whatever is already running instead of "
                             "flashing; only safe when the board already holds "
                             "this exact network")
    args = parser.parse_args(argv)

    models = [m for pattern in args.models
              for m in (sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[")
                        else [pattern])]
    missing = [m for m in models if not os.path.exists(m)]
    if missing:
        sys.exit(f"no such model: {missing[0]}")
    if not models:
        sys.exit("no model matched")
    if len(models) > 1 and os.path.splitext(args.out)[1]:
        sys.exit(f"{len(models)} models but --out is a file; give a directory")

    failures = []
    for index, model in enumerate(models, start=1):
        if len(models) > 1:
            print(f"\n[{index}/{len(models)}] {os.path.basename(model)}")
        try:
            if not convert_one(model, args.out, args.profile, args.recompile,
                               estimate_only=args.estimate_only, port=args.port,
                               build_config=args.build_config,
                               skip_load=args.skip_load):
                failures.append(model)
        except npu_cost.TargetError as exc:
            # Not recoverable and not per-model: if the board is unusable it
            # will be unusable for the next model too, and quietly writing
            # estimated sheets under a measured-looking name is the one
            # outcome worth refusing outright.
            sys.exit(f"\n  TARGET ERROR: {exc}\n\n"
                     "  Fix the board, or re-run with --estimate-only to use "
                     "the calibrated model instead.")
        except SystemExit as exc:
            print(f"  FAILED: {exc}")
            failures.append(model)

    if len(models) > 1:
        print(f"\n  {len(models) - len(failures)}/{len(models)} written")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
