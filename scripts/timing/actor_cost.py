#!/usr/bin/env python3
"""
Per-actor NPU cost and memory, from the ST Edge AI build artefacts.

Writes build/meta/<model>.cost.json beside the .meta.json that main.py already
emits, keyed by the SAME <ACTOR_ID> strings, so the two sidecars can be joined
without guessing.  Carries two things:

  * cycles, split into a part that scales with output rows and a part that
    does not (see below)
  * memory, as ST Edge AI actually allocated it - per-actor weight and output
    bytes, and the peak live activation set while that actor runs

No board is needed: everything is read out of a completed `stedgeai analyze`
run.  (The build itself needs the card on this install, but re-reading one
does not.)

Which memory map, and what this cannot tell you
-----------------------------------------------
A. `n6-nohyper` is built first (the DK map with hyperRAM zeroed: 4.00 MiB for
   activations, weights in flash).  Fits -> the model needs no split and those
   packed numbers are the ones to use.  Does not fit -> `total bytes left
   unallocated=N` says by how much, and the permissive map supplies the figures.
   Either way it lands in the sidecar's `fit` block.
B. Nothing builds -> `--surrogate` scales from a lower resolution, which is
   legitimate because the inflation factor is exactly constant in resolution.
   See the block above calibrate_from_surrogate().

C. STILL TO DO - and mandatory before any split is deployed.  EVERYTHING here
   describes the UNSPLIT graph.  ST re-runs and re-allocates per stage, so the
   temporaries that make a measurement 3.9x the graph's own estimate may halve,
   persist per band, or vanish once a conv is split into bands.  Nothing in the
   whole-model numbers predicts which.  The loop that closes it:

       split -> export stage ONNX -> build each stage -> still over budget? re-split

   `v2_v3/` already does this for pipeline cuts; it has never been run on a
   spatial split, because the graph rewrite does not exist yet.  A and B answer
   "does this need splitting, and roughly how much".  Only C answers "does the
   split actually fit".  See DOC/STATUS.md.

Why three numbers instead of the compiler's max_cycles
------------------------------------------------------
A consumer that prices "what does one more output row cost" has to scale the
parts that depend on H*W and hold fixed the part that does not.  max_cycles
conflates them.  Measured across ladder_{milli,tiny}_{192..352}__dk, a 3.37x
OPS sweep moves `epoch compute (cyles)` by 3.30x but `max (cycles)` by only
1.69-2.04x, because octoFlash read cycles are flat to within 1%: a weight is
fetched once whatever the resolution.  So:

    compute_cycles       scales with output rows
    act_mem_cycles       scales with output rows
    weight_fetch_cycles  does NOT - hold it fixed

Nor can a per-op-type table replace this.  Per-epoch efficiency spans 0.2-578
ops/cycle; a single global ops/cycle constant has median error 33-61% and p90
~99%.  The tiers track which accelerator engages (CONV_ACC_V2, ACTIV_ACC_V2,
ARITH_ACC_V2), not the op type, so the numbers have to be read out of a build.

WHAT THIS PARSES, AND WHICH PART OF IT
--------------------------------------
Everything comes from one stedgeai run directory, build/stedgeai/<run>/.
All four files are compiler output; none of it is measured on the board, and
none of it is computed by this script.

1. st_ai_ws/neural_art__network/network.csv      - one row per epoch
     column 'epochs'                 the epoch index k
     column 'epoch compute (cyles)'  -> compute_cycles        (sic: compiler's typo)
     column 'octoFlash (cycles)'     -> weight_fetch_cycles
     max over the remaining '<pool> (cycles)' columns
       (npuRAM3-6, cpuRAM1-2, hyperRAM, flexMEM, npuCache,
        vencRAM, xSPI3, sdRAM)       -> act_mem_cycles
     The max rather than the sum because the ports run concurrently, and
     octoFlash is excluded because it is the weight term above.

2. st_ai_output/network_c_info.json  - graphs[0].nodes, entries named epoch_k
     .macc                           per-epoch MAC count (cross-check + split)
     .subgraph_nodes[].attributes.HWUnit
                                     which accelerator ran each fused piece

2b. st_ai_output/network_c_info.json  - `buffers`, one entry per allocated buffer
     .size_bytes                     its size
     .mpool_id                       which pool it landed in (-> memory_pools)
     .is_param                       True for weights, False for activations
     .epochs {start, end}            the epoch range it is live across

     This is the allocator's own liveness, buffer reuse included, so the peak
     live set does NOT have to be re-derived by walking the graph.  Checked on
     ladder_milli_352__dk: peak activation live set 3267 kB at epoch 4, against
     3834 kB the allocator reserved across its pools (0.85x - reserved is the
     high-water mark after reuse, so it is the larger of the two).

3. st_ai_ws/neural_art__network/tmp_s.dot        - via actor_timings.stedgeai_epochs
     subgraph cluster_k_nodes        the compiler node names epoch k covers.
     This is the ONLY artefact that says so: c_info's `original_nodes` is
     empty and the build log's Details column is blank.

4. st_ai_output/*_Q.json             - via actor_timings.original_nodes
     .nodes[*].names                 the original ONNX tensor names each
     rewritten compiler node came from, which is what carries an epoch back
     onto the actors of the model we actually convert.

HOW AN EPOCH'S CYCLES ARE SPLIT BETWEEN THE ACTORS IT COVERS
------------------------------------------------------------
Proportional to MAC-bearing work, not equally.  On ladder_milli_352__dk, 106
of 107 MAC-bearing epochs fuse several nodes, but almost always as one Conv
plus pointwise ops (Add, Swish, Sigmoid, Sub) that carry no MACs.  Those fused
ops scale with the same output rows as their Conv, so their cost belongs
inside the Conv's number - which is what MAC-proportional attribution does.

The spec for this script said to weight by each covered node's `macc`.  That
field is present but **zero in all 1104 subgraph_nodes** of that build (only
the epoch-level `macc` is populated), so it cannot carry the split.  The
equivalent signal in the same file is `attributes.HWUnit`: the MAC-bearing
piece is the one on CONV_ACC_V2 or POOL_ACC_V2.  Checked on the same build,
105 of 107 MAC-bearing epochs hold exactly one conv-unit actor beside
arith/activation ones, so this reproduces the intended attribution.

Fallbacks, in order: MAC-unit actors if any; otherwise an equal share among
the covered actors (an epoch with no MACs anywhere).  Where one actor spans
several epochs the parts are summed, so a split convolution is priced whole.

    python scripts/timing/actor_cost.py models/foo.onnx
    python scripts/timing/actor_cost.py 'models/*.onnx' --run build/stedgeai/<run>
"""
from __future__ import annotations

# --- import bootstrap -------------------------------------------------------
import os as _os, sys as _sys
_S = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_S] + [e.path for e in _os.scandir(_S)
                        if e.is_dir() and e.name[0] not in "._"]
# ----------------------------------------------------------------------------

import argparse
import csv
import glob
import json
import os
import re
import sys

import paths                                                       # noqa: E402
import actor_timings as at                                         # noqa: E402

# The accelerators that do multiply-accumulate work.  Everything else fused
# into an epoch (ARITH_ACC_V2, ACTIV_ACC_V2, NULL_UNIT) is pointwise and
# carries no MACs, so it is not what an epoch's cycles should be charged to.
MAC_UNITS = ("CONV_ACC_V2", "POOL_ACC_V2")

# network.csv has a '<pool> (cycles)' column per memory port.  octoFlash is
# the weight term and is reported separately; the rest are activation traffic.
ACT_POOLS = ("npuRAM6", "npuRAM5", "npuRAM4", "npuRAM3", "cpuRAM2", "cpuRAM1",
             "flexMEM", "npuCache", "vencRAM", "xSPI3", "sdRAM", "hyperRAM")


class SourceError(RuntimeError):
    """A build artefact is missing, malformed, or disagrees with the model."""


def epoch_costs(workspace: str) -> dict[int, dict]:
    """
    {epoch: {compute_cycles, weight_fetch_cycles, act_mem_cycles}} from
    network.csv.  See the module docstring for which columns these are.
    """
    path = os.path.join(workspace, "network.csv")
    if not os.path.exists(path):
        raise SourceError(f"no network.csv at {path}")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("epochs") or "").strip()
            if not key.isdigit():
                continue
            num = lambda c: float((row.get(c) or "0").strip() or 0)   # noqa: E731
            out[int(key)] = {
                "compute_cycles":      int(num("epoch compute (cyles)")),
                "weight_fetch_cycles": int(num("octoFlash (cycles)")),
                "act_mem_cycles":      int(max(num(f"{p} (cycles)")
                                               for p in ACT_POOLS)),
            }
    if not out:
        raise SourceError(f"{path} held no epoch rows")
    return out


def epoch_macc_and_units(c_info_path: str) -> dict[int, dict]:
    """{epoch: {macc, mac_nodes}} from c_info, where mac_nodes are the names
    of the fused pieces that ran on a MAC-bearing accelerator."""
    if not os.path.exists(c_info_path):
        raise SourceError(f"no network_c_info.json at {c_info_path}")
    ci = json.load(open(c_info_path))
    out = {}
    for nd in ci["graphs"][0]["nodes"]:
        name = nd.get("name", "")
        if not name.startswith("epoch_"):
            continue
        mac_nodes = [s.get("name", "") for s in nd.get("subgraph_nodes", [])
                     if s.get("attributes", {}).get("HWUnit", "").split()[:1]
                     and s["attributes"]["HWUnit"].split()[0] in MAC_UNITS]
        out[int(name.split("_", 1)[1])] = {"macc": int(nd.get("macc", 0) or 0),
                                           "mac_nodes": mac_nodes}
    if not out:
        raise SourceError(f"{c_info_path} declared no epoch_* nodes")
    return out


# An epoch may legitimately cover nothing the original model contains: the
# compiler inserts its own requantize/identity glue and a __NN__RETURN__ sink,
# and those carry an "_inserted_id<N>" suffix it stamps on everything it
# invents.  Dropping their cycles silently is wrong, and failing on them makes
# the script unusable on every real model, so the test is WHAT went
# unattributed, not how much.
#
# A share threshold does not work here: on fdmobilenet the single inserted
# Identity at the network entry is a pure layout copy (compute 0, weights 0,
# act 211,680) and is 12.73% of a 1.66M-cycle model, while on
# ladder_milli_352__dk the same class of glue is 0.79% of a 50M-cycle one.
# Both are the same thing; only the model size differs.
GLUE = re.compile(r"_inserted_id\d+$|^__NN__|^__FE_GENERATED__")


def epoch_memory(c_info_path: str) -> tuple[dict, dict]:
    """
    ({epoch: {tier: live activation bytes}}, {buffer_name: (bytes, is_param)})
    from c_info's `buffers`.

    A buffer is live for every epoch in its [start, end] range, so summing the
    live ones per epoch gives the footprint while that epoch runs - which is
    the number the spatial split has to keep under the per-PE budget.
    """
    ci = json.load(open(c_info_path))
    pools = {p["id"]: p["name"] for p in ci.get("memory_pools", [])}
    live: dict[int, dict] = {}
    owned: dict[str, tuple] = {}
    for b in ci.get("buffers", []):
        rng = b.get("epochs") or {}
        name = pools.get(b["mpool_id"], "?")
        tier = next((t for t in TIERS if name.startswith(t)), None)
        if tier is None:                       # a virtual pool spanning several
            tier = next((t for t in TIERS if t in name), "other")
        owned[b.get("name", "")] = (b["size_bytes"], bool(b["is_param"]))
        if b["is_param"] or "start" not in rng:
            continue                           # weights are not the live set
        for e in range(int(rng["start"]), int(rng["end"]) + 1):
            live.setdefault(e, {})
            live[e][tier] = live[e].get(tier, 0) + b["size_bytes"]
    return live, owned


TIERS = ("npuRAM", "cpuRAM", "flexMEM", "npuCache", "hyperRAM", "octoFlash")


def attribute(graph, workspace: str, q_json: str, model_path: str,
              costs: dict, info: dict, live: dict,
              strict: bool = True) -> tuple[dict, float]:
    """
    ({actor_id: {compute_cycles, weight_fetch_cycles, act_mem_cycles, macc,
                 epochs}}, coverage) - each epoch's three costs charged to the
    actors it covers, MAC-bearing ones first.  See the docstring for the rule.

    `coverage` is the share of epoch cycles that reached an actor.
    """
    to_original = at.original_nodes(q_json, model_path)
    by_name = {a.name: a.unique_name for a in graph.actors if a.name}
    epochs = at.stedgeai_epochs(workspace)
    fallback = at.unique_by_optype(graph)

    def resolve(names):
        hit = {by_name[o] for n in names
               for o in at.resolve_node(n, to_original) if o in by_name}
        if hit:
            return hit
        # Same last resort actor_timings uses: the op type, but only where it
        # names a single actor.  Keeps exporters whose _Q.json lists a deleted
        # DequantizeLinear from leaving a whole epoch unattributed.
        return {by_name[fallback[m.group(0).lower()]]
                for n in names for m in [re.match(r"[A-Za-z]+", n)]
                if m and m.group(0).lower() in fallback
                and fallback[m.group(0).lower()] in by_name}

    out: dict[str, dict] = {}
    seen_cyc = drop_cyc = 0.0
    dropped: list[str] = []
    for epoch, names in sorted(epochs.items()):
        cost = costs.get(epoch)
        if cost is None:
            continue
        if not any(cost[k] for k in
                   ("compute_cycles", "weight_fetch_cycles", "act_mem_cycles")):
            continue                      # an epoch the compiler priced at zero
        weight = max(cost["compute_cycles"], cost["weight_fetch_cycles"],
                     cost["act_mem_cycles"])
        covered = resolve(names)
        if not covered:
            drop_cyc += weight
            real = [n for n in names if not GLUE.search(n)]
            dropped.append((epoch, names, real))
            continue
        seen_cyc += weight

        meta = info.get(epoch, {"macc": 0, "mac_nodes": []})
        charged = resolve(meta["mac_nodes"]) & covered if meta["mac_nodes"] else set()
        targets = charged or covered       # MAC-bearing first; else equal share
        share = 1.0 / len(targets)
        for actor in targets:
            rec = out.setdefault(actor, {"compute_cycles": 0,
                                         "weight_fetch_cycles": 0,
                                         "act_mem_cycles": 0,
                                         "macc": 0, "epochs": [],
                                         "peak_live_bytes": 0,
                                         "peak_live_epoch": None,
                                         "peak_live_by_pool": {}})
            here = live.get(epoch, {})
            tot_live = sum(here.values())
            if tot_live > rec["peak_live_bytes"]:
                rec["peak_live_bytes"] = tot_live
                rec["peak_live_epoch"] = epoch
                rec["peak_live_by_pool"] = dict(here)
            rec["compute_cycles"]      += cost["compute_cycles"] * share
            rec["weight_fetch_cycles"] += cost["weight_fetch_cycles"] * share
            rec["act_mem_cycles"]      += cost["act_mem_cycles"] * share
            rec["macc"]                += meta["macc"] * share
            rec["epochs"].append(epoch)

    for rec in out.values():
        for k in ("compute_cycles", "weight_fetch_cycles", "act_mem_cycles", "macc"):
            rec[k] = int(round(rec[k]))
        rec["epochs"] = sorted(set(rec["epochs"]))

    total = seen_cyc + drop_cyc
    coverage = seen_cyc / total if total else 0.0
    broken = [(e, real) for e, _n, real in dropped if real]
    if dropped:
        print(f"  {len(dropped)} epoch(s) covered no actor "
              f"({100 * (1 - coverage):.2f}% of cycles), all compiler-inserted glue"
              if not broken else
              f"  {len(dropped)} epoch(s) covered no actor "
              f"({100 * (1 - coverage):.2f}% of cycles)")
    if broken:
        detail = "; ".join(f"epoch {e}: {', '.join(r[:3])}" for e, r in broken[:4])
        msg = (f"{len(broken)} epoch(s) name real model nodes that resolved to no "
               f"actor - {detail}"
               + (" ..." if len(broken) > 4 else "")
               + f". That is a broken epoch->actor mapping ({100 * coverage:.1f}% "
                 "of cycles attributed), not compiler glue.")
        if strict:
            raise SourceError(msg)
        print(f"  WARNING: {msg}", file=sys.stderr)
    return out, coverage


def check_against_meta(actors: dict, meta_path: str, strict: bool = True):
    """Every actor id written here must exist in the .meta.json sidecar."""
    if not os.path.exists(meta_path):
        raise SourceError(f"no sidecar at {meta_path}; run the converter first "
                          "so the two files can be cross-checked")
    known = set(json.load(open(meta_path)).get("actors", {}))
    unknown = sorted(set(actors) - known)
    if unknown:
        msg = (f"{len(unknown)} actor id(s) absent from {os.path.basename(meta_path)}: "
               f"{unknown[:8]}. The two sidecars would not join.")
        if strict:
            raise SourceError(msg)
        print(f"  WARNING: {msg}", file=sys.stderr)
    return len(known)


NOHYPER_PROFILE = "n6-nohyper"

# ======================================================================================
# Calibrating from a surrogate, for a model that will not build under any memory map
# ======================================================================================
# The compiler's per-actor footprint is 1.0-3.9x the live set the graph predicts, because
# it materialises temporaries the graph does not show: at CONV2D_1 of
# st_yolodv2milli_352 it holds three int16 [1,16,176,176] buffers where the graph sees one
# int8 output.  So an estimate is a LOWER BOUND and sizing a split from it overflows.
#
# What rescues it: that inflation factor is EXACTLY constant in resolution.  Measured
# identical at 192/256/288/320/352 on two architectures - CONV2D_1 3.86x in both,
# MAXPOOL2D_0 1.00x in milli and 1.20x in tiny - so it tracks the operator pattern, not
# the input size.  A build at a resolution that fits therefore yields per-actor factors
# that apply to one that does not.
#
# Cycles follow this file's own split: compute and act_mem scale with output elements,
# weight_fetch does not (a weight is fetched once whatever the resolution).
#
# NOT YET CONSUMED BY PREESM: the calibrated actors carry "live_source": "calibrated",
# but SpatialMeta reads peak_live_bytes without looking at it, so the spatial task will
# treat these as measured.  Teaching it the third state (measured / computed /
# calibrated) is the remaining piece.

def _actor_io_bytes(meta: dict, aid: str) -> tuple:
    """(input_0 bytes, output_0 bytes, output elements) for one actor, from .meta.json."""
    tens = meta.get("tensors", {})

    def nbytes(key):
        rec = tens.get(key)
        if not rec:
            return None, 0
        n = 1
        for dim in rec["shape"]:
            n *= dim
        dt = rec.get("dtype", "int8_t")
        width = 2 if "16" in dt else 4 if ("32" in dt or "float" in dt) else 1
        return n * width, n

    i, _ = nbytes(f"{aid}/input_0")
    o, oe = nbytes(f"{aid}/output_0")
    return i, o, oe


def calibrate_from_surrogate(target_meta: dict, surr_meta: dict, surr_actors: dict) -> tuple:
    """
    Per-actor costs for the target, scaled from a surrogate that did build.

    Returns (actors, notes).  An actor is skipped - rather than guessed - when either
    model lacks the shapes to form the ratio, so a thin sidecar is visibly thin.
    """
    out, notes = {}, []
    for aid, surr in surr_actors.items():
        ti, to, toe = _actor_io_bytes(target_meta, aid)
        si, so, soe = _actor_io_bytes(surr_meta, aid)
        if None in (ti, to, si, so) or (si + so) == 0 or soe == 0:
            notes.append(aid)
            continue
        ratio = surr.get("peak_live_bytes", 0) / (si + so)
        scale = toe / soe                                  # output elements, target/surrogate
        out[aid] = {
            "compute_cycles": int(round(surr.get("compute_cycles", 0) * scale)),
            "weight_fetch_cycles": int(surr.get("weight_fetch_cycles", 0)),
            "act_mem_cycles": int(round(surr.get("act_mem_cycles", 0) * scale)),
            "macc": int(round(surr.get("macc", 0) * scale)),
            "epochs": surr.get("epochs", []),
            "peak_live_bytes": int(round((ti + to) * ratio)),
            "peak_live_epoch": surr.get("peak_live_epoch"),
            "live_source": "calibrated",
            "live_ratio": round(ratio, 4),
            "element_scale": round(scale, 4),
        }
    return out, notes



def _unallocated_from_log(log_path: str) -> int | None:
    """
    How many bytes the restricted build could not place.

    atonn prints `total bytes left unallocated=N` once per scheduler
    configuration it tried before giving up.  The largest is the honest answer:
    no configuration did better than that.
    """
    try:
        txt = open(log_path, errors="replace").read()
    except OSError:
        return None
    hits = re.findall(r"total bytes left unallocated=(\d+)", txt)
    return max(int(h) for h in hits) if hits else None


def probe_fit(model_path: str, profile: str = NOHYPER_PROFILE) -> tuple:
    """
    Build under a map with no hyperRAM and report whether the activations fit.

    Returns (ok, run_dir, unallocated_bytes, verdict), verdict being one of
    "fits", "over_budget" or "build_failed".

    A failure here is the ANSWER, not an error.  It means the activations do not
    fit in on-chip memory, which is the whole premise of splitting, and
    `unallocated_bytes` says by how much.  A success is just as informative the
    other way: the model already fits, so it does not need splitting at all.

    Reuses an existing build when there is one, so re-running is cheap: a
    c_info.json means it fitted, a log carrying `unallocated` means it did not.
    """
    stem = os.path.splitext(os.path.basename(model_path))[0]
    run = os.path.join(paths.STEDGEAI, f"{stem}__{profile}")
    log = os.path.join(run, "stedgeai.log")
    def verdict(unalloc):
        # only the allocator's own line is evidence of not fitting. anything else
        # (no card, a crashed front end, a bad profile) is an unknown failure and
        # must not be read as "this model needs splitting".
        return ("over_budget", unalloc) if unalloc is not None else ("build_failed", None)

    if os.path.isfile(os.path.join(run, "st_ai_output", "network_c_info.json")):
        return True, run, None, "fits"
    if os.path.isfile(log):
        cached = _unallocated_from_log(log)
        if cached is not None:
            return False, run, cached, "over_budget"
    try:
        at.compile_model(model_path, run, profile=profile)
    except (SystemExit, Exception):                      # noqa: BLE001 - any build fault
        v, u = verdict(_unallocated_from_log(log))
        return False, run, u, v
    if os.path.isfile(os.path.join(run, "st_ai_output", "network_c_info.json")):
        return True, run, None, "fits"
    v, u = verdict(_unallocated_from_log(log))
    return False, run, u, v


def _write_calibrated(stem: str, model_path: str, surrogate: str, out_dir: str,
                      fit: dict, profile: str) -> bool:
    """
    Write a sidecar scaled from a surrogate, when nothing builds at this resolution.

    The surrogate must already have its own cost.json - run this script on it first.
    Everything here is an estimate anchored on one real build, which is still far better
    than the graph's own liveness: that under-predicts by up to 3.9x.
    """
    surr_stem = os.path.splitext(os.path.basename(surrogate))[0]
    target_meta_path = os.path.join(paths.META, f"{stem}.meta.json")
    surr_meta_path = os.path.join(paths.META, f"{surr_stem}.meta.json")
    surr_cost_path = os.path.join(paths.META, f"{surr_stem}.cost.json")
    for path in (target_meta_path, surr_meta_path, surr_cost_path):
        if not os.path.isfile(path):
            print(f"  cannot calibrate: {path} is missing"
                  + ("; run main.py on it first" if path.endswith(".meta.json")
                     else "; run this script on the surrogate first"), file=sys.stderr)
            return False

    target_meta = json.load(open(target_meta_path))
    surr_meta = json.load(open(surr_meta_path))
    surr_doc = json.load(open(surr_cost_path))
    actors, skipped = calibrate_from_surrogate(target_meta, surr_meta, surr_doc["actors"])
    if not actors:
        print("  calibration produced nothing: do the two models share actor ids?",
              file=sys.stderr)
        return False

    peak = max(a["peak_live_bytes"] for a in actors.values())
    fit["actors_from"] = f"calibrated:{surr_stem}"
    fit["surrogate"] = {"model": surr_stem,
                        "mpool": surr_doc.get("fit", {}).get("mpool"),
                        "actors_calibrated": len(actors),
                        "actors_skipped": len(skipped)}
    doc = {"schema": 3,
           "model": {"name": stem, "stedgeai_run": None, "profile": profile,
                     "epoch_coverage": surr_doc["model"].get("epoch_coverage"),
                     "peak_live_bytes": peak, "peak_live_epoch": None,
                     "peak_live_by_pool": {}},
           "fit": fit,
           "actors": actors}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{stem}.cost.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"  CALIBRATED from {surr_stem}: {len(actors)} actor(s)"
          + (f", {len(skipped)} skipped for want of shapes" if skipped else "")
          + f"; peak live {peak/1024:.0f} kB (estimate, not a measurement)")
    print(f"    -> {path}")
    return True


def convert_one(model_path: str, out_dir: str, run_dir: str, profile: str,
                strict: bool = True, nohyper_profile: str | None = NOHYPER_PROFILE,
                surrogate: str | None = None) -> bool:
    stem = os.path.splitext(os.path.basename(model_path))[0]

    # Which memory map should the numbers come from?  The most restrictive one that
    # works, because an allocator with room to spare spreads buffers instead of
    # packing them and the per-actor footprints come out inflated.
    fit = {"mpool": None, "no_hyperram": None, "actors_from": profile}
    if nohyper_profile and not run_dir:
        ok, nh_run, unalloc, verdict = probe_fit(model_path, nohyper_profile)
        fit["no_hyperram"] = {"ok": ok, "unallocated_bytes": unalloc, "verdict": verdict}
        if ok:
            run_dir, fit["actors_from"] = nh_run, nohyper_profile
            print(f"  fits with no hyperRAM ({nohyper_profile}); using that build,"
                  " so this model needs no split for memory")
        elif verdict == "over_budget":
            print(f"  does NOT fit without hyperRAM, {unalloc:,} B could not be placed;"
                  f" falling back to {profile}")
        else:
            print(f"  the {nohyper_profile} build failed without an allocator verdict,"
                  " so whether it fits is UNKNOWN (card? profile?); falling back to"
                  f" {profile}", file=sys.stderr)
    fit["mpool"] = at.mpool_of(fit["actors_from"])

    run = run_dir or os.path.join(paths.STEDGEAI, f"{stem}__{profile}")
    if not os.path.isfile(os.path.join(run, "st_ai_output", "network_c_info.json")):
        if run_dir:
            print(f"  no build at {run}; compile it first (actor_timings.py does)",
                  file=sys.stderr)
            return False
        # build the fallback map too, so a fresh model needs no separate step.
        # a cached failure is honoured: rebuilding a model known not to fit is minutes
        # of nothing.
        cached = _unallocated_from_log(os.path.join(run, "stedgeai.log"))
        try:
            if cached is not None:
                raise SystemExit(f"cached failure: {cached} B unallocated")
            at.compile_model(model_path, run, profile=profile)
        except (SystemExit, Exception):              # noqa: BLE001 - any build fault
            unalloc = _unallocated_from_log(os.path.join(run, "stedgeai.log"))
            fit["fallback"] = {"profile": profile, "ok": False,
                               "unallocated_bytes": unalloc,
                               "verdict": "over_budget" if unalloc is not None
                               else "build_failed"}
            where = "over budget as well" if unalloc is not None else "failed"
            extra = "" if unalloc is None else f" by {unalloc:,} B"
            print(f"  the {profile} fallback {where}{extra}: no per-actor numbers exist"
                  f" for this model under any map", file=sys.stderr)
            if not surrogate:
                print("  pass --surrogate <a lower-resolution build of the same model> to"
                      " calibrate instead (scripts/prep/resize_onnx.py makes one)",
                      file=sys.stderr)
                return False
            return _write_calibrated(stem, model_path, surrogate, out_dir, fit, profile)
    workspace = os.path.join(run, "st_ai_ws", "neural_art__network")
    output    = os.path.join(run, "st_ai_output")
    qs = sorted(f for f in os.listdir(output) if f.endswith("_Q.json")) \
        if os.path.isdir(output) else []
    if not qs:
        print(f"  no *_Q.json under {output}", file=sys.stderr)
        return False

    costs = epoch_costs(workspace)
    info  = epoch_macc_and_units(os.path.join(output, "network_c_info.json"))
    graph = at.build_graph(model_path, stem, at.has_qdq(model_path))
    live, owned = epoch_memory(os.path.join(output, "network_c_info.json"))
    actors, coverage = attribute(graph, workspace, os.path.join(output, qs[0]),
                                 model_path, costs, info, live, strict)
    if not actors:
        print(f"  no epoch resolved to an actor for {stem}", file=sys.stderr)
        return False

    n_meta = check_against_meta(actors, os.path.join(paths.META,
                                                     f"{stem}.meta.json"), strict)
    peak_e = max(live, key=lambda e: sum(live[e].values())) if live else None
    doc = {"schema": 3,
           "model": {"name": stem, "stedgeai_run": os.path.basename(run),
                     "profile": profile, "epoch_coverage": round(coverage, 4),
                     "peak_live_bytes": sum(live[peak_e].values()) if live else 0,
                     "peak_live_epoch": peak_e,
                     "peak_live_by_pool": dict(live[peak_e]) if live else {}},
           "fit": fit,
           "actors": actors}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{stem}.cost.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
    tot = sum(a["compute_cycles"] for a in actors.values())
    wf  = sum(a["weight_fetch_cycles"] for a in actors.values())
    am  = sum(a["act_mem_cycles"] for a in actors.values())
    pk = doc["model"]["peak_live_bytes"] / 1024
    print(f"  {stem}: {len(actors)} actors / {n_meta} in meta, {len(costs)} epochs, "
          f"{100*coverage:.2f}% covered -> compute {tot/1e6:.2f}M  "
          f"weights {wf/1e6:.2f}M  act {am/1e6:.2f}M cycles; "
          f"peak live {pk:.0f} kB at epoch {doc['model']['peak_live_epoch']}")
    print(f"    -> {path}")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL",
                    help="ONNX model(s); globs allowed")
    ap.add_argument("-o", "--out", default=paths.META,
                    help="output directory (default: build/meta)")
    ap.add_argument("--profile", default="n6-allmems-O3",
                    help="stedgeai profile naming the build dir")
    ap.add_argument("--run", default=None,
                    help="explicit build/stedgeai/<run> directory, for one model")
    ap.add_argument("--no-hyperram-profile", default=NOHYPER_PROFILE, metavar="PROFILE",
                    help="profile whose map has no hyperRAM, built first to see whether "
                         f"the model needs splitting at all (default: {NOHYPER_PROFILE})")
    ap.add_argument("--surrogate", default=None, metavar="MODEL",
                    help="a lower-resolution build of the SAME model, used to calibrate "
                         "per-actor costs when nothing builds at this resolution. It needs "
                         "its own .meta.json and .cost.json first: run.py resize -> convert "
                         "-> cost on the surrogate, then cost on the target with this flag")
    ap.add_argument("--no-fit-probe", action="store_true",
                    help="skip that build and just read the --profile one")
    ap.add_argument("--lenient", action="store_true",
                    help="warn instead of failing on an unresolved epoch or an "
                         "actor id missing from .meta.json")
    args = ap.parse_args(argv)

    models = [m for pat in args.models for m in sorted(glob.glob(pat))] \
        or [m for m in args.models if os.path.exists(m)]
    if not models:
        print("no models matched", file=sys.stderr)
        return 1
    if args.run and len(models) > 1:
        print("--run names one build, so pass one model", file=sys.stderr)
        return 1

    ok = 0
    for m in models:
        print(f"{os.path.basename(m)}")
        try:
            ok += bool(convert_one(m, args.out, args.run, args.profile,
                                   strict=not args.lenient,
                                   nohyper_profile=None if args.no_fit_probe
                                   else args.no_hyperram_profile,
                                   surrogate=args.surrogate))
        except SourceError as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
    print(f"\n{ok}/{len(models)} written")
    return 0 if ok == len(models) else 1


if __name__ == "__main__":
    sys.exit(main())
