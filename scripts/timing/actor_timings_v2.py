#!/usr/bin/env python3
"""
actor_timings, version 2: MAC-weighted attribution.  NOT IN USE YET.

Writes build/timings/<model>_V2.xls.  The V2 suffix is there so a sheet from
this script can never be mistaken for, or silently overwrite, one from
actor_timings.py - which is what PREESM imports today and which is producing
good results.  Nothing here touches that path: this file imports it read-only
and replaces exactly one function.

WHAT IS DIFFERENT, AND WHY
--------------------------
Only the rule for splitting ONE epoch's cycles between the actors it covers.

actor_timings.measured() shares an epoch EQUALLY between its actors, because
the profiler reports one number per epoch and breaks it down no further.  That
is fine when an epoch covers one actor, and wrong when it does not - and it
usually does not.  Measured on the builds to hand:

    ladder_milli_352    124 mapped epochs, 41% cover 1 actor, 59% cover 2+
    fdmobilenet          24 mapped epochs,  8% cover 1 actor, 92% cover 2

The reason is not that two convolutions got fused.  Every compiler node
resolves to exactly one actor; the epoch spans two because the compiler runs
the NEXT layer's offset precomputation early, inside the current epoch:

    epoch 2:  Conv2D_4             CONV_ACC_V2    -> CONV2D_BIAS_0   the real work
              Conv2D_4_off_bias    ARITH_ACC_V2   -> CONV2D_BIAS_0
              Conv2D_8_suboff_15   ARITH_ACC_V2   -> CONV2D_BIAS_1   next layer's prologue

An equal split therefore bills CONV2D_BIAS_1 for half of an epoch that is
almost entirely CONV2D_BIAS_0's work.  Across fdmobilenet:

    CONV2D_BIAS_0   charged 0.50x its MAC-weighted cost
    CONV2D_BIAS_1   charged 3.50x
    15 of 24 actors off by more than 20% (median 1.00 - most are unaffected)

The total is conserved either way, so the model-level number is unchanged; it
is the RATIOS between actors that move, and the ratios are what PREESM uses to
balance pipeline stages.

THE RULE HERE
-------------
Charge an epoch to the actors that did multiply-accumulate work in it, found
from `attributes.HWUnit` in network_c_info.json: CONV_ACC_V2 or POOL_ACC_V2,
versus ARITH_ACC_V2 / ACTIV_ACC_V2 / NULL_UNIT for the pointwise and prologue
pieces.  Fused pointwise ops scale with the same output rows as their
convolution, so their time belongs inside its number.

Fallbacks, in order:
  * the MAC-bearing actors, if the epoch has any;
  * otherwise an equal share among the covered actors, exactly as v1 does.

Where several actors genuinely share the MAC work, they split it equally.
Separating those by measurement is impossible - the epoch is the finest unit
the profiler reports, with the epoch controller on or off - so the only better
answer would be to weight by each convolution's MACs computed from the model's
shapes.  That is not done here because it did not arise on any build measured.

    python scripts/timing/actor_timings_v2.py models/foo.onnx
    python scripts/timing/actor_timings_v2.py models/foo.onnx --estimate-only

Everything else - compiling, flashing, profiling, the analytic fallback for
actors the NPU never gave an epoch, the sheet format - is actor_timings.py's,
unchanged.
"""
from __future__ import annotations

# --- import bootstrap -------------------------------------------------------
import os as _os, sys as _sys
_S = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_S] + [e.path for e in _os.scandir(_S)
                        if e.is_dir() and e.name[0] not in "._"]
# ----------------------------------------------------------------------------

import argparse
import glob
import os
import re
import sys

import paths                                                       # noqa: E402
import npu_cost                                                    # noqa: E402
import actor_timings as v1                                         # noqa: E402
import actor_cost                                                  # noqa: E402

SUFFIX = "_V2"


def measured_v2(graph, workspace: str, q_json: str, model_path: str,
                cycles: dict, c_info: str) -> tuple:
    """
    ({actor: cycles}, coverage) - as v1.measured, but an epoch's cycles go to
    the actors that did its MAC work rather than to all of them equally.

    `c_info` is the build's network_c_info.json, which is where HWUnit lives.
    """
    to_original = v1.original_nodes(q_json, model_path)
    by_name = {a.name: a.unique_name for a in graph.actors if a.name}
    epochs = v1.stedgeai_epochs(workspace)
    fallback = v1.unique_by_optype(graph)
    units = actor_cost.epoch_macc_and_units(c_info)

    def resolve(names):
        hit = {by_name[o] for n in names
               for o in v1.resolve_node(n, to_original) if o in by_name}
        if hit:
            return hit
        return {by_name[fallback[m.group(0).lower()]]
                for n in names for m in [re.match(r"[A-Za-z]+", n)]
                if m and m.group(0).lower() in fallback
                and fallback[m.group(0).lower()] in by_name}

    out, seen, shared = {}, 0.0, 0
    for epoch, names in epochs.items():
        cost = cycles.get(epoch, 0.0)
        if not cost:
            continue
        covered = resolve(names)
        if not covered:
            continue
        seen += cost
        mac = resolve(units.get(epoch, {}).get("mac_nodes", [])) & covered
        targets = mac or covered
        if len(targets) > 1:
            shared += 1
        for actor in targets:
            out[actor] = out.get(actor, 0.0) + cost / len(targets)

    total = sum(cycles.values()) or 1.0
    if shared:
        print(f"  {shared} epoch(s) still split between several MAC-bearing "
              f"actors; those share equally")
    return out, seen / total


def convert_one(model_path: str, out_path: str, profile: str, recompile: bool,
                *, estimate_only: bool = False, port: str = None,
                build_config: str = "N6-DK", skip_load: bool = False) -> bool:
    """One model, v2 attribution, written to <stem>_V2.xls."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    name = stem                      # the graph name PREESM matches rows by
    fold = v1.has_qdq(model_path)

    workspace, q_json = v1.cached_build(model_path, stem, profile, recompile)
    out_root = os.path.dirname(os.path.dirname(workspace))
    c_info = os.path.join(out_root, "st_ai_output", "network_c_info.json")
    network_c = os.path.join(out_root, "st_ai_output", "network.c")

    if estimate_only:
        cycles = npu_cost.predicted_epoch_cycles(c_info)
        print(f"  estimated {len(cycles)} epoch(s) from the calibrated model")
        origin = "model"
    else:
        report = os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}__ec_off.txt")
        cycles = npu_cost.target_epoch_cycles(
            network_c, report, port=port, build_config=build_config,
            load=not skip_load,
            load_log=os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}.load.log"),
            expect_epochs=set(npu_cost.epoch_features(c_info)))
        print(f"  measured {len(cycles)} epoch(s) on target, "
              f"{sum(cycles.values())/1e6:.3f} Mcycles -> {report}")
        origin = "target"

    graph = v1.build_graph(model_path, name, fold)
    real, coverage = measured_v2(graph, workspace, q_json, model_path,
                                 cycles, c_info)
    print(f"  {origin} cycles on {len(real)} actor(s), "
          f"{coverage:.1%} of epoch cycles mapped  [V2: MAC-weighted]")

    rows = v1.estimate(graph, 1.0, real)
    if not rows:
        print(f"  no actors in {stem}")
        return False

    if os.path.isdir(out_path) or not os.path.splitext(out_path)[1]:
        os.makedirs(out_path, exist_ok=True)
        out_path = os.path.join(out_path, f"{stem}{SUFFIX}.xls")
    else:                            # an explicit filename still gets the mark
        base, ext = os.path.splitext(out_path)
        if not base.endswith(SUFFIX):
            out_path = base + SUFFIX + ext
    paths.ensure(out_path)
    v1.WRITERS[os.path.splitext(out_path)[1].lstrip(".") or "xls"](
        rows, out_path, name, v1.TARGETS)

    total = sum(r["cost"] for r in rows)
    from_real = sum(r["cost"] for r in rows if r["source"] == "compiler")
    print(f"  {len(rows)} actors, {from_real / total:.0%} of the cost from the "
          f"{origin} -> {out_path}")
    return True


def compare(model_path: str, profile: str) -> None:
    """Print v1 vs v2 per actor for one model, without writing anything.

    Uses the compiler's own per-epoch cycles, so it needs no board - only a
    build that already exists.
    """
    stem = os.path.splitext(os.path.basename(model_path))[0]
    run = os.path.join(paths.STEDGEAI, f"{stem}__{profile}")
    workspace = os.path.join(run, "st_ai_ws", "neural_art__network")
    output = os.path.join(run, "st_ai_output")
    if not os.path.isdir(workspace):
        print(f"  no build at {run}", file=sys.stderr)
        return
    qs = sorted(f for f in os.listdir(output) if f.endswith("_Q.json"))
    c_info = os.path.join(output, "network_c_info.json")
    costs = actor_cost.epoch_costs(workspace)
    cycles = {e: max(c.values()) for e, c in costs.items()}
    graph = v1.build_graph(model_path, stem, v1.has_qdq(model_path))
    a, _ = v1.measured(graph, workspace, os.path.join(output, qs[0]),
                       model_path, cycles)
    b, _ = measured_v2(graph, workspace, os.path.join(output, qs[0]),
                       model_path, cycles, c_info)
    both = sorted(set(a) | set(b), key=lambda k: -b.get(k, 0))
    print(f"\n{'actor':<22}{'v1 equal':>14}{'v2 MAC':>14}{'v1/v2':>9}")
    print("-" * 59)
    off = 0
    for k in both:
        x, y = a.get(k, 0), b.get(k, 0)
        r = x / y if y else 0
        if y and abs(r - 1) > 0.2:
            off += 1
        print(f"{k:<22}{x:14,.0f}{y:14,.0f}{r:9.2f}")
    print(f"\n{off} of {len(both)} actors differ by more than 20%; "
          f"totals {sum(a.values()):,.0f} vs {sum(b.values()):,.0f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL")
    ap.add_argument("-o", "--out", default=paths.TIMINGS,
                    help="output directory (default: build/timings)")
    ap.add_argument("--profile", default="n6-allmems-O3")
    ap.add_argument("--recompile", action="store_true")
    ap.add_argument("--estimate-only", action="store_true",
                    help="price epochs from the compiler instead of the board")
    ap.add_argument("--port", metavar="DEV")
    ap.add_argument("--build-config", default="N6-DK")
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--compare", action="store_true",
                    help="print v1 vs v2 per actor and write nothing; needs "
                         "only an existing build, not the board")
    args = ap.parse_args(argv)

    models = [m for pat in args.models for m in sorted(glob.glob(pat))] \
        or [m for m in args.models if os.path.exists(m)]
    if not models:
        print("no models matched", file=sys.stderr)
        return 1

    ok = 0
    for m in models:
        print(os.path.basename(m))
        try:
            if args.compare:
                compare(m, args.profile)
                ok += 1
            else:
                ok += bool(convert_one(
                    m, args.out, args.profile, args.recompile,
                    estimate_only=args.estimate_only, port=args.port,
                    build_config=args.build_config, skip_load=args.skip_load))
        except npu_cost.TargetError as exc:
            print(f"  TARGET ERROR: {exc}", file=sys.stderr)
            return 2
    print(f"\n{ok}/{len(models)} done")
    return 0 if ok == len(models) else 1


if __name__ == "__main__":
    sys.exit(main())
