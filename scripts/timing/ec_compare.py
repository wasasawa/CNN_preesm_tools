#!/usr/bin/env python3
"""
Validate the premise the timing workflow rests on, on real hardware.

The workflow is: measure each network ONCE on the DK with the epoch controller
OFF, take the per-epoch NPU-busy cycles, and split on those -- while DEPLOYING
with the epoch controller ON.  That is only legitimate if two things hold, and
this script measures both rather than assuming them.

  CLAIM 1  Per-epoch NPU time is EC-invariant.
           EC removes the MCU's per-epoch setup, which is NOT in the number we
           read (the middle CPU-cycles column is NPU-busy only; the setup sits
           in columns 1 and 3, which the reader discards).  So turning EC on
           must not move the per-epoch figure.  => actor timings are unaffected.

  CLAIM 2  The EC-off per-epoch sum predicts the EC-on wall clock.
           If claim 1 holds, summing the EC-off per-epoch cycles should land on
           the EC-on total, because the only thing EC changes is the overhead
           that was already excluded.

It also measures the size of the overhead EC removes, and checks it against the
two competing descriptions:

    additive       EC_off = EC_on + n_epochs * k        (k ~ 33 us/epoch)
    multiplicative EC_off = r * EC_on                   (a single ratio r)

Measured over five networks the ratio ran 1.006-1.233, so the multiplicative
form is wrong; the additive one fits because EC's saving is per EPOCH, not
proportional to runtime.  This script re-derives that from whatever you give
it instead of taking it on trust.

Usage
    python run.py ec-compare models/foo.onnx [models/bar.onnx ...]

    --tolerance PCT   how far claim 2 may miss before it FAILS (default 3.0)
    --recompile       force both stedgeai builds
    --port DEV        serial port (default: autodetect)
    --build-config C  validation-app config (default N6-DK)
    --csv FILE        append one row per network

Needs the DK plugged in.  Each network is flashed and run twice, so budget
about three minutes per network.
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
import json
import os
import re
import subprocess
import sys

import npu_cost
import paths

PROFILE = "n6-allmems-O3"
EC_FLAG = "--enable-epoch-controller"


def _profile_json(out_dir: str, ec: bool) -> str:
    """A one-profile neural-art json, with or without the EC flag."""
    src = json.loads(re.sub(r"//.*", "",
                            open(paths.require_stedgeai()).read()))
    entry = dict(src["Profiles"][PROFILE])
    opts = entry.get("options", "")
    if "--csv-file" not in opts:
        opts += " --csv-file network.csv"
    if ec and EC_FLAG not in opts:
        opts += " " + EC_FLAG
    entry["options"] = opts
    pool = entry.get("memory_pool", "")
    if pool.startswith("."):
        entry["memory_pool"] = os.path.join(npu_cost.N6_SCRIPTS, pool[2:])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "profile.json")
    json.dump({**src, "Profiles": {PROFILE: entry}}, open(path, "w"), indent=1)
    return path


def build(model: str, stem: str, ec: bool, recompile: bool) -> str:
    """Compile `model` with EC on/off; return its st_ai_output directory."""
    out_dir = os.path.join(paths.STEDGEAI,
                           f"{stem}__{'ec' if ec else PROFILE}")
    network_c = os.path.join(out_dir, "st_ai_output", "network.c")
    if os.path.exists(network_c) and not recompile \
       and os.path.getmtime(network_c) >= os.path.getmtime(model):
        print(f"    reusing {os.path.basename(out_dir)}")
        return os.path.dirname(network_c)
    print(f"    compiling {'EC on ' if ec else 'EC off'} -> {os.path.basename(out_dir)}")
    pj = _profile_json(out_dir, ec)
    log = os.path.join(out_dir, "stedgeai.log")
    with open(log, "w") as fh:
        rc = subprocess.run(
            ["stedgeai", "analyze", "--target", "stm32n6", "-m",
             os.path.abspath(model), "--st-neural-art", f"{PROFILE}@{pj}",
             "--no-report"],
            cwd=out_dir, stdout=fh, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, timeout=1800).returncode
    if rc != 0 or not os.path.exists(network_c):
        raise SystemExit(f"    stedgeai failed ({rc}); see {log}")
    return os.path.dirname(network_c)


def read_report(report: str) -> dict:
    """Pull the scalars and per-epoch rows out of one saved profiler report."""
    rows = npu_cost.measured_cycles(report, allow_ec=True)
    return _summarise(report, rows)


def profile(out_dir: str, stem: str, ec: bool, port: str, build_config: str) -> dict:
    """Flash, run and read back one configuration."""
    tag = "ec_on" if ec else "ec_off"
    report = os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}__{tag}.txt")
    network_c = os.path.join(out_dir, "network.c")
    npu_cost.load_to_target(network_c, build_config,
                            os.path.join(paths.OUT_ROOT, "ontarget",
                                         f"{stem}.{tag}.load.log"))
    rows = npu_cost.profile_on_target(network_c, report, port, allow_ec=ec)
    return _summarise(report, rows)


def _summarise(report: str, rows: dict) -> dict:
    text = open(report, errors="replace").read()

    def grab(rx, cast=float):
        m = re.search(rx, text)
        return cast(m.group(1)) if m else None
    return {
        "report": report, "rows": rows,
        "total_ms":  grab(r"total duration\s*:\s*([\d.]+)ms"),
        "core_ms":   grab(r"npu_core:([\d.]+)ms"),
        "core_pct":  grab(r"npu_core:[\d.]+ms \(([\d.]+)%"),
        "n_nodes":   grab(r"n_nodes\s*:\s*(\d+)", int),
        "est":       grab(r"cycles\s*:\s*(\d+) \(total max_cycles\)", int),
        # per-epoch NPU-busy cycles, HW epochs only
        "sum_npu":   sum(v["npu_cycles"] for v in rows.values()
                         if v["kind"] == "HW"),
        "n_epochs":  len(rows),
    }


def compare(model: str, port: str, build_config: str, recompile: bool,
            tolerance: float, reuse: bool = False) -> dict:
    stem = os.path.splitext(os.path.basename(model))[0]
    print(f"\n=== {stem}")
    if reuse:
        # Re-run the arithmetic on reports measured earlier. No board touched,
        # so this proves nothing new about the hardware - it only recomputes a
        # verdict from measurements already taken.
        pair = [os.path.join(paths.OUT_ROOT, "ontarget", f"{stem}__ec_{t}.txt")
                for t in ("off", "on")]
        for q in pair:
            if not os.path.exists(q):
                raise SystemExit(f"no saved report at {q}")
        print("    reusing saved reports (no board)")
        off, on = (read_report(q) for q in pair)
    else:
        off = profile(build(model, stem, False, recompile), stem, False, port, build_config)
        on  = profile(build(model, stem, True,  recompile), stem, True,  port, build_config)

    # CLAIM 1: per-epoch NPU time is EC-invariant.  With EC on the profiler
    # reports a single collapsed row, so the comparable quantity is npu_core.
    c1 = 100 * (on["core_ms"] - off["core_ms"]) / off["core_ms"]
    # CLAIM 2: the EC-off per-epoch sum predicts the EC-on wall clock.
    pred = off["sum_npu"] / 1e6                      # Mcycles == ms at 1 GHz
    c2 = 100 * (pred - on["total_ms"]) / on["total_ms"]

    saved_ms = off["total_ms"] - on["total_ms"]
    per_epoch_us = 1000 * saved_ms / off["n_epochs"] if off["n_epochs"] else 0
    ratio = off["total_ms"] / on["total_ms"]

    print(f"    epochs visible        EC off {off['n_epochs']:>4d}      EC on {on['n_nodes']:>4d}"
          f"   {'(EC collapses them)' if on['n_nodes'] == 1 else ''}")
    print(f"    wall clock (ms)       EC off {off['total_ms']:>7.3f}   EC on {on['total_ms']:>7.3f}")
    print(f"    npu_core   (ms)       EC off {off['core_ms']:>7.3f}   EC on {on['core_ms']:>7.3f}")
    print(f"    NPU-busy share        EC off {off['core_pct']:>6.2f}%   EC on {on['core_pct']:>6.2f}%")
    print()
    print(f"    CLAIM 1  per-epoch NPU time EC-invariant : {c1:+.2f}%"
          f"   {'PASS' if abs(c1) <= tolerance else 'FAIL'}"
          f"   (so actor timings are {'unaffected' if abs(c1) <= tolerance else 'AFFECTED'} by EC)")
    print(f"    CLAIM 2  EC-off per-epoch sum = EC-on wall: {c2:+.2f}%"
          f"   {'PASS' if abs(c2) <= tolerance else 'FAIL'}")
    print(f"             {pred:.3f} ms predicted vs {on['total_ms']:.3f} ms measured")
    print()
    print(f"    overhead EC removes   {saved_ms:.3f} ms over {off['n_epochs']} epochs"
          f" = {per_epoch_us:.1f} us/epoch   (ratio off/on = {ratio:.3f})")
    return {"model": stem, "n_epochs": off["n_epochs"],
            "off_total_ms": off["total_ms"], "on_total_ms": on["total_ms"],
            "off_core_ms": off["core_ms"], "on_core_ms": on["core_ms"],
            "sum_per_epoch_ms": pred, "claim1_pct": c1, "claim2_pct": c2,
            "saved_ms": saved_ms, "us_per_epoch": per_epoch_us, "ratio": ratio,
            "est_cycles": off["est"]}


def verdict(rows: list[dict], tolerance: float) -> int:
    print("\n" + "=" * 92)
    print(f"{'model':<34s} {'eps':>4s} {'EC off':>8s} {'EC on':>8s} "
          f"{'claim1':>8s} {'claim2':>8s} {'us/ep':>7s} {'ratio':>6s}")
    print("-" * 92)
    for r in rows:
        print(f"{r['model'][:34]:<34s} {r['n_epochs']:>4d} {r['off_total_ms']:>8.3f} "
              f"{r['on_total_ms']:>8.3f} {r['claim1_pct']:>7.2f}% {r['claim2_pct']:>7.2f}% "
              f"{r['us_per_epoch']:>7.1f} {r['ratio']:>6.3f}")
    print("-" * 92)
    bad1 = [r for r in rows if abs(r["claim1_pct"]) > tolerance]
    bad2 = [r for r in rows if abs(r["claim2_pct"]) > tolerance]
    print(f"CLAIM 1 (actor timings are EC-invariant)      "
          f"{'PASS' if not bad1 else 'FAIL on ' + ', '.join(r['model'] for r in bad1)}")
    print(f"CLAIM 2 (EC-off per-epoch sum = EC-on wall)   "
          f"{'PASS' if not bad2 else 'FAIL on ' + ', '.join(r['model'] for r in bad2)}")

    if len(rows) > 1:
        # Which description of the overhead actually fits?
        import statistics
        ratios = [r["ratio"] for r in rows]
        ks = [r["us_per_epoch"] for r in rows]
        k = statistics.median(ks)
        err_mult = [abs(statistics.median(ratios) * r["on_total_ms"] - r["off_total_ms"])
                    / r["off_total_ms"] for r in rows]
        err_add = [abs((r["on_total_ms"] + r["n_epochs"] * k / 1000) - r["off_total_ms"])
                   / r["off_total_ms"] for r in rows]
        print(f"\nhow the EC overhead is best described, over {len(rows)} networks:")
        print(f"  ratio off/on spans {min(ratios):.3f}-{max(ratios):.3f}")
        print(f"  multiplicative  EC_off = {statistics.median(ratios):.3f} * EC_on"
              f"      worst miss {100*max(err_mult):5.1f}%")
        print(f"  additive        EC_off = EC_on + n_eps * {k:.0f}us"
              f"   worst miss {100*max(err_add):5.1f}%")
        better = "additive" if max(err_add) < max(err_mult) else "multiplicative"
        print(f"  -> {better} fits better; EC's saving is per EPOCH, not "
              f"proportional to runtime")
    print("=" * 92)
    return 1 if (bad1 or bad2) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="MODEL")
    ap.add_argument("--tolerance", type=float, default=3.0,
                    help="percent a claim may miss before it FAILS (default 3.0)")
    ap.add_argument("--recompile", action="store_true")
    ap.add_argument("--port", metavar="DEV")
    ap.add_argument("--build-config", default="N6-DK",
                    choices=npu_cost.BUILD_CONFIGS)
    ap.add_argument("--csv", metavar="FILE")
    ap.add_argument("--reuse-reports", action="store_true",
                    help="recompute the verdict from reports already in "
                         "build/ontarget/ instead of measuring again. Needs no "
                         "board, and proves nothing new about the hardware.")
    a = ap.parse_args(argv)

    models = [m for p in a.models
              for m in (sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])]
    missing = [m for m in models if not os.path.exists(m)]
    if missing:
        sys.exit(f"no such model: {missing[0]}")

    port = None
    if a.reuse_reports:
        print(f"recomputing from saved reports, tolerance +/-{a.tolerance}%")
    else:
        try:
            port = npu_cost.find_target(a.port)
        except npu_cost.TargetError as exc:
            sys.exit(f"\n  TARGET ERROR: {exc}\n\n"
                     "  This script measures on hardware. Pass --reuse-reports to\n"
                     "  recompute the verdict from measurements already taken.")
        print(f"board on {port}, tolerance +/-{a.tolerance}%")

    rows = []
    for m in models:
        try:
            rows.append(compare(m, port, a.build_config, a.recompile,
                                a.tolerance, a.reuse_reports))
        except npu_cost.TargetError as exc:
            sys.exit(f"\n  TARGET ERROR: {exc}")
        except SystemExit as exc:
            print(f"  SKIPPED {os.path.basename(m)}: {exc}")
    if not rows:
        sys.exit("nothing measured")

    rc = verdict(rows, a.tolerance)
    if a.csv:
        import csv
        new = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
