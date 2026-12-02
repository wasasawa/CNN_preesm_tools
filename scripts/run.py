#!/usr/bin/env python3
"""
One entry point for everything in scripts/.

    python run.py <command> [args...]

    python run.py convert   models/foo.onnx 0 1 fold_qdq=1   # conversion/main.py
    python run.py timings   models/foo.onnx                  # timing/actor_timings.py
    python run.py cost      models/foo.onnx                  # timing/actor_cost.py
    python run.py resize    models/foo.onnx 320              # prep/resize_onnx.py
    python run.py verify    models/foo.onnx                  # conversion/round_trip.py
    python run.py to-onnx   build/meta/foo.meta.json ...     # stages/stages_to_onnx.py
    python run.py quantize  models/foo.onnx                  # prep/quantize_qdq_int8.py
    python run.py to-int8   models/foo.onnx                  # prep/uint8_to_int8.py
    python run.py epochs    .../network_c_info.json          # timing/epochs_to_pisdf.py
    python run.py ec-compare models/foo.onnx                 # timing/ec_compare.py

`cost` decides for itself which memory map the numbers come from, so it normally
needs no options:

    python run.py cost models/foo.onnx

  1. builds under `n6-nohyper` first (the DK map with hyperRAM zeroed: 4.00 MiB
     for activations, weights in flash).  If it FITS, the model needs no split
     and those packed numbers are the ones written.
  2. if it does not fit, the log's `total bytes left unallocated=N` says by how
     much, and it falls back to the permissive map for the per-actor figures.
  Both are automatic and recorded in the sidecar's `fit` block.

`--surrogate` is the third case, and the only one that is manual: nothing builds
at this resolution, under ANY map.  Then the per-actor costs are scaled from a
lower-resolution build of the SAME model.  That is legitimate because the
compiler's inflation factor - its footprint over the live set the graph predicts,
1.0x to 3.9x - is EXACTLY constant in resolution (measured identical at
192/256/288/320/352 on two architectures), so it tracks the operator pattern, not
the input size.  Four steps, because the surrogate cannot be guessed:

    python run.py resize  models/foo.onnx 320                  # make it
    python run.py convert models/foo_320x320.onnx 0 1 fold_qdq=1
    python run.py cost    models/foo_320x320.onnx              # it needs its own cost.json
    python run.py cost    models/foo.onnx --surrogate models/foo_320x320.onnx

  Cycles follow the sidecar's own split: compute and act_mem scale with output
  elements, weight_fetch does not.  The result is an estimate anchored on one real
  build - still far better than the graph's own liveness, which under-predicts by
  up to 3.9x - and its actors carry "live_source": "calibrated" to say so.
"""
import os
import runpy
import sys

SCRIPTS = os.path.dirname(os.path.abspath(__file__))

# command -> path relative to scripts/
COMMANDS = {
    "convert":  "conversion/main.py",
    "verify":   "conversion/round_trip.py",
    "timings":  "timing/actor_timings.py",
    "epochs":   "timing/epochs_to_pisdf.py",
    "ec-compare": "timing/ec_compare.py",
    "cost":     "timing/actor_cost.py",
    "resize":   "prep/resize_onnx.py",
    "to-onnx":  "stages/stages_to_onnx.py",
    "quantize": "prep/quantize_qdq_int8.py",
    "to-int8":  "prep/uint8_to_int8.py",
}

ALIASES = {"time": "timings", "timing": "timings", "main": "convert",
           "roundtrip": "verify", "round_trip": "verify",
           "stages": "to-onnx", "stages_to_onnx": "to-onnx",
           "ec": "ec-compare", "eccompare": "ec-compare",
           "int8": "to-int8", "costs": "cost"}


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        print("commands:")
        width = max(len(c) for c in COMMANDS)
        for name, rel in COMMANDS.items():
            print(f"  {name:<{width}}  {rel}")
        print("\nAdd --help after a command for that script's own options, e.g."
              "\n  python run.py timings --help")
        return 0

    cmd = ALIASES.get(argv[0], argv[0])
    if cmd not in COMMANDS:
        print(f"[ERROR] unknown command {argv[0]!r}")
        print(f"        known: {', '.join(COMMANDS)}")
        print("        run.py --help for what each one does")
        return 1

    target = os.path.join(SCRIPTS, COMMANDS[cmd])
    if not os.path.exists(target):
        print(f"[ERROR] {COMMANDS[cmd]} is missing from scripts/")
        return 1

    # Hand over as if the script had been invoked directly: argv[0] is the
    # script, and run_path sets __name__ to "__main__" so its own main() fires.
    sys.argv = [target] + argv[1:]
    runpy.run_path(target, run_name="__main__")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except KeyboardInterrupt:
        sys.exit(130)
