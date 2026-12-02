"""
Where generated output goes.

Every artefact the pipeline writes lands under one root, so relocating it is a
single edit here rather than a hunt through eight scripts.  Set PISDF_OUT to
move the lot somewhere else (a scratch disk, a per-experiment directory)
without touching code.

The paths are absolute, derived from this file's own location.  The defaults
used to be relative ("../bin/weights.bin"), which quietly meant "only correct
when run from scripts/" - a script invoked from the repo root wrote to the
wrong place or failed.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT_ROOT = os.environ.get("PISDF_OUT", os.path.join(REPO, "build"))

PI = os.path.join(OUT_ROOT, "pi")                # .pi graphs
META = os.path.join(OUT_ROOT, "meta")            # .meta.json sidecars
WEIGHTS = os.path.join(OUT_ROOT, "weights")      # weights.bin
SPLITS = os.path.join(OUT_ROOT, "splits")        # the two halves of a cut
TIMINGS = os.path.join(OUT_ROOT, "timings")      # PREESM scenario sheets

# The graph stedgeai rewrites the model into before compiling it.  An output
# artefact only - feeding it back to stedgeai maps every epoch to software.
INTERMEDIATE_ONNX = os.path.join(OUT_ROOT, "intermediate_onnx")

# One stedgeai workspace per model.  Kept rather than dropped in /tmp so a
# second run can reuse the cycles instead of recompiling for a minute.
STEDGEAI = os.path.join(OUT_ROOT, "stedgeai")

# Generated C++, split the way a C project expects: headers on the include
# path, translation units beside them.  The .cpp files include their header by
# bare name, so build/generated/include has to be on the compiler's -I path.
GENERATED = os.path.join(OUT_ROOT, "generated")
GENERATED_INCLUDE = os.path.join(GENERATED, "include")
GENERATED_SRC = os.path.join(GENERATED, "src")

# A stage exists in two forms - the .pi PREESM partitioned and the .onnx we
# rebuild from it - and mixing them in one directory makes it easy to feed the
# wrong one to the next tool.
STAGES = os.path.join(OUT_ROOT, "stages")
STAGES_PI = os.path.join(STAGES, "pi")
STAGES_ONNX = os.path.join(STAGES, "onnx")
SWEEPS = os.path.join(OUT_ROOT, "sweeps")        # the STM32N6 campaign
ROUND_TRIP = os.path.join(OUT_ROOT, "round_trip")

MODELS = os.path.join(REPO, "models")            # input, not generated


# =============================================================================
# the ST Edge AI install
# =============================================================================
# Not part of this repo and not pip-installable: ST ships it as a tarball you
# unpack wherever you like.  The default assumes the layout ST's own installer
# produces under your home directory; set STEDGEAI_ROOT if yours lives
# elsewhere (a shared /opt tree, a versioned sibling, a CI image).
#
#   export STEDGEAI_ROOT=/opt/stedgeai/4.0
#
# Everything below is derived, so pointing the root at a different release is
# the only edit needed.  Nothing here is checked at import time - a script that
# actually needs the compiler or the board reports the specific missing file,
# which is a far better error than an ImportError on a machine that only ever
# reads already-built results.
STEDGEAI_ROOT = os.environ.get(
    "STEDGEAI_ROOT", os.path.join(os.path.expanduser("~"), "STEdgeAI", "4.0"))

N6_SCRIPTS = os.path.join(STEDGEAI_ROOT, "scripts", "N6_scripts")
AI_RUNNER = os.path.join(STEDGEAI_ROOT, "scripts", "ai_runner")

# The profile definitions the --st-neural-art flag selects a name out of.
NEURALART_JSON = os.path.join(N6_SCRIPTS, "user_neuralart.json")

# ST's stm_ai_runner needs tqdm/colorama/pyserial, which the project venv does
# not have; the system interpreter does.  Overridable for the same reason as
# the root - the path is right on Debian/Ubuntu and wrong elsewhere.
TARGET_PYTHON = os.environ.get("STEDGEAI_PYTHON", "/usr/bin/python3")


def require_stedgeai(what: str = "the ST Edge AI compiler") -> str:
    """
    NEURALART_JSON, checked - or a message that says how to fix it.

    The whole timing leg needs ST's install, and a missing one is the first
    thing that goes wrong on a machine other than the one this was built on.
    Opening the file blind gives a bare FileNotFoundError on a path the reader
    never typed; this names the variable that produced it instead.
    """
    if os.path.isfile(NEURALART_JSON):
        return NEURALART_JSON
    hint = ("set STEDGEAI_ROOT to your install"
            if "STEDGEAI_ROOT" not in os.environ
            else "STEDGEAI_ROOT is set but does not look like an install")
    raise FileNotFoundError(
        f"{what} needs {NEURALART_JSON}, which does not exist.\n"
        f"  STEDGEAI_ROOT = {STEDGEAI_ROOT}\n"
        f"  {hint}, e.g. export STEDGEAI_ROOT=/opt/stedgeai/4.0\n"
        f"  conversion (run.py convert / verify / to-onnx) does not need it.")


# One artefact per folder, so a destination looks the same whether it is the
# default build/ tree or a directory the caller named (a PREESM Algo/ folder,
# say).  The subfolders are created on demand.
LAYOUT = {"pi": "pi", "meta": "meta", "weights": "weights"}


def destination(kind: str, out_dir: str = None) -> str:
    """
    The directory a `kind` of artefact belongs in, created if missing.

    With `out_dir` the default tree is mirrored inside it, so one destination
    holds a whole run without the three file types landing on top of each
    other.
    """
    root = {"pi": PI, "meta": META, "weights": WEIGHTS}[kind]
    target = os.path.join(out_dir, LAYOUT[kind]) if out_dir else root
    os.makedirs(target, exist_ok=True)
    return target


def ensure(path: str) -> str:
    """Make the directory holding `path` (or `path` itself) and return it."""
    target = path if not os.path.splitext(path)[1] else os.path.dirname(path)
    if target:
        os.makedirs(target, exist_ok=True)
    return path
