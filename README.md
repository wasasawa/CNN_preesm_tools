# ONNX → PiSDF converter, for PREESM on the STM32N6

Turns an ONNX model into a **PiSDF** dataflow graph (`.pi`, GraphML) that
[PREESM](https://preesm.github.io/) can schedule and partition, measures what
each actor really costs on an **STM32N6570-DK** NPU, and turns PREESM's
partition back into runnable ONNX.

There are three things you can ask it for. They are different enough that you
should know which one you are running:

| | goal | command | what comes out |
|---|---|---|---|
| **A** | run the model on PREESM | `run.py convert model.onnx 0 1` | `.pi` + generated C++ kernels |
| **B** | partition it N ways with PREESM | `run.py convert … fold_qdq=1` → PREESM → `run.py to-onnx` | `stage_0.onnx … stage_N.onnx` |
| **C** | cost the actors so PREESM can balance stages | `run.py timings model.onnx` | `<model>.xls`, measured on the board |

Goal B has its own rule: the `.pi` it produces has **no Q/DQ actors at all**
— quantisation lives on the edge dtype — so it is a partitioning vehicle, not
something you generate kernels from.

Cutting the graph by hand is gone. PREESM places the cuts now.

---

## 1. Setup

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

`onnx` and `numpy` are needed for everything. `onnxruntime` is needed only by
`verify`, and `xlwt`/`xlrd`/`openpyxl` only by the timing commands.

### The ST Edge AI install

Goal C needs ST's compiler, which is **not** part of this repo and not
pip-installable — ST ships it as a tarball you unpack where you like.
`scripts/paths.py` resolves it from one environment variable:

```bash
export STEDGEAI_ROOT=/opt/stedgeai/4.0     # default: ~/STEdgeAI/4.0
```

Everything else is derived from that root, so pointing it at a different
release is the only edit needed. Nothing is checked at import time — a script
that actually needs the compiler names the specific missing file, which is a
much better error than an `ImportError` on a machine that only ever reads
already-built results.

A second variable exists for one awkward reason: ST's `stm_ai_runner` needs
`tqdm`/`colorama`/`pyserial`, which the project venv does not have and the
system interpreter does.

```bash
export STEDGEAI_PYTHON=/usr/bin/python3    # the default
```

### When you need the board

**Every command that talks to ST Edge AI needs a DK connected** — not just the
profiling ones. On this install even `stedgeai analyze` fails without it. So
`timings`, `cost`, `epochs` and `ec-compare` all need the board unless you pass
their escape hatch (`--estimate-only`, `--reuse-reports`). Goals A and B need
nothing but Python.

---

## 2. `run.py` — the one entry point

Works from any working directory. `python scripts/run.py --help` lists
everything; each command maps to a script in one of the four folders.

```bash
python scripts/run.py <command> [args...]
python scripts/run.py timings --help      # that script's own options
```

| command | script | board? | what it does |
|---|---|:---:|---|
| `convert` | `conversion/main.py` | no | ONNX → `.pi` + `.meta.json` + `weights.bin` (+ C++ kernels) |
| `verify` | `conversion/round_trip.py` | no | numerical proof that ONNX → IR → ONNX preserves the model |
| `timings` | `timing/actor_timings.py` | **yes** | the PREESM cost sheet, in real NPU cycles |
| `cost` | `timing/actor_cost.py` | **yes** | `<model>.cost.json` — per-actor cycles split into scaling and fixed parts, plus per-layer memory |
| `epochs` | `timing/epochs_to_pisdf.py` | **yes** | a `.pi` whose actors are NPU **epochs** rather than ONNX nodes |
| `ec-compare` | `timing/ec_compare.py` | **yes** | the validation harness: profiles with and without the epoch controller |
| `to-onnx` | `stages/stages_to_onnx.py` | no | PREESM's stage `.pi` files + sidecar → one standalone QDQ ONNX per stage |
| `resize` | `prep/resize_onnx.py` | no | change a model's input resolution |
| `quantize` | `prep/quantize_qdq_int8.py` | no | float → int8 QDQ |
| `to-int8` | `prep/uint8_to_int8.py` | no | uint8 QDQ → int8 QDQ |

Aliases exist for the obvious slips: `time`/`timing` → `timings`,
`main` → `convert`, `roundtrip` → `verify`, `stages` → `to-onnx`,
`ec` → `ec-compare`, `int8` → `to-int8`, `costs` → `cost`.

### `convert`

```
run.py convert <model.onnx> [hierarchical] [generated_kernels] [out.pi] [weights.bin] [key=value ...]
```

The two positional flags are `0|1`. **Flat** (`0`) is one actor per ONNX node
and is what the partitioning and timing work uses. **Hierarchical** (`1`) makes
each actor a `.pi` subgraph that fires many times, which is where intra-actor
parallelism would come from — it is the older path and not what the current
work exercises.

Useful `key=value` options:

| option | default | effect |
|---|---|---|
| `fold_qdq=1` | 0 | delete every Q/DQ actor, move quantisation onto the edge dtype. **Required for goal B.** |
| `qdq_seam=0\|1` | 1 | whether Q/DQ pairs may move across a cut |
| `quantize=1` | 0 | run `prep/quantize_qdq_int8.py` on a float model first |
| `convert_qdq=1` | 0 | run `prep/uint8_to_int8.py` first |
| `skeleton=1` | 0 | emit empty kernel prototypes instead of pointing at the handwritten ones |

`fold_qdq=1` forces generated kernels off, because the oneDNN kernels assume
float operands.

### `timings` — the cost sheet, and how far to trust it

This is the one that matters for PREESM, and the one with a caveat worth
reading before you use its numbers.

```bash
python scripts/run.py timings models/foo.onnx                  # board
python scripts/run.py timings models/foo.onnx --estimate-only  # no board
```

It compiles the model, flashes it, profiles it with the **epoch controller
off**, and attributes each epoch's measured cycles to the actors that epoch
covers. Actors the NPU never gave an epoch fall back to an analytic model
calibrated on the ones that did — a single global `Σreal / Σanalytic` ratio.

**The sheet therefore mixes two sources, and it prints the split every run.**
On the models measured so far, 75–97% of the cost is real measured cycles and
the fallback covers the remaining 3–25% (reshapes, quant glue — individually
tiny). When that share is high the calibration is doing almost no work. When it
is low, the sheet is mostly model.

> **One known bad case.** `mobilenetv2-12-qdq_int8` reports **0%** from
> measurement: its epoch→actor mapping resolves only 1 of 77 epochs, so no
> actor ever receives real cycles and the rescale never runs. That sheet is
> 100% uncalibrated analytic estimate. The cause is a tensor-name spelling the
> `_Q.json` resolver does not handle. Nothing errors — it prints the 0% and
> writes the file anyway. **Check the printed share before using a sheet.**

Why the compiler's own `max_cycles` is not used instead: measured against 11
networks it runs **0.154×–2.317×** of reality — a 15× range that *changes
sign*, so it cannot rank stages. Measuring is not an optimisation here; it is
the only thing that works.

### `cost` — the richer sidecar

`cost` writes `build/meta/<model>.cost.json`: per-actor NPU cycles split into a
row-scaling part and a fixed part, plus ST Edge AI's own per-layer memory
figures. It picks its own memory map:

1. builds under `n6-nohyper` (the DK map with hyperRAM zeroed) first. If it
   **fits**, the model needs no split and those packed numbers are what gets
   written.
2. if it does not fit, the log says by how much and it falls back to the
   permissive map for the per-actor figures.

Both are automatic and recorded in the sidecar's `fit` block.
`--surrogate` is the third case and the only manual one: when nothing builds at
this resolution under any map, the costs are scaled from a lower-resolution
build of the same model. That is legitimate because the compiler's inflation
factor is *exactly* constant in resolution (measured identical at
192/256/288/320/352 on two architectures), so it tracks the operator pattern,
not the input size.

### `ec-compare` — why measuring EC-off is sound

The workflow measures with the epoch controller **off** and deploys with it
**on**. That is only valid if two things hold, and this harness measures both on
the card instead of assuming them:

| claim | meaning | measured |
|---|---|---|
| 1 | per-epoch NPU time is EC-invariant, so actor timings are unaffected by EC | +0.16% … +2.58% |
| 2 | the EC-off per-epoch sum equals the EC-on wall clock | −0.18% … −2.68% |

Both pass on all five networks measured. Claim 1 holds because EC removes the
MCU's per-epoch *setup*, which lands in CPU-cycle columns 1 and 3 — and the
reader only ever takes column 2.

It also settles how to describe the EC saving: the ratio `EC_off/EC_on` is
**not** constant (1.006–1.233 across those five, so one multiplier misses by up
to 11.7%). The saving is **per epoch**, about **33 µs**, so
`EC_off ≈ EC_on + n_epochs × 33 µs` fits to within 3.2%. Many short epochs gain
a lot (yololcv1: 16 epochs in 2.2 ms → 1.233×); three long ones gain nothing
(stage_2 → 1.006×).

---

## 3. Scripts not in `run.py`

Two live outside the dispatcher on purpose. Invoke them by path.

**`scripts/stages/stage_cost.py`** — scores a pipeline cut of a flat `.pi`
without rerunning Eclipse. It reproduces what `AutoDelaysTask3` /
`AutoPartitionTask` compute when they elect cuts, so a cut PREESM reports can be
checked and priced offline.

```bash
python scripts/stages/stage_cost.py build/pi/<model>.pi \
    --timings build/timings/<model>.xls \
    --cut-after CONV2D_BIAS_20 --cut-after ADD_SAME_9 --speed 0.267
```

It mirrors the Java term for term: `rank` (ASAP longest-path level), the cut's
FIFO set, `stage` membership by forward BFS, `memSize`, and `linkMemSize` —
`memSize` minus the weight-side FIFOs, because a stage reads its own weights
from its own flash and only link traffic pays transfer time.

**`scripts/timing/actor_timings_v2.py`** — a parked alternative attribution
rule, **not in use**. `actor_timings.py` splits an epoch's cycles *equally*
between the actors it covers; v2 charges them to the actors that did the
multiply-accumulate work, found from `attributes.HWUnit`. The equal split is
wrong more often than it looks, because the compiler runs the next layer's
offset precomputation early, inside the current epoch:

```
epoch 2:  Conv2D_4            CONV_ACC_V2    the real work
          Conv2D_4_off_bias   ARITH_ACC_V2
          Conv2D_8_suboff_15  ARITH_ACC_V2   next layer's prologue
```

On fdmobilenet that bills one actor 0.50× and another 3.50× of its MAC-weighted
cost, with 15 of 24 actors off by more than 20%. **Totals are conserved** — only
the ratios between actors move, and the ratios are what PREESM balances stages
with. It writes `<model>_V2.xls`, never the plain name, so a v2 sheet can never
be mistaken for or overwrite the one PREESM imports today. `--compare` prints v1
vs v2 per actor, writes nothing, and needs only an existing build.

---

## 4. Repository structure

```
.
├── scripts/                  all the code — see §5
├── sources/                  handwritten runtime: C kernels, headers, .pi templates
│   ├── include/  src/        one header + one implementation per operator
│   └── pi/                   per-operator .pi templates (GENERATED by main.py)
├── models/                   input ONNX. Only the reference model is in git
├── build/                    everything the pipeline writes — see §6
└── preesm/                   symlink to a PREESM workspace outside the repo
```

`sources/pi/*.pi` are **generated** — `main.py` rewrites them from
`RATE_EXPRESSIONS` in `pi_generator.py`. Do not hand-edit them; change the
rate expressions.

---

## 5. `scripts/` — what is where

Two files sit at the root because they have to:

| file | why |
|---|---|
| `paths.py` | every output path, derived from **its own location** (`REPO = dirname(dirname(__file__))`). Move it into a folder and every artefact lands one directory up. Also owns `STEDGEAI_ROOT`. |
| `run.py` | the dispatcher |

### `conversion/` — ONNX ⇄ PiSDF

| module | role |
|---|---|
| `structure.py` | the IR: `OpType`, `IRGraph`, `IRActor`, `IRTensor`, `IRPort`, `IRParam` and the mapping tables. Everything hangs off it. |
| `parser.py` | reads the ONNX file — nodes, attributes, shapes, dtypes — and writes `weights.bin` grouped by dtype |
| `converter.py` | `fill_IRGraph()`: ONNX nodes → actors, ports, FIFOs; extracts config params; adds I/O and weight plumbing; writes the `.pi` |
| `qdq_fold.py` | deletes every Quantize/DequantizeLinear actor, quantisation moves to the edge dtype |
| `sidecar.py` | writes `<model>.meta.json` — everything the `.pi` cannot express |
| `onnx_exporter.py` | IR → ONNX (the inverse) |
| `pi_generator.py` | hierarchical mode: one `.pi` subgraph per operator, with the rate expressions that create parallelism |
| `actor_codegen.py` | per-operator oneDNN C++ kernel bodies |
| `model_codegen.py` | drives `actor_codegen`, emits `<model>_actors.{h,cpp}` |
| **`main.py`** | entry point: modes, reporting, CLI |
| **`round_trip.py`** | entry point: whole-graph numerical equivalence. Needs `onnxruntime`. |

### `timing/` — STM32N6 actor timing

| module | role |
|---|---|
| **`actor_timings.py`** | the PREESM cost sheet. Measures on the DK by default. |
| **`actor_cost.py`** | the richer `.cost.json` sidecar: scaling/fixed cycle split + per-layer memory |
| `npu_cost.py` | board I/O (flash, run, profile), the measured-report reader, and the calibrated cost model |
| **`epochs_to_pisdf.py`** | a `.pi` whose actors are NPU epochs; prefers a measured report, falls back to the model |
| **`ec_compare.py`** | the EC validation harness |
| `actor_timings_v2.py` | parked — see §3 |

### `stages/` — the PREESM partitioning leg

| module | role |
|---|---|
| **`stages_to_onnx.py`** | stage `.pi` + sidecar → one standalone QDQ ONNX per stage |
| `stage_cost.py` | offline cut scoring — see §3 |

`stages_to_onnx.py` does not use `argparse`: with no arguments or `--help` it
prints its usage and exits non-zero. That is deliberate, not a fault.

### `prep/` — model preparation

`quantize_qdq_int8.py` (float → int8 QDQ) and `uint8_to_int8.py` (uint8 → int8),
both drivable from `main.py` via `quantize=1` / `convert_qdq=1`, and
`resize_onnx.py` for input resolution. Their calibration is **synthetic**, so
structure, dtypes and rates are right and the logits are not.

### How the imports survive the folders

Modules import each other **flatly** (`import structure`, not
`from conversion import structure`), because rewriting every import across 21
files would have been a large change for no gain. Each **entry point** carries a
bootstrap that puts `scripts/` and every package folder on `sys.path` first:

```python
_S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_S] + [e.path for e in os.scandir(_S)
                       if e.is_dir() and e.name[0] not in "._"]
```

It discovers folders rather than listing them, so adding one needs no edit.
Two consequences:

- a **library cannot be imported on its own** — `python -c "import converter"`
  from `scripts/` fails. Go through an entry point or `run.py`.
- in files with `from __future__ import annotations`, the bootstrap sits *after*
  that line, because `__future__` must come first.

### Who imports whom

Nothing is circular. `converter` imports `qdq_fold`/`sidecar` lazily inside the
function that needs them, to keep the module graph acyclic.

```
structure.py        (imports nothing of ours — the bottom of the stack)
   ▲
   ├── parser.py            (+ onnx)
   ├── qdq_fold.py
   ├── onnx_exporter.py     (+ onnx, numpy)
   ├── actor_codegen.py
   ├── converter.py         ← parser, structure       [lazily: qdq_fold, sidecar]
   │      ▲
   │      └── pi_generator.py
   │             ▲
   │             └── model_codegen.py ← actor_codegen
   ├── sidecar.py           ← structure, onnx_exporter
   ├── stages_to_onnx.py    ← structure, onnx_exporter, sidecar
   ├── round_trip.py        ← converter, onnx_exporter
   ├── actor_timings.py     ← converter, parser, structure, npu_cost, paths
   │      ▲
   │      ├── epochs_to_pisdf.py  ← actor_timings, npu_cost
   │      └── actor_cost.py       ← actor_timings
   └── main.py              ← converter, pi_generator, model_codegen, sidecar
```

---

## 6. `build/` — the output tree

`paths.py` owns the layout; set `PISDF_OUT` to relocate the whole thing.

| directory | holds |
|---|---|
| `pi/` | the `.pi` graphs |
| `meta/` | `.meta.json` sidecars and `.cost.json` |
| `weights/` | `weights_<model>.bin` |
| `timings/` | the PREESM cost sheets (`.xls`) |
| `stedgeai/<model>__<profile>/` | one ST Edge AI workspace per model — kept so a second run reuses the cycles instead of recompiling |
| `ontarget/` | raw board profiler reports |
| `generated/{include,src}/` | the oneDNN C++ kernels |
| `stages/{pi,onnx}/` | PREESM's stages, in both forms |
| `intermediate_onnx/` | the graph stedgeai rewrites the model into. **Output only** — feeding it back maps every epoch to software |
| `splits/`, `sweeps/`, `memtier/`, `round_trip/` | campaign and verification output |

**`build/` is gitignored**, with one exception: the reference model
`mobilenetv2_article_224_qdq_int8` keeps its `.pi`, `.meta.json` and `.xls` in
the repo so you can see the shape of every output without owning a board. The
`stedgeai/` cache is never shared — it is multi-gigabyte and contains ST's own
compiled runtime, which is not ours to redistribute.

---

## 7. Glossary

| term | meaning here |
|---|---|
| **actor** | a node in the PiSDF graph. One per ONNX node, plus synthetic ones for I/O and weights |
| **port** | a named connection point. `input_<k>` where `k` is the **absolute** ONNX operand index |
| **rate** | how many tokens a port produces or consumes per firing. Always an element count, never bytes |
| **token** | one element. `port.rate = tensor.size` = product of the non-symbolic dims |
| **FIFO** | an edge. Derived from a tensor's producer + consumers; the tensor name never appears in the `.pi` |
| **config param** | a compile-time integer the kernel needs (`depthOutput`, `size1`, …). Deduplicated graph-wide by name+value |
| **structural actor** | PiSDF-only, no ONNX counterpart: `LOAD_INPUT`, `OUTPUT`, `LOAD_WEIGHTS`, `SPLIT_WEIGHTS`, `BROADCAST`, `CONSTANT_FILL`, `RANGE_FILL` |
| **QDQ** | a quantised ONNX model expressed as `QuantizeLinear`/`DequantizeLinear` pairs around float operators |
| **folding** | deleting those pairs and letting the edge dtype (`int8_t`) carry the quantisation |
| **sidecar** | `<model>.meta.json` — everything the `.pi` cannot express, keyed on actor ids |
| **epoch** | the NPU's own scheduling unit, and the finest granularity the profiler reports |
| **EC** | the epoch controller. Measured off, deployed on — see §2 |
| **stage** | one slice of an N-way PREESM partition |
| **seam** | a tensor that crosses a cut or a stage boundary |

---

## 8. Facts that will save you an hour

1. **The actor id names the operator; `<loop name>` names the kernel.** Ids are
   `OPTYPE_<n>` with a per-OpType counter, re-stamped after refinement, and the
   index **has holes** — never treat it as a position.
2. **Port index is the absolute ONNX slot.** An omitted optional input burns its
   slot, so `actor.weights[0]` is not necessarily `input_1`. Always look a port
   up by name.
3. **A symbolic dim counts as 1.** `IRTensor.size` skips string dims, so every
   rate is computed for batch 1 and the graph is valid only for batch 1.
4. **The NPU overlaps compute with memory.** Across the builds measured,
   `measured / max(three terms) = 1.071` while `measured / sum = 0.628` — cost
   is a **max**, not a sum. Adding the terms up overestimates by ~60%.
5. **Weights are streamed from flash, not held in npuRAM.** `weights-in-RAM`
   is 0 KB across all builds measured; only `hyperRAM` and `octoFlash` carry
   `constantsPreferred`. Weights bind below the npuRAM cliff, activations
   above it.
6. **Memory tier costs more than the mpool claims.** Controlled measurement —
   same model, same compute, same weights, only the pool moved: npuRAM
   16.0 ms (×1.00), cpuRAM 34.1 ms (**×2.13**), hyperRAM 141.8 ms
   (**×8.84**). The declared `cycles/byte` under-prices both RAM tiers, so
   the real cliff is **npuRAM at 1,792 KB**.
