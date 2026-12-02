#!/usr/bin/env python3
"""
Calibrated NPU cost model for the STM32N6 Neural-ART, and the measured-timing
reader that should be preferred over it.

    measured_cycles(report)      <- use this when you have the board
    predict_epoch_cycles(...)    <- only for a network you have NOT run

Calibrated against 695 on-target epochs from 11 networks measured on an
STM32N6570-DK on 2026-10-16 (ST Edge AI Core 4.0.1). Data and derivation:
build/ontarget/epochs_full.csv, DOC/npu_cost_model.md.


WHERE THE VARIABLES COME FROM
-----------------------------
All of them are in `st_ai_output/network_c_info.json`, produced by
`stedgeai analyze`. No board needed to compute a prediction.

  compute_cycles      power_estimates[i].compute_cycles
                      The compiler's ideal MAC-array time for epoch i, i.e.
                      what it would take with infinitely fast memory. Join to
                      graphs[0].nodes by node_id.

  octoFlash_read_bytes
                      sum of memory_accesses[].reads where mpool_id is the
                      octoFlash pool (look the id up in memory_pools by name;
                      do NOT hard-code it, it differs between builds).
                      These are raw BYTES, deliberately not the compiler's
                      own read_cycles, because its pricing is the thing we are
                      replacing.

  max_cycles          power_estimates[i].max_cycles -- the number stedgeai
                      prints and the one NOT to use. It is a worst-case bound,
                      not an estimate; see the doc.


HOW THE TWO VARIABLES WERE CHOSEN
---------------------------------
Candidates tested: compute_cycles, max_cycles, read_cycles, write_cycles, ops,
macc, weight bytes, activation bytes, per-pool read/write bytes for octoFlash /
hyperRAM / npuRAM / cpuRAM2, the conv-accelerator count (how many CONV_ACC_V2
the epoch was split across), subgraph node count, and whether a Mul/Sub
requantisation chain is present.

Selection was a drop-one-variable test under leave-one-MODEL-out
cross-validation (fit on 10 networks, predict the 11th), scoring median
relative error on the held-out network. Holding out whole networks rather than
random epochs is the point: epochs within a network are near-duplicates, so a
random split reports a far better number than the model can actually deliver.

    variable dropped     held-out median err     verdict
    (none)                      11.5%
    compute_cycles              35.3%   (+23.7)  essential
    octoFlash_read_bytes        22.4%   (+10.8)  essential
    npuRAM_r                    11.5%   ( 0.0)   useless
    npuRAM_w                     9.3%   (-2.2)   actively harmful
    cpuRAM2_r                   11.6%   (+0.1)   useless
    cpuRAM2_w                   11.6%   (+0.1)   useless

Only two variables survive, and that is physically sensible: on-chip AXISRAM
runs at ~6.4 GB/s and is never the bottleneck, so an epoch's cost is set either
by its arithmetic or by how many weight bytes must cross the slow external
flash boundary. Everything else is noise.

Functional form was then chosen the same way:

    form                                   a     b    held-out median   p90
    a*compute + b*flashB                 0.96  1.72        9.8%        57.9%
    max(a*compute, b*flashB)             1.04  2.62        4.7%        58.9%
    max(a*compute,b*flashB)+a*compute    0.52  2.12        7.4%        57.7%

`max` wins because the NPU overlaps weight streaming with arithmetic: an epoch
costs whichever of the two is larger, not their sum. Coefficients were fitted
to minimise MEDIAN relative error (not least squares) because epoch costs span
five orders of magnitude and a squared loss just fits the biggest epochs.

b = 2.62 cycles per flash byte against the mpool's 6.00. At NPU 1 GHz, 2.62
cyc/B is 382 MB/s = 2 bytes per 200 MHz XSPI clock, i.e. the flash runs octal
double-transfer-rate while the mpool prices it as single. That one wrong
constant is most of the compiler's error.


LIMITS -- READ BEFORE TRUSTING A NUMBER
---------------------------------------
1. Held-out median error is 4.7% but p90 is 59%, and per-network TOTALS land at
   0.67-1.01 of measured. So it is good for "roughly how long is this epoch"
   and NOT good enough to balance a pipeline split: on the three stages it
   predicts 7.39 / 4.64 / 4.53 Mcyc where the truth is 8.97 / 6.94 / 4.49, i.e.
   it still calls stage_1 and stage_2 equal when stage_1 is 1.55x heavier.
   For splitting, measure. See `measured_cycles`.

2. ONLY VALID WHEN NOTHING SPILLS TO hyperRAM. Across the corpus, hyperRAM's
   effective cost ranged from 3.5 to 160 cycles per byte -- a 46x spread inside
   a single network -- because the cost is set by access pattern, which is not
   in any field the compiler exports. `predict_epoch_cycles` raises unless you
   pass hyperram_bytes=0. st_yolodv2milli_640 keeps 29.5 MB there and runs
   3532 ms against a 540 ms prediction.

3. Software epochs are not modelled at all: they run on the Cortex-M55, not the
   NPU. deeplabv3_320 spends 55% of its wall clock in two of them. Check
   `kind` in the profiler report before comparing anything.

4. Fitted on int8 QDQ networks at --optimization 3 with --Omax-ca-pipe 4. Other
   optimisation settings change the epoch structure and were not tested.
"""
from __future__ import annotations
import json, re, collections

# NPU 1 GHz, Cortex-M55 800 MHz, as the device itself reports in device.attrs.
NPU_HZ, MCU_HZ = 1_000_000_000, 800_000_000
MCU_TO_NPU = NPU_HZ / MCU_HZ                 # 1.25

# Fitted on 664 on-chip epochs, 11 networks; see HOW THE TWO VARIABLES WERE CHOSEN.
A_COMPUTE = 1.04      # x compute_cycles
B_FLASH   = 2.62      # NPU cycles per octoFlash byte read   (mpool claims 6.00)


class SpillToHyperRAM(ValueError):
    """The cost model does not apply to epochs that touch hyperRAM."""


def predict_epoch_cycles(compute_cycles: float, flash_read_bytes: float,
                         hyperram_bytes: float = 0) -> float:
    """
    Predicted NPU cycles at 1 GHz for one epoch.

    Held-out median error 4.7%, p90 59%. Not accurate enough to balance a
    split -- use `measured_cycles` for that.
    """
    if hyperram_bytes:
        raise SpillToHyperRAM(
            f"epoch moves {hyperram_bytes:,.0f} B through hyperRAM; measured "
            "cost there spans 3.5-160 cyc/byte and is not predictable from "
            "byte counts. Profile this network instead.")
    return max(A_COMPUTE * compute_cycles, B_FLASH * flash_read_bytes)


def epoch_features(c_info_path: str) -> dict[int, dict]:
    """
    {epoch_index -> {compute_cycles, flash_read_bytes, hyperram_bytes,
                     max_cycles}} straight out of network_c_info.json.

    Keyed by the integer in the node name (`epoch_7` -> 7), which is what the
    profiler's `EpochBlock_7` refers to. Epochs whose max_cycles is 0 are
    dropped: the profiler never reports them.
    """
    ci = json.load(open(c_info_path))
    ids = {p["name"]: p["id"] for p in ci["memory_pools"]}
    flash_id, hyper_id = ids.get("octoFlash"), ids.get("hyperRAM")
    acc = collections.defaultdict(lambda: [0, 0])
    for a in ci["memory_accesses"]:
        if a["mpool_id"] == flash_id:
            acc[a["node_id"]][0] += a["reads"]
        elif a["mpool_id"] == hyper_id:
            acc[a["node_id"]][1] += a["reads"] + a["writes"]
    est = {e["node_id"]: e for e in ci["power_estimates"]}
    out = {}
    for nd in ci["graphs"][0]["nodes"]:
        name = nd.get("name", "")
        if not name.startswith("epoch_"):
            continue
        e = est.get(nd["id"])
        if not e or e["max_cycles"] <= 0:
            continue
        f, h = acc[nd["id"]]
        out[int(name.split("_", 1)[1])] = {
            "compute_cycles": e["compute_cycles"], "flash_read_bytes": f,
            "hyperram_bytes": h, "max_cycles": e["max_cycles"]}
    return out


# --------------------------------------------------------------------------
# Measured path -- prefer this whenever the board is available.
# --------------------------------------------------------------------------

_ROW = re.compile(
    r"^\s+(\d+)\s+\S+\s+epoch(?:\s+\(([^)]+)\))?\s+([\d.]+)\s+[\d.]+%\s+[\d.]+%"
    r"\s+\[\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*\]\s+(EpochBlock_\d+)", re.M)


def measured_cycles(report_path: str, allow_ec: bool = False) -> dict[int, dict]:
    """
    {epoch_index -> {kind, npu_cycles, sw_cycles, dur_ms}} from an EC-OFF
    npu_profiler report.

    The `CPU cycles [a b c]` triple is [mcu_setup, npu_busy, mcu_post] in MCU
    cycles at 800 MHz; (a+b+c)/800e6 reproduces the row's own `dur`. So:

        HW epoch: NPU cycles @1GHz = b * 1.25
        SW epoch: seconds          = c / 800e6   (Cortex-M55 work, not NPU)

    Summed over mobilenetv2_article's 54 epochs this gives 19,928,949 against
    the profiler's own core-only 19,932,115 -- 0.016% apart.

    These numbers are already what an EC-ON deployment delivers: measured
    EC-on time is EC-off npu_core +0.2% to +2.7% across five networks, because
    the epoch controller's whole benefit is removing the MCU setup that the
    middle column already excludes. Do not sum `dur_ms` for a deployment
    estimate -- that includes the setup EC removes.

    Must be an EC-OFF report unless `allow_ec` is set: with the epoch
    controller on the profiler collapses every epoch into one row and per-epoch
    data does not exist, so reading one by accident would hand the caller a
    single number where it expected many. Only ec_compare.py sets it.
    """
    text = open(report_path, errors="replace").read()
    n = lambda s: int(s.replace(",", ""))
    out: dict[int, dict] = {}
    for _cid, kind, dur, pre, mid, post, name in _ROW.findall(text):
        kind = kind or "HW"
        k = int(name.split("_", 1)[1])
        row = {
            "kind": kind,
            "npu_cycles": n(mid) * MCU_TO_NPU,
            "sw_cycles": n(post) if kind.startswith(("SW", "HYBRID")) else 0,
            "dur_ms": float(dur),
            "mcu_overhead_cycles": n(pre) + n(post),
        }
        if k in out:
            # One EpochBlock can carry several rows: a HYBRID row plus one or
            # more "extra HW.n" rows (6 of deeplabv3_320's 66). They are parts
            # of the same block, so ACCUMULATE - assigning would drop whichever
            # came first and lose its cycles silently.
            prev = out[k]
            prev["npu_cycles"] += row["npu_cycles"]
            prev["sw_cycles"] += row["sw_cycles"]
            prev["dur_ms"] += row["dur_ms"]
            prev["mcu_overhead_cycles"] += row["mcu_overhead_cycles"]
            # HW is only an honest label if every part is HW.
            if prev["kind"] == "HW" and kind != "HW":
                prev["kind"] = kind
        else:
            out[k] = row
    if len(out) == 1 and "epoch (EC)" in text and not allow_ec:
        # Refused by default: an EC-ON report has one collapsed row, so anything
        # that wanted per-epoch data would silently get a single number instead.
        # ec_compare.py passes allow_ec because comparing the two configurations
        # is exactly its job.
        raise ValueError(
            f"{report_path} holds a single 'epoch (EC)' row: this is an EC-ON "
            "build, which collapses every epoch into one and carries no "
            "per-epoch data. Recompile without --enable-epoch-controller.")
    if not out:
        n = re.search(r"n_nodes\s*:\s*(\d+)", text)
        io = re.findall(r"^\s+[IO]\[1/\d+\]\s+'([^']+)'", text, re.M)
        raise ValueError(
            f"{report_path} has no per-epoch table. The profiler connected "
            f"(board reports n_nodes={n.group(1) if n else '?'}, io={io}) but "
            "emitted no rows, which happens when the network.c passed to -c "
            "does not describe the firmware actually running. Reload the board "
            "for THIS model (drop --skip-load).")
    return out


# ==========================================================================
# On-target measurement: flash the network, run it, read back per-epoch cost.
# ==========================================================================
#
# Every step here can fail in a way that would otherwise produce a plausible
# but wrong sheet, so each one raises TargetError rather than degrade:
#
#   - no ST-LINK on USB            -> nothing to measure
#   - no serial port / unreadable  -> the profiler would probe /dev/ttyS0
#   - n6_loader non-zero           -> stale firmware still answers, with the
#                                     PREVIOUS network's epochs
#   - "Invalid firmware"           -> the validation app is not running (it
#                                     lives in AXISRAM1 and dies on power
#                                     cycle, so this is the common case)
#   - one epoch row only           -> an EC-ON build; per-epoch data does not
#                                     exist and summing it would be nonsense
#
# The dangerous failure is the fourth: a board still running the previous
# model answers happily and the numbers look reasonable. That is why the
# profile is matched against the build's own epoch set before it is accepted.

import glob as _glob
import os as _os
import subprocess as _sp

# The ST install lives outside the repo and differs per machine, so paths.py
# owns it - set STEDGEAI_ROOT to move it.  Re-exported under the names this
# module has always used, so callers reading npu_cost.N6_SCRIPTS still work.
import paths as _paths

STEDGEAI_ROOT = _paths.STEDGEAI_ROOT
N6_SCRIPTS    = _paths.N6_SCRIPTS
AI_RUNNER     = _paths.AI_RUNNER
# ST's stm_ai_runner needs tqdm/colorama/pyserial, which the project venv does
# not have; the system interpreter does. Taken from paths rather than
# sys.executable for exactly that reason.
TARGET_PYTHON = _paths.TARGET_PYTHON
BUILD_CONFIGS = ("N6-DK", "N6-DK-USB", "N6-Nucleo", "N6-Nucleo-USB", "N6-DK-legacy")


class TargetError(RuntimeError):
    """The board could not be programmed or measured. Never degrade past this."""


def find_target(port: str | None = None) -> str:
    """
    The serial port of a connected DK, verified usable.

    `port` forces one. Raises TargetError naming the specific missing piece.
    """
    for tool, what in ((_os.path.join(N6_SCRIPTS, "n6_loader.py"), "n6_loader.py"),
                       (_os.path.join(AI_RUNNER, "examples", "npu_profiler.py"),
                        "npu_profiler.py")):
        if not _os.path.exists(tool):
            raise TargetError(f"{what} not found at {tool} - is ST Edge AI installed?")
    if not _os.access(TARGET_PYTHON, _os.X_OK):
        raise TargetError(f"{TARGET_PYTHON} not executable; ST's stm_ai_runner "
                          "needs an interpreter with tqdm/colorama/pyserial")
    try:
        lsusb = _sp.run(["lsusb"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        lsusb = ""
    if lsusb and "STLINK" not in lsusb.upper() and "STMICRO" not in lsusb.upper():
        raise TargetError("no ST-LINK on USB - plug the STM32N6570-DK in, or pass "
                          "--estimate-only to skip the board entirely")
    ports = [port] if port else sorted(_glob.glob("/dev/ttyACM*"))
    if not ports:
        raise TargetError("ST-LINK present but no /dev/ttyACM* appeared; check the "
                          "USB cable is in the ST-LINK port, not the USB-C power port")
    for p in ports:
        try:
            with open(p, "rb+", buffering=0):
                return p
        except Exception as exc:
            last = exc
    raise TargetError(f"cannot open {ports[0]}: {last}. Add yourself to the "
                      "'dialout' group or check the udev ACL on it.")


def load_to_target(network_c: str, build_config: str = "N6-DK",
                   log_path: str | None = None, timeout: int = 600) -> None:
    """
    Flash the weights, build the validation app around `network_c`, and run it.

    Raises TargetError on any failure, with the tail of the loader log, because
    a half-failed load leaves the PREVIOUS network running and answering.
    """
    if build_config not in BUILD_CONFIGS:
        raise TargetError(f"unknown build config {build_config!r}; "
                          f"expected one of {', '.join(BUILD_CONFIGS)}")
    if not _os.path.exists(network_c):
        raise TargetError(f"no network.c at {network_c} - compile the model first")
    weights = _glob.glob(_os.path.join(_os.path.dirname(network_c),
                                       "network_atonbuf.*"))
    if not weights:
        raise TargetError(f"no network_atonbuf.* beside {network_c}; the build did "
                          "not emit a weights image, so there is nothing to flash")
    cmd = [TARGET_PYTHON, "n6_loader.py", "-nf", _os.path.abspath(network_c),
           "-bc", build_config, "--config", _os.path.join(N6_SCRIPTS, "config.json")]
    try:
        done = _sp.run(cmd, cwd=N6_SCRIPTS, capture_output=True, text=True,
                       timeout=timeout)
    except _sp.TimeoutExpired:
        raise TargetError(f"n6_loader timed out after {timeout}s")
    out = (done.stdout or "") + (done.stderr or "")
    if log_path:
        _os.makedirs(_os.path.dirname(log_path) or ".", exist_ok=True)
        open(log_path, "w").write(out)
    bad = ("Error" in out or "error:" in out.lower()) and "warning" not in out.lower()
    if done.returncode != 0 or bad:
        tail = "\n    ".join(out.strip().splitlines()[-12:])
        raise TargetError(f"n6_loader failed (exit {done.returncode}):\n    {tail}")
    if "Start operation achieved successfully" not in out:
        tail = "\n    ".join(out.strip().splitlines()[-12:])
        raise TargetError("n6_loader did not report a successful start; the board "
                          f"may be running stale firmware:\n    {tail}")


def profile_on_target(network_c: str, report_path: str, port: str,
                      timeout: int = 420, allow_ec: bool = False) -> dict[int, dict]:
    """
    Run npu_profiler against the loaded network; return `measured_cycles` of it.

    `report_path` keeps the raw report, which is the audit trail for the sheet.
    """
    cmd = [TARGET_PYTHON, _os.path.join("examples", "npu_profiler.py"),
           "--desc", f"serial:{port}:921600", "-c", _os.path.abspath(network_c)]
    env = dict(_os.environ, PYTHONPATH=AI_RUNNER,
               # ST's stm32msg_pb2.py predates protobuf 4.x and the C++
               # descriptor pool rejects it; the pure-Python one accepts it.
               PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
    try:
        done = _sp.run(cmd, cwd=AI_RUNNER, capture_output=True, text=True,
                       timeout=timeout, env=env)
    except _sp.TimeoutExpired:
        raise TargetError(f"npu_profiler timed out after {timeout}s")
    out = (done.stdout or "") + (done.stderr or "")
    _os.makedirs(_os.path.dirname(report_path) or ".", exist_ok=True)
    open(report_path, "w").write(out)
    if "Invalid firmware" in out:
        raise TargetError("board is not running the AiRunner validation app. It "
                          "lives in AXISRAM1 and is lost on power cycle - reload "
                          "it (this happens automatically unless --skip-load).")
    if "could not open port" in out or "not a valid path/descriptor" in out:
        raise TargetError(f"profiler could not use {port}; another process may hold it")
    try:
        return measured_cycles(report_path, allow_ec=allow_ec)
    except ValueError as exc:
        raise TargetError(f"{exc}") from None


def target_epoch_cycles(network_c: str, report_path: str, *,
                        port: str | None = None, build_config: str = "N6-DK",
                        load: bool = True, load_log: str | None = None,
                        expect_epochs: set[int] | None = None) -> dict[int, float]:
    """
    {epoch index: measured NPU cycles at 1 GHz} for one network, from the board.

    These are NPU-busy cycles with the MCU epoch-setup excluded, which is what
    an EC-ON deployment delivers (+0.2% to +2.7% measured over five networks).

    `expect_epochs` is the build's own set of costed epochs. Passing it is how
    a stale-firmware answer gets caught: a board still running the previous
    network replies with that network's epochs, and the numbers look perfectly
    reasonable.
    """
    p = find_target(port)
    if load:
        load_to_target(network_c, build_config, load_log)
    rows = profile_on_target(network_c, report_path, p)
    hw = {k: v["npu_cycles"] for k, v in rows.items() if v["kind"] == "HW"}
    sw = {k: v for k, v in rows.items() if v["kind"] != "HW"}
    if not hw:
        raise TargetError(f"{report_path} reported no HW epochs at all")
    if expect_epochs is not None and set(rows) != expect_epochs:
        # Strict equality, because it holds exactly on every network measured
        # (6 checked, got == expect in all). A subset test would pass a board
        # still running a LARGER network, which is the failure that produces a
        # wrong sheet that looks right.
        got = set(rows)
        raise TargetError(
            f"the board reported {len(got)} epochs but this build has "
            f"{len(expect_epochs)}"
            + (f"; extra {sorted(got - expect_epochs)[:6]}" if got - expect_epochs else "")
            + (f"; missing {sorted(expect_epochs - got)[:6]}" if expect_epochs - got else "")
            + ". The firmware is running a different network - reload it "
              "(drop --skip-load).")
    if sw:
        total_sw = sum(v["sw_cycles"] for v in sw.values()) / MCU_HZ * 1e3
        print(f"    note: {len(sw)} software/hybrid epoch(s), {total_sw:.2f} ms on "
              f"the Cortex-M55 - NOT NPU work and not in these cycles")
    return hw


def predicted_epoch_cycles(c_info_path: str) -> dict[int, float]:
    """
    {epoch index: predicted NPU cycles} from the calibrated model, no board.

    Held-out median error 4.7%, p90 59%; see the module docstring. Epochs that
    touch hyperRAM are priced by the compiler's own max_cycles instead, with a
    warning, because the model does not apply to them and refusing outright
    would make --estimate-only useless on exactly the networks that need it.
    """
    out, spilled = {}, []
    for k, f in epoch_features(c_info_path).items():
        if f["hyperram_bytes"]:
            spilled.append(k)
            out[k] = float(f["max_cycles"])
        else:
            out[k] = predict_epoch_cycles(f["compute_cycles"], f["flash_read_bytes"])
    if spilled:
        print(f"    WARNING: {len(spilled)} epoch(s) move data through hyperRAM; "
              "measured cost there spans 3.5-160 cyc/byte and is not predictable. "
              "Fell back to the compiler's max_cycles for those - profile on "
              "target for anything you intend to trust.")
    return out


def predicted_epoch_cycles_by_node(c_info: dict) -> dict[int, float]:
    """
    {node_id: predicted NPU cycles} from an already-loaded c_info dict.

    Same model as `predicted_epoch_cycles`, keyed by node id instead of epoch
    index, for callers that walk `graphs[0].nodes` directly.
    """
    import collections as _c
    ids = {p["name"]: p["id"] for p in c_info["memory_pools"]}
    flash_id, hyper_id = ids.get("octoFlash"), ids.get("hyperRAM")
    acc = _c.defaultdict(lambda: [0, 0])
    for a in c_info["memory_accesses"]:
        if a["mpool_id"] == flash_id:
            acc[a["node_id"]][0] += a["reads"]
        elif a["mpool_id"] == hyper_id:
            acc[a["node_id"]][1] += a["reads"] + a["writes"]
    out, spilled = {}, 0
    for e in c_info["power_estimates"]:
        f, h = acc[e["node_id"]]
        if h:
            spilled += 1
            out[e["node_id"]] = float(e["max_cycles"])
        else:
            out[e["node_id"]] = predict_epoch_cycles(e["compute_cycles"], f)
    if spilled:
        print(f"    WARNING: {spilled} epoch(s) touch hyperRAM; priced with the "
              "compiler's max_cycles because the model does not apply there")
    return out
