#!/usr/bin/env python3
"""Score a pipeline cut of a flat .pi graph: stage compute, cut bytes, transfer time.

Reproduces, outside PREESM, what AutoDelaysTask3 / AutoPartitionTask compute
when they elect cuts, so a cut reported by PREESM can be checked and priced
without rerunning Eclipse.

    python scripts/stages/stage_cost.py build/pi/<model>.pi \
        --timings build/timings/<model>.xls \
        --cut-after CONV2D_BIAS_20 --cut-after ADD_SAME_9 \
        --speed 0.267

What it reads
  <model>.pi      the flat PiSDF written by conversion/main.py: <node> for
                  actors/forks/broadcasts, <port expr=...> for token rates,
                  <edge kind="fifo" type=...> for the FIFOs.
  <model>.xls     the PREESM cost sheet written by timing/actor_timings.py:
                  sheet "Timings", column "x86", one row per actor, in NPU
                  core cycles (1 cycle = 1 ns at 1 GHz on the STM32N6570-DK).

What it computes, mirroring the Java
  rank(a)         ASAP longest-path level on the data graph (cfg edges ignored)
  cut at rank r   every FIFO (u,v) with rank(u) < r <= rank(v)
  stage(a)        number of elected cuts a stands downstream of, by forward
                  BFS from the cuts' target actors  (AutoPartitionTask does
                  this instead of comparing ranks, because a cut found on the
                  reversed ranking separates by ALAP position)
  memSize         sum over the cut's FIFOs of tokens x sizeof(type)
  linkMemSize     same, minus the weight-side FIFOs.  A weight-side actor has
                  no incoming data FIFO, plus any fork/broadcast fed only by
                  weight-side actors; a FIFO is link traffic iff its source is
                  not weight-side.  Only linkMemSize pays transfer time -- a
                  stage reads its own weights from its own flash.
  stageCost       compute + linkMemSize(in)/speed + linkMemSize(out)/speed,
                  both bounding cuts charged, as v3 does.

--speed is bits per timing unit, i.e. link bits/s divided by the clock in Hz.
At 1 GHz, 267 Mbit/s -> 0.267.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, deque

TYPE_BYTES = {"int8_t": 1, "uint8_t": 1, "int16_t": 2, "int32_t": 4,
              "uint32_t": 4, "float": 4, "double": 8, "int": 4, "char": 1}

GML = "{http://graphml.graphdrawing.org/xmlns}"


def read_pi(path):
    """-> (actors, fifos). actors: id -> kind. fifos: list of dicts."""
    root = ET.parse(path).getroot()
    graph = root.find(f"{GML}graph") if root.find(f"{GML}graph") is not None \
        else root.find("graph")
    tag = (lambda t: f"{GML}{t}") if graph.tag.startswith(GML) else (lambda t: t)

    actors, rates = {}, {}
    for node in graph.findall(tag("node")):
        kind = node.get("kind")
        if kind == "param":
            continue
        nid = node.get("id")
        actors[nid] = kind
        for port in node.findall(tag("port")):
            if port.get("kind") in ("input", "output"):
                rates[(nid, port.get("name"))] = int(port.get("expr"))

    fifos = []
    for edge in graph.findall(tag("edge")):
        if edge.get("kind") != "fifo":
            continue
        src, sport = edge.get("source"), edge.get("sourceport")
        dtype = edge.get("type", "int8_t")
        tokens = rates.get((src, sport))
        if tokens is None:                       # fall back on the sink rate
            tokens = rates.get((edge.get("target"), edge.get("targetport")), 0)
        fifos.append({"src": src, "sport": sport,
                      "tgt": edge.get("target"), "tport": edge.get("targetport"),
                      "type": dtype,
                      "bytes": tokens * TYPE_BYTES.get(dtype, 1)})
    return actors, fifos


def read_timings(path, model):
    """-> actor id -> cycles, from the 'Timings' sheet, column x86."""
    import xlrd
    sheet = xlrd.open_workbook(path).sheet_by_index(0)
    head = [str(sheet.cell_value(0, c)).strip() for c in range(sheet.ncols)]
    col = head.index("x86") if "x86" in head else 1
    out = {}
    for r in range(1, sheet.nrows):
        name = str(sheet.cell_value(r, 0)).strip()
        if not name:
            continue
        actor = name.split("/")[-1]              # "<model>/<ACTOR>"
        val = sheet.cell_value(r, col)
        try:
            out[actor] = int(float(val))
        except (TypeError, ValueError):
            pass
    return out


def graph_input_actors(pi_path, model):
    """The actor(s) that bring the per-iteration input in, from the sidecar.

    The structural weight-side rule has exactly one false positive -- the input
    loader also has no incoming data fifo -- and meta.json names it explicitly
    (graph_io.inputs[].actor), so it is excluded without matching on a name.
    """
    import json
    meta = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(pi_path))),
                        "meta", model + ".meta.json")
    if not os.path.exists(meta):
        return set(), None
    with open(meta) as fh:
        d = json.load(fh)
    return {e["actor"] for e in d.get("graph_io", {}).get("inputs", [])}, meta


def weight_side(actors, fifos):
    """Structural weight-side closure, as AutoDelaysTask3.isWeightSide."""
    incoming = defaultdict(list)
    for f in fifos:
        incoming[f["tgt"]].append(f["src"])

    cache = {}

    def is_ws(a):
        if a in cache:
            return cache[a]
        if not incoming[a]:                      # no incoming data fifo
            cache[a] = True
            return True
        if actors.get(a) not in ("fork", "broadcast"):
            cache[a] = False
            return False
        cache[a] = False                         # seed against cycles
        res = all(is_ws(p) for p in incoming[a])
        cache[a] = res
        return res

    return {a for a in actors if is_ws(a)}


def asap_ranks(actors, fifos):
    succ, indeg = defaultdict(list), defaultdict(int)
    for f in fifos:
        succ[f["src"]].append(f["tgt"])
        indeg[f["tgt"]] += 1
    rank = {a: 0 for a in actors}
    q = deque(a for a in actors if indeg[a] == 0)
    seen = 0
    while q:
        a = q.popleft()
        seen += 1
        for b in succ[a]:
            rank[b] = max(rank[b], rank[a] + 1)
            indeg[b] -= 1
            if indeg[b] == 0:
                q.append(b)
    if seen != len(actors):
        sys.exit("[ERROR] the .pi graph is not acyclic; cannot rank it")
    return rank


def cut_at_rank(fifos, rank, r):
    return [f for f in fifos if rank[f["src"]] < r <= rank[f["tgt"]]]


def downstream(fifos, seeds):
    succ = defaultdict(list)
    for f in fifos:
        succ[f["src"]].append(f["tgt"])
    out, q = set(seeds), deque(seeds)
    while q:
        a = q.popleft()
        for b in succ[a]:
            if b not in out:
                out.add(b)
                q.append(b)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pi")
    ap.add_argument("--timings", help="the .xls cost sheet; default build/timings/<model>.xls")
    ap.add_argument("--cut-after", action="append", default=[], metavar="ACTOR",
                    help="cut immediately after this actor's rank; repeatable")
    ap.add_argument("--cut-rank", action="append", type=int, default=[], metavar="R",
                    help="cut at this ASAP rank; repeatable")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="bits per timing unit (0.267 = 267 Mbit/s at 1 GHz); 0 = no transfer term")
    ap.add_argument("--clock-ghz", type=float, default=1.0,
                    help="to print cycles as ms (default 1.0 -> 1 cycle = 1 ns)")
    ap.add_argument("--with-weight-actors", dest="kernels_only", action="store_false",
                    default=True,
                    help="charge the weight-side actors' own cycles to their stage "
                         "(default: kernels only)")
    ap.add_argument("--all-fifos", action="store_true",
                    help="list the weight-side fifos of each cut too")
    ap.add_argument("--list-actors", action="store_true", help="print every actor with its rank and cost")
    args = ap.parse_args()

    model = os.path.basename(args.pi)[:-3]
    timings_path = args.timings or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(args.pi)))),
        "build", "timings", model + ".xls")

    actors, fifos = read_pi(args.pi)
    rank = asap_ranks(actors, fifos)
    ws = weight_side(actors, fifos)
    gin, meta_path = graph_input_actors(args.pi, model)
    ws -= gin                     # the input loader is real per-iteration work
    costs = read_timings(timings_path, model) if os.path.exists(timings_path) else {}
    if not costs:
        print(f"[WARN] no timing sheet at {timings_path}; compute columns will be 0")

    ranks = sorted({rank[a] + 1 for a in args.cut_after if a in actors} | set(args.cut_rank))
    missing = [a for a in args.cut_after if a not in actors]
    if missing:
        sys.exit(f"[ERROR] no such actor in the graph: {', '.join(missing)}")

    print(f"model      {model}")
    print(f"actors     {len(actors)}  ({sum(1 for a in actors if actors[a]=='actor')} actor, "
          f"{sum(1 for a in actors if actors[a]=='fork')} fork, "
          f"{sum(1 for a in actors if actors[a]=='broadcast')} broadcast)")
    print(f"fifos      {len(fifos)}   weight-side actors {len(ws)}"
          + (f"   graph input {'/'.join(sorted(gin))} (from {os.path.basename(meta_path)})"
             if gin else "   [no sidecar: input loader counted as weight-side]"))
    print(f"timings    {timings_path if costs else '(none)'}  "
          f"{len(costs)} entries, total {sum(costs.values()):,} cycles "
          f"= {sum(costs.values())/args.clock_ghz/1e6:.2f} ms")
    if args.list_actors:
        for a in sorted(actors, key=lambda a: (rank[a], a)):
            print(f"  rank {rank[a]:3d}  {a:22s} {costs.get(a,0):>10,} cyc"
                  f"{'   [weight-side]' if a in ws else ''}")

    if not ranks:
        return

    # cuts
    cuts = []
    for r in ranks:
        edges = cut_at_rank(fifos, rank, r)
        if not edges:
            sys.exit(f"[ERROR] rank {r} crosses no fifo")
        mem = sum(f["bytes"] for f in edges)
        link = sum(f["bytes"] for f in edges if f["src"] not in ws)
        cuts.append({"rank": r, "edges": edges, "mem": mem, "link": link,
                     "down": downstream(fifos, [f["tgt"] for f in edges])})

    print("\ncuts")
    for i, c in enumerate(cuts):
        t = c["link"] * 8 / args.speed / 1e6 if args.speed else 0.0
        print(f"  cut {i}  rank {c['rank']:3d}  {len(c['edges'])} fifo(s)  "
              f"memSize {c['mem']:>10,} B   link {c['link']:>10,} B "
              f"= {c['link']*8/1e6:.3f} Mbit" + (f"   transfer {t:.3f} ms" if args.speed else ""))
        shown = c["edges"] if args.all_fifos else [f for f in c["edges"] if f["src"] not in ws]
        for f in shown:
            flag = "  [weight]" if f["src"] in ws else ""
            print(f"           {f['src']}.{f['sport']} -> {f['tgt']}.{f['tport']}  "
                  f"{f['bytes']:>10,} B  {f['type']}{flag}")
        hidden = len(c["edges"]) - len(shown)
        if hidden:
            print(f"           ... + {hidden} weight-side fifo(s), "
                  f"{c['mem']-c['link']:,} B, not link traffic (--all-fifos to list)")

    # stages: an actor's index is the number of cuts it stands downstream of
    stage_of = {a: sum(1 for c in cuts if a in c["down"]) for a in actors}
    nstages = len(cuts) + 1
    print(f"\nstages ({nstages})   compute = sum of the sheet's cycles over the stage's actors")
    print("                     'kernels' drops the weight-side actors: their cost is the "
          "sheet's\n                     own estimate for streaming the whole blob, and the "
          "measured conv\n                     epochs already pay for their weights arriving. "
          "The input loader is kept.")
    tot_cyc = 0
    rows = []
    for s in range(nstages):
        members = [a for a in actors if stage_of[a] == s]
        cyc = sum(costs.get(a, 0) for a in members)
        cyc_k = sum(costs.get(a, 0) for a in members if a not in ws)
        tot_cyc += cyc_k if args.kernels_only else cyc
        ms = (cyc_k if args.kernels_only else cyc) / args.clock_ghz / 1e6
        tin = cuts[s - 1]["link"] * 8 / args.speed / 1e6 if (s > 0 and args.speed) else 0.0
        tout = cuts[s]["link"] * 8 / args.speed / 1e6 if (s < len(cuts) and args.speed) else 0.0
        rows.append((s, len(members), cyc, ms, tin, tout, ms + tin + tout))
        print(f"  stage_{s}  {len(members):3d} actors  all {cyc/args.clock_ghz/1e6:7.3f} ms   "
              f"kernels {cyc_k/args.clock_ghz/1e6:7.3f} ms"
              + (f"   + in {tin:.3f} + out {tout:.3f} = {ms+tin+tout:7.3f} ms" if args.speed else ""))

    tot_ms = tot_cyc / args.clock_ghz / 1e6
    comp = [r[3] for r in rows]
    print(f"\n  basis                    {'kernels only' if args.kernels_only else 'all actors'}")
    print(f"  monolithic compute       {tot_ms:.3f} ms  ({1000/tot_ms:.1f} fps)")
    print(f"  compute imbalance        {(max(comp)-min(comp))/ (sum(comp)/len(comp)) * 100:.1f} %"
          f"   (min {min(comp):.3f}  max {max(comp):.3f})")
    if args.speed:
        cost = [r[6] for r in rows]
        once = tot_ms + sum(c["link"] * 8 / args.speed / 1e6 for c in cuts)
        print(f"  bottleneck stage cost    {max(cost):.3f} ms  ({1000/max(cost):.1f} fps)"
              f"   {'stage_%d' % cost.index(max(cost))}")
        print(f"  end-to-end, each cut once {once:.3f} ms")
        print(f"  end-to-end, v3 stageCost {sum(cost):.3f} ms")
        print(f"  speedup vs monolithic    {tot_ms/max(cost):.2f}x")
    else:
        print(f"  bottleneck stage         {max(comp):.3f} ms  ({1000/max(comp):.1f} fps)"
              f"   speedup {tot_ms/max(comp):.2f}x")


if __name__ == "__main__":
    main()
