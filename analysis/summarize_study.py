"""
summarize_study.py -- what a search evaluated, what it cost and the Pareto front it found.

    python3 -m analysis.summarize_study results/vc1902_journal.log
    python3 -m analysis.summarize_study results/ve2802_terminal.log --seeds 4

Accepts a journal or a terminal log. A journal marks its seed trials; for a terminal log,
--seeds gives how many of the first trials were seeds.

Times:
  tool time      sum of the durations of every trial, failures included
  duration       first trial start to last trial end, with the workers in parallel
  workers busy   tool time over duration
"""

import argparse
import statistics

from dse.results import load_trials, pareto_front


def fmt_h(seconds):
    return f"{seconds / 3600:.1f} h"


def fmt_min(seconds):
    return f"{seconds / 60:.1f} min" if seconds < 5400 else fmt_h(seconds)


def has_16(trial, n=16):
    return any(v >= n for k, v in trial.params.items() if k.endswith("_instances"))


def instance_vector(trial, layers):
    return "-".join(str(trial.params.get(f"{l}_instances", 1)) for l in layers)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", help="journal or terminal log of a search")
    ap.add_argument("--study", help="study name, if the journal holds several")
    ap.add_argument("--seeds", type=int, help="seed trials at the start of a terminal log")
    ap.add_argument("--layers", default="w1,w3,w5,w7,w9,w11,w13",
                    help="divided layers, in the order of the instance vector")
    args = ap.parse_args()

    trials = load_trials(args.results, args.study)
    layers = args.layers.split(",")
    if args.seeds is not None:
        for t in trials:
            t.seeded = t.number < args.seeds

    ok = [t for t in trials if t.ok]
    pruned = [t for t in trials if t.state == "PRUNED"]
    failed = [t for t in trials if not t.ok and t.state != "PRUNED"]
    front = sorted(pareto_front(trials), key=lambda t: (t.values[1], -t.values[0], t.values[2]))

    # Repeated divisions: the same instances as an earlier trial. Among them, those whose
    # stream depths differ from every earlier trial of that division.
    seen, seen_full = {}, set()
    repeated = repeated_depth_only = 0
    for t in trials:
        div = t.division()
        full = tuple(sorted(t.params.items()))
        if div in seen:
            repeated += 1
            if full not in seen_full:
                repeated_depth_only += 1
        seen.setdefault(div, t.number)
        seen_full.add(full)

    print("TRIALS")
    print(f"  total                               {len(trials)}")
    print(f"    seed divisions                    {sum(t.seeded for t in trials)}")
    print(f"    proposed by the search            {sum(not t.seeded for t in trials)}")
    print(f"  completed                           {len(ok)}")
    print(f"  failed                              {len(failed)}")
    print(f"  rejected before compilation         {len(pruned)}")
    print(f"  completed, a layer in 16 instances  {sum(has_16(t) for t in ok)}")
    print(f"  failed, a layer in 16 instances     {sum(has_16(t) for t in failed)}")
    print(f"  distinct divisions                  {len(seen)}")
    print(f"  repeated divisions                  {repeated}")
    print(f"    differing only in stream depth    {repeated_depth_only}")

    if ok:
        lat = [t.latency_us for t in ok]
        til = [t.tiles for t in ok]
        thr = [t.throughput for t in ok]
        print("\nCOMPLETED TRIALS")
        print(f"  compute tiles   {min(til):.0f} to {max(til):.0f}")
        print(f"  throughput      {min(thr):.0f} to {max(thr):.0f} inf/s "
              f"({len({round(x, 1) for x in thr})} distinct values)")
        print(f"  latency         {min(lat):.1f} to {max(lat):.1f} us")
        print(f"  Pareto-optimal  {len(front)}, {len({t.division() for t in front})} distinct "
              f"divisions, throughputs {sorted({round(t.throughput) for t in front})}")

    timed = [t for t in trials if t.duration_s is not None]
    if timed:
        tool = sum(t.duration_s for t in timed)
        span = (max(t.complete for t in timed) - min(t.start for t in timed)).total_seconds()
        d_ok = [t.duration_s for t in timed if t.ok]
        d_bad = [t.duration_s for t in timed if not t.ok]
        print("\nTIME")
        print(f"  duration of the search              {fmt_h(span)}")
        print(f"  tool time                           {fmt_h(tool)}")
        print(f"  workers busy on average             {tool / span:.1f}")
        if d_ok:
            print(f"  completed trial, median / longest   {fmt_min(statistics.median(d_ok))} / "
                  f"{fmt_min(max(d_ok))}")
        if d_bad:
            print(f"  failed trial, median / shortest     {fmt_min(statistics.median(d_bad))} / "
                  f"{fmt_min(min(d_bad))}")
            print(f"  share of tool time in failures      {sum(d_bad) / tool:.0%}")
        # Trials still running when a search is stopped by hand all end in its last seconds,
        # failed. The search then effectively ended with the last trial before them.
        last = max(t.complete for t in timed)
        stopped = [t for t in timed if not t.ok and (last - t.complete).total_seconds() < 10]
        if len(stopped) >= 2:
            before = max(t.complete for t in timed if t not in stopped)
            print(f"  stopped together at the end         {len(stopped)} trials "
                  f"({', '.join(str(t.number) for t in stopped)}); last result before them "
                  f"at {fmt_h((before - min(t.start for t in timed)).total_seconds())}")
        running = [t for t in trials if t.state == "RUNNING"]
        if running:
            print(f"  never finished                      {len(running)} "
                  f"(trials {', '.join(str(t.number) for t in running)})")

    print("\nPARETO FRONT (throughput, latency and compute tiles)")
    print(f"  {'trial':>5}  {'instances':<18} {'tiles':>5}  {'inf/s':>7}  {'latency us':>10}")
    for t in front:
        print(f"  {t.number:>5}  {instance_vector(t, layers):<18} {t.tiles:>5.0f}  "
              f"{t.throughput:>7.1f}  {t.latency_us:>10.1f}")


if __name__ == "__main__":
    main()
