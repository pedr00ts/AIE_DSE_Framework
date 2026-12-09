"""
verify_divisions.py -- evaluate chosen divisions as trials of the search, keeping every file
the timing simulation writes, to check the objectives of the search against the board.

Each run is generated, built and simulated exactly as a trial of the search
(framework.generate_design, then make clean, all and profile) and read by the same function,
parse_aiesim_results. Unlike a trial, its workspace is kept, and its record adds the time
of every output word, the interval between consecutive inferences and the cycles of every
kernel from the profile of its tile.

    python3 -m dse.verify_divisions --topology examples/radioml_c7-32/topology_vc1902.json \\
        --results results/vc1902_journal.log --out ~/dse_verify \\
        --run M8=2-8-4-1-1-1-1 --run M8_real=2-8-4-1-1-1-1:real --run T85=trial85 \\
        --existing M8_hand=~/dissertacao/Radio-ML/Tutorial/aie_1x/radioml_top_w3_8@2-8-4-1-1-1-1

A division is given as the instances of the divisible layers in topology order
(2-8-4-1-1-1-1 for w1 to w13 of C7-32), as layer=n pairs (w3=8,w5=4), or as trialN, which
takes every parameter of trial N from --results, stream depths included. A suffix :zeros
or :real sets the weights written by the simulation driver; the default is the rtp_mode of
the topology file, as in the search.

--constraints NAME=FILE builds run NAME with a fixed placement (make all CONSTRAINTS=...),
as for a division the compiler fails to place, such as trial 155 on the VC1902.

--existing runs a hand-written design instead. It is copied next to itself, as
<dir>_verify_<name>, so the relative paths of its Makefile still resolve, and its input file
is replaced by the one of the topology's design, so every run simulates the same frames.
The copy is built with --existing-targets. @division names the division it implements, to
look up its board values.

Rerunning the same command with --collect reads the kept workspaces again without building.
"""

import argparse
import concurrent.futures
import csv
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess

from dse import framework as fw
from dse.dse_optimizer import FAILED, parse_aiesim_results
from dse.results import load_trials

# Values of the dissertation for the divisions measured on the VCK190 (Tables 5.10 and
# 5.11), keyed by the instances of w1 to w13. "search" is the trial of the VC1902 search,
# "hand_sim" the timing simulation of the hand-written graph.
REFERENCE = {
    "2-8-4-1-1-1-1": {"label": "M8", "board_thr": 2301.0, "board_lat_us": 1489.8,
                      "search_thr": 2405.7, "search_lat_us": 1187.9,
                      "hand_sim_thr": 2300.5, "hand_sim_lat_us": 1549.6},
    "2-8-2-1-1-2-1": {"label": "trial 61", "board_thr": 2301.0, "board_lat_us": 1504.0,
                      "search_thr": 2405.7, "search_lat_us": 1214.0},
    "2-8-2-4-4-2-1": {"label": "trial 85", "board_thr": 2299.0, "board_lat_us": 1327.3,
                      "search_thr": 2405.7, "search_lat_us": 986.5},
    "16-16-8-8-1-8-4": {"label": "trial 155", "board_thr": 2688.0, "board_lat_us": None,
                        "search_thr": 2745.2, "search_lat_us": 855.4},
}

# Files of a hand-written design left out of its copy: build and simulation outputs.
EXISTING_IGNORE = shutil.ignore_patterns(
    "Work", ".Xil", "libadf.a", "aiesimulator_output*", "x86simulator_output*", "log",
    "*.db", "Map_Report.csv", "pl_sample_counts*", "ISS_RPC_SERVER_PORT",
    ".AIE_SIM_CMD_LINE_OPTIONS", "__pycache__", "_ide")

_BOILERPLATE = {"main", "_main", "_main_init", "__cxa_finalize", "_fini"}
_PROFILE_ROW = re.compile(
    r"^\s*(?P<calls>\d+)\s+(?P<tot>\d+)\s+[\d.]+%\s+(?P<min>\d+)\s+(?P<avg>\d+)\s+(?P<max>\d+)"
    r"\s+(?P<tot_d>\d+)\s+[\d.]+%\s+(?P<min_d>\d+)\s+(?P<avg_d>\d+)\s+(?P<max_d>\d+)"
    r"\s+\d+\s+\d+\s+\d+\s+(?P<name>.+?)\s*$")


# --------------------------------------------------------------------------- divisions

def divisible_layers(topo):
    return [l["name"] for l in topo["layers"] if l.get("channel_split")]


def division_key(topo, params):
    return "-".join(str(int(params.get(f"{l}_instances", 1))) for l in divisible_layers(topo))


def parse_division(topo, spec, results):
    """Parameters of a division given as 2-8-4-..., w3=8,w5=4 or trialN."""
    if spec.startswith("trial"):
        if not results:
            raise SystemExit(f"{spec}: needs --results")
        number = int(spec[len("trial"):])
        for t in load_trials(results):
            if t.number == number:
                return dict(t.params)
        raise SystemExit(f"{spec}: not in {results}")
    params = {}
    if "=" in spec:
        for item in spec.split(","):
            layer, n = item.split("=")
            params[f"{layer.strip()}_instances"] = int(n)
    else:
        layers = divisible_layers(topo)
        counts = [int(x) for x in spec.split("-")]
        if len(counts) != len(layers):
            raise SystemExit(f"{spec}: {len(counts)} values for the {len(layers)} "
                             f"divisible layers {', '.join(layers)}")
        for layer, n in zip(layers, counts):
            params[f"{layer}_instances"] = n
    return params


def parse_runs(topo, specs, results):
    """NAME=DIVISION[:zeros|:real] -> (name, params, rtp)."""
    runs = []
    for spec in specs:
        name, _, rest = spec.partition("=")
        if not rest:
            raise SystemExit(f"--run {spec}: expected NAME=DIVISION[:zeros|:real]")
        division, _, rtp = rest.partition(":")
        rtp = rtp or topo.get("rtp_mode", "zeros")
        if rtp not in ("zeros", "real"):
            raise SystemExit(f"--run {spec}: weights must be zeros or real")
        params = fw.full_params(topo, parse_division(topo, division, results))
        runs.append({"name": name, "kind": "generated", "params": params, "rtp": rtp,
                     "division": division_key(topo, params)})
    return runs


def parse_existing(topo, specs):
    """NAME=PATH[@DIVISION] -> a hand-written design to copy and build."""
    runs = []
    for spec in specs:
        name, _, rest = spec.partition("=")
        path, _, division = rest.partition("@")
        src = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(os.path.join(src, "Makefile")):
            raise SystemExit(f"--existing {spec}: no Makefile in {src}")
        if division:
            division = division_key(topo, fw.full_params(topo, parse_division(topo, division, None)))
        runs.append({"name": name, "kind": "existing", "source": src,
                     "copy": f"{src.rstrip(os.sep)}_verify_{name}", "rtp": "real",
                     "division": division or None})
    return runs


# ------------------------------------------------------------------------- build steps

STEP_NAMES = {"all": "compilation", "aiecom_sim": "compilation", "profile": "simulation"}


def log(name, msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] [{name}] {msg}", flush=True)

def make(cwd, goal, log_path, timeout_s=None, variables=()):
    """Run one make goal with its output in log_path. Returns the exit status or "timeout"."""
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(["make", goal, *variables], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # aiesimulator runs in children of make, so the whole group is stopped.
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return "timeout"


def build_and_simulate(name, make_dir, goals, sim_timeout_s, variables=()):
    """make clean, then each goal in order, as a trial does. The last goal is the simulation."""
    steps = []
    make(make_dir, "clean", os.path.join(make_dir, "verify_make_clean.log"))
    for i, goal in enumerate(goals):
        step = STEP_NAMES.get(goal, f"make {goal}")
        log_path = os.path.join(make_dir, f"verify_make_{goal}.log")
        log(name, f"{step} started (log: {log_path})")
        start = datetime.datetime.now()
        timeout = sim_timeout_s if i == len(goals) - 1 else None
        status = make(make_dir, goal, log_path, timeout, variables)
        minutes = round((datetime.datetime.now() - start).total_seconds() / 60, 1)
        steps.append({"goal": goal, "status": status, "minutes": minutes})
        outcome = "finished" if status == 0 else ("timed out" if status == "timeout"
                                                  else f"FAILED (exit {status})")
        log(name, f"{step} {outcome} after {minutes} min")
        if status != 0:
            break
    return steps


# ------------------------------------------------------------------- simulation output

def read_output_words(path):
    """[(time in ps, closes an inference)] for every word of a PLIO output file."""
    scale = {"ps": 1.0, "ns": 1.0e3, "us": 1.0e6}
    words = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("T "):
                parts = line.split()
                words.append([float(parts[1]) * scale[parts[2]], False])
            elif line.startswith("TLAST") and words:
                words[-1][1] = True
    return words


def inferences_from_words(words):
    """First and last word of each inference, delimited by TLAST."""
    out, start = [], None
    for ts, last in words:
        if start is None:
            start, n = ts, 0
        n += 1
        if last:
            out.append({"first_ps": start, "last_ps": ts, "words": n})
            start = None
    if start is not None:
        out.append({"first_ps": start, "last_ps": words[-1][0], "words": n, "no_tlast": True})
    return out


def demangle(names):
    try:
        res = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True,
                             text=True, check=True)
        return res.stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return list(names)


def short_kernel_name(demangled):
    """conv1d_template<512u, 32u, 4u, 7u, 896u, 4u, 16>::run(...) -> conv1d_template<512,32,4,7,896,4,16>"""
    head = demangled.split("::run(")[0] if "::run(" in demangled else demangled
    return re.sub(r"(\d+)u\b", r"\1", head).replace(" ", "")


def read_profiles(out_dir, sim_iters, aie_mhz):
    """Cycles of every function of every tile, from the profile_funct_*.txt reports."""
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "profile_funct_*.txt"))):
        tile = os.path.basename(path)[len("profile_funct_"):-len(".txt")]
        with open(path, errors="replace") as fh:
            text = fh.read()
        total = re.search(r"Total cycle count\s*:\s*(\d+)", text)
        # The first table lists each function once; the rest of the report repeats it.
        table = text.split("Calls  Cycles tot")[1] if "Calls  Cycles tot" in text else ""
        table = table.split("Calls  Cycles tot")[0]
        for line in table.splitlines():
            m = _PROFILE_ROW.match(line)
            if not m:
                continue
            name = m.group("name").split()[-1]
            if name in _BOILERPLATE or name.startswith("_GLOBAL__"):
                continue
            rows.append({"tile": tile, "mangled": name, "calls": int(m.group("calls")),
                         "avg_cycles": int(m.group("avg")),
                         "avg_cycles_with_callees": int(m.group("avg_d")),
                         "total_cycles_with_callees": int(m.group("tot_d")),
                         "tile_total_cycles": int(total.group(1)) if total else None})
    for row, dem in zip(rows, demangle([r["mangled"] for r in rows])):
        row["kernel"] = short_kernel_name(dem)
        row["us_per_inference"] = round(row["total_cycles_with_callees"] / sim_iters / aie_mhz, 2)
    return rows


def collect(run, make_dir, sim_iters, output_port, aie_mhz):
    out_dir = os.path.join(make_dir, "aiesimulator_output")
    record = {"make_dir": make_dir}

    # The objectives exactly as a trial of the search records them.
    result = parse_aiesim_results(make_dir, sim_iters, output_port)
    record["failed"] = result == FAILED
    if not record["failed"]:
        thr, lat_ps, tiles = result
        record.update(throughput=thr, latency_us=lat_ps / 1.0e6, compute_tiles=tiles)

    path = next((p for p in (os.path.join(out_dir, "data", f"{output_port}.txt"),
                             os.path.join(out_dir, f"{output_port}.txt")) if os.path.exists(p)),
                None)
    if path:
        infs = inferences_from_words(read_output_words(path))
        record["inferences"] = [{"first_us": i["first_ps"] / 1e6, "last_us": i["last_ps"] / 1e6,
                                 "words": i["words"]} for i in infs]
        record["intervals_us"] = [round((b["first_ps"] - a["first_ps"]) / 1e6, 3)
                                  for a, b in zip(infs, infs[1:])]
    record["profile"] = read_profiles(out_dir, sim_iters, aie_mhz)

    ref = REFERENCE.get(run.get("division") or "")
    if ref and not record["failed"]:
        record["reference"] = ref
        record["vs_board_thr_pct"] = round(100 * (record["throughput"] / ref["board_thr"] - 1), 1)
        if ref.get("board_lat_us"):
            record["vs_board_lat_pct"] = round(100 * (record["latency_us"] / ref["board_lat_us"] - 1), 1)
    return record


# ------------------------------------------------------------------------------- runs

def execute(run, args, topo_path):
    topo = fw.load_topology(topo_path)
    sim_iters = topo.get("sim_iterations", 4)
    output_port = topo["layers"][-1]["ports"]["outputs"][0]
    sim_timeout = args.sim_timeout_h * 3600 if args.sim_timeout_h > 0 else None

    if run["kind"] == "generated":
        topo["rtp_mode"] = run["rtp"]
        workspace = os.path.join(args.out, run["name"])
        if args.collect:
            make_dir = fw.make_dir(topo, workspace)
        else:
            make_dir = fw.generate_design(topo, run["params"], workspace)
        goals = ["all", "profile"]
    else:
        make_dir = run["copy"]
        if not args.collect:
            if os.path.exists(make_dir):
                shutil.rmtree(make_dir)
            shutil.copytree(run["source"], make_dir, ignore=EXISTING_IGNORE)
            if not args.existing_keep_input:
                data_name = topo["framework"].get(
                    "input_file", topo["layers"][0]["ports"]["inputs"][0] + ".txt")
                src = os.path.join(fw.make_dir(topo, topo["_design_dir"]), "data", data_name)
                shutil.copy2(src, os.path.join(make_dir, "data", data_name))
        goals = args.existing_targets.split()

    variables = []
    if run.get("constraints"):
        placed = os.path.join(make_dir, "placement.aiecst")
        if not args.collect:
            shutil.copy2(run["constraints"], placed)
        variables.append(f"CONSTRAINTS={placed}")

    if args.dry_run:
        return {**run, "make_dir": make_dir, "goals": goals, "variables": variables,
                "dry_run": True}

    steps = None
    if not args.collect:
        fixed = f", placement fixed by {run['constraints']}" if run.get("constraints") else ""
        log(run["name"], f"started in {make_dir}{fixed}")
        steps = build_and_simulate(run["name"], make_dir, goals, sim_timeout, variables)
    build_failed = steps is not None and len(steps) < len(goals) or (
        steps and steps[-1]["status"] != 0 and steps[-1]["goal"] != goals[-1])
    if build_failed:
        # Nothing was simulated, so there is no output to read.
        record = {**run, "make_dir": make_dir, "failed": True}
    else:
        record = {**run, **collect(run, make_dir, sim_iters, output_port, args.aie_mhz)}
    if steps is not None:
        record["steps"] = steps
    with open(os.path.join(make_dir, "verify_result.json"), "w") as fh:
        json.dump(record, fh, indent=2)
    return record


def fmt(v, spec):
    width = int(re.match(r"\d*", spec).group() or 0)
    return format(v, spec) if isinstance(v, (int, float)) else "-".rjust(width)


def report(records, out):
    cols = ["name", "kind", "division", "rtp", "throughput", "latency_us", "compute_tiles",
            "board_thr", "board_lat_us", "vs_board_thr_pct", "vs_board_lat_pct",
            "search_thr", "search_lat_us", "intervals_us", "status"]
    lines = []
    for r in records:
        ref = r.get("reference") or REFERENCE.get(r.get("division") or "", {})
        steps = r.get("steps") or []
        status = "failed" if r.get("failed") else "ok"
        if steps and steps[-1]["status"] != 0:
            status = f"{steps[-1]['goal']}: {steps[-1]['status']}"
        lines.append({"name": r["name"], "kind": r["kind"], "division": r.get("division"),
                      "rtp": r["rtp"], "throughput": r.get("throughput"),
                      "latency_us": r.get("latency_us"), "compute_tiles": r.get("compute_tiles"),
                      "board_thr": ref.get("board_thr"), "board_lat_us": ref.get("board_lat_us"),
                      "vs_board_thr_pct": r.get("vs_board_thr_pct"),
                      "vs_board_lat_pct": r.get("vs_board_lat_pct"),
                      "search_thr": ref.get("search_thr"), "search_lat_us": ref.get("search_lat_us"),
                      "intervals_us": " ".join(str(x) for x in r.get("intervals_us", [])),
                      "status": status})
    with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(lines)

    # Every function of every tile of every run, to compare kernels between runs.
    pcols = ["run", "tile", "kernel", "calls", "avg_cycles", "avg_cycles_with_callees",
             "us_per_inference"]
    with open(os.path.join(out, "profile.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pcols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            for row in r.get("profile", []):
                w.writerow({"run": r["name"], **row})

    print(f"\n{'run':<12}{'division':<18}{'rtp':<6}{'inf/s':>9}{'lat us':>10}{'tiles':>6}"
          f"{'board inf/s':>12}{'board us':>10}{'d thr':>7}{'d lat':>7}  status")
    for l in lines:
        print(f"{l['name']:<12}{(l['division'] or '?'):<18}{l['rtp']:<6}"
              f"{fmt(l['throughput'], '9.1f')}{fmt(l['latency_us'], '10.1f')}"
              f"{fmt(l['compute_tiles'], '6.0f')}{fmt(l['board_thr'], '12.0f')}"
              f"{fmt(l['board_lat_us'], '10.1f')}{fmt(l['vs_board_thr_pct'], '6.1f')}%"
              f"{fmt(l['vs_board_lat_pct'], '6.1f')}%  {l['status']}".replace(" -%", "  -"))
    print(f"\nSummary in {os.path.join(out, 'summary.csv')}, kernel cycles in "
          f"{os.path.join(out, 'profile.csv')}. Every run keeps verify_result.json and its "
          f"aiesimulator_output in its workspace.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--topology", required=True)
    ap.add_argument("--out", required=True, help="directory for the generated workspaces")
    ap.add_argument("--results", help="journal or terminal log, for divisions given as trialN")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=DIVISION[:RTP]")
    ap.add_argument("--existing", action="append", default=[], metavar="NAME=PATH[@DIVISION]")
    ap.add_argument("--constraints", action="append", default=[], metavar="NAME=FILE",
                    help="placement constraints (.aiecst) for run NAME")
    ap.add_argument("--existing-targets", default="aiecom_sim profile",
                    help="make goals of a hand-written design after clean, the simulation last "
                         "(default: %(default)s)")
    ap.add_argument("--existing-keep-input", action="store_true",
                    help="keep the input file of a hand-written design instead of the topology's")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim-timeout-h", type=float, default=12.0,
                    help="stop a simulation after this many hours, 0 for no limit")
    ap.add_argument("--aie-mhz", type=float, default=1250.0, help="AIE clock, for the profile in us")
    ap.add_argument("--collect", action="store_true", help="read the kept workspaces, build nothing")
    ap.add_argument("--dry-run", action="store_true",
                    help="generate the workspaces and copies, and print what would run")
    args = ap.parse_args()

    topo = fw.load_topology(args.topology)
    args.out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(args.out, exist_ok=True)
    # Hand-written designs first, so the reference runs start in the first wave.
    runs = parse_existing(topo, args.existing) + parse_runs(topo, args.run, args.results)
    if not runs:
        ap.error("give at least one --run or --existing")
    names = [r["name"] for r in runs]
    if len(set(names)) != len(names):
        ap.error("run names must be unique")
    for spec in args.constraints:
        name, _, path = spec.partition("=")
        path = os.path.abspath(os.path.expanduser(path))
        if name not in names:
            ap.error(f"--constraints {spec}: no run named {name}")
        if not os.path.isfile(path):
            ap.error(f"--constraints {spec}: {path} does not exist")
        next(r for r in runs if r["name"] == name)["constraints"] = path

    for r in runs:
        where = r["copy"] if r["kind"] == "existing" else os.path.join(args.out, r["name"])
        print(f"{r['name']:<12} {r['kind']:<9} {r.get('division') or '?':<18} "
              f"weights {r['rtp']:<5} -> {where}")

    records, done = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, r, args, topo["_path"]): r for r in runs}
        for fut in concurrent.futures.as_completed(futures):
            r = futures[fut]
            try:
                rec = fut.result()
            except Exception as e:  # one broken run must not stop the others
                rec = {**r, "failed": True, "error": f"{type(e).__name__}: {e}"}
                log(r["name"], rec["error"])
            if args.dry_run:
                extra = " ".join(rec.get("variables", []))
                print(f"[{r['name']}] would run make clean, then {' '.join(rec.get('goals', []))}"
                      f"{' ' + extra if extra else ''} in {rec.get('make_dir')}")
            else:
                done += 1
                result = ("no valid output, recorded as failed" if rec.get("failed") else
                          f"{rec['throughput']:.1f} inf/s, {rec['latency_us']:.1f} us, "
                          f"{rec['compute_tiles']:.0f} compute tiles")
                log(r["name"], f"run finished: {result}  ({done} of {len(runs)} done)")
            records.append(rec)

    if not args.dry_run:
        order = {n: i for i, n in enumerate(names)}
        records.sort(key=lambda r: order[r["name"]])
        with open(os.path.join(args.out, "verify_results.json"), "w") as fh:
            json.dump(records, fh, indent=2, default=str)
        report(records, args.out)


if __name__ == "__main__":
    main()
