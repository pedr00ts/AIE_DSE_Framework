"""
dse_optimizer.py -- search the divisions of a network declared in a topology file.

Each trial takes a division proposed by the multi-objective TPE, checks it, generates its
graph, application and weights in a copy of the design directory, compiles it and runs the
timing simulation through the designer's Makefile, and returns its throughput, latency and
compute tiles. Every result is appended to an Optuna journal, so a search can be inspected
while it runs and resumed after an interruption by running the same command again.

    python3 -m dse.dse_optimizer --topology examples/radioml_c7-32/topology_vc1902.json

The Makefile in the design's make_subdir must provide three targets: clean, all (compile
for the timing simulation) and profile (run aiesimulator with profiling enabled).
"""

import argparse
import datetime
import glob
import os
import shutil
import subprocess

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from dse import framework as fw

# Returned by a trial that fails to compile or to complete its simulation. Zero throughput,
# a latency of 1000 s and 1e6 tiles are worse than any valid design in every objective, so
# every valid division dominates it and the TPE counts it among the poor divisions.
FAILED = (0.0, 1.0e15, 1.0e6)

STREAM_DEPTHS = [128, 256, 512, 1024]

_ERROR_KEYWORDS = ("error", "fault", "undefined", "cannot", "overflow", "exceed",
                   "out of memory", "does not fit", "failed", "abort", "segmentation")


def summarize_output(text, max_lines=25):
    """The lines of a build or simulation log that explain a failure, or its tail."""
    if not text or not text.strip():
        return "(no output captured)"
    lines = text.splitlines()
    hits = [ln for ln in lines if any(k in ln.lower() for k in _ERROR_KEYWORDS)]
    chosen = (hits or lines)[-max_lines:]
    tag = "matching error lines" if hits else "last lines"
    return f"({tag}, {len(chosen)} of {len(lines)})\n" + "\n".join(chosen)


def parse_aiesim_results(make_dir, sim_iters, output_port):
    """
    Read the three objectives from the output of the timing simulation.

      latency     time of the first result of the last layer, in ps
      throughput  intervals between the first and last results over the time between them
      tiles       profile files written by the simulator, one per tile running a kernel
    """
    out_dir = os.path.join(make_dir, "aiesimulator_output")
    tiles = len(glob.glob(os.path.join(out_dir, "profile_funct_*.xml")))

    candidates = [os.path.join(out_dir, "data", f"{output_port}.txt"),
                  os.path.join(out_dir, f"{output_port}.txt")]
    path = next((p for p in candidates if os.path.exists(p)), None)

    scale = {"ps": 1.0, "ns": 1.0e3, "us": 1.0e6}
    first_ts = last_ts = None
    n_ts = 0
    if path is not None:
        with open(path) as fh:
            for line in fh:
                if line.startswith("T "):
                    parts = line.split()
                    if len(parts) >= 3:
                        ts = float(parts[1]) * scale.get(parts[2], 1.0)
                        if first_ts is None:
                            first_ts = ts
                        last_ts = ts
                        n_ts += 1

    if first_ts is None:
        print(f"[{os.path.basename(os.path.dirname(make_dir))}] no output from the "
              f"simulation, a deadlock; recorded as failed")
        return FAILED

    if n_ts < sim_iters:
        print(f"[{os.path.basename(os.path.dirname(make_dir))}] only {n_ts} output "
              f"transactions for {sim_iters} inferences; the throughput rests on fewer intervals")
    span = last_ts - first_ts
    throughput = (sim_iters - 1) / span * 1.0e12 if span > 0 else 0.0
    if throughput == 0.0:
        return FAILED
    return throughput, first_ts, float(tiles)


def suggest_division(trial, topo):
    """Draw the instances of every layer and the depth of every stream leaving a divided layer."""
    params = {}
    for layer in topo["layers"]:
        for key, choices in layer.get("search_space", {}).items():
            name = f"{layer['name']}_{key}"
            params[name] = trial.suggest_categorical(name, choices)
    for edge in topo["edges"]:
        name = f"fifo_{edge['src']}_{edge['dst']}"
        if edge.get("search_fifo", False) and params.get(f"{edge['src']}_instances", 1) > 1:
            params[name] = trial.suggest_categorical(name, STREAM_DEPTHS)
        else:
            params[name] = 0
    return fw.full_params(topo, params)


def run_step(args, cwd, trial_number, stage):
    res = subprocess.run(args, cwd=cwd, capture_output=True, text=True, errors="replace")
    if res.returncode != 0:
        print(f"\n[Trial {trial_number}] {stage} ERROR:\n"
              f"{summarize_output(res.stdout + chr(10) + res.stderr)}")
        raise subprocess.CalledProcessError(res.returncode, stage)
    return res


def make_objective(topo, work_dir):
    def objective(trial):
        params = suggest_division(trial, topo)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        print(f"[I {stamp}] Trial {trial.number} started with parameters: {params}", flush=True)

        try:
            fw.check_division(topo, params)
        except fw.InfeasibleDivision as e:
            print(f"[Trial {trial.number}] rejected before compilation: {e}")
            raise optuna.TrialPruned(str(e))

        workspace = os.path.join(work_dir, f"trial_{trial.number}")
        try:
            target = fw.generate_design(topo, params, workspace)
            subprocess.run(["make", "clean"], cwd=target,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            build = run_step(["make", "all"], target, trial.number, "COMPILATION")
            run_step(["make", "profile"], target, trial.number, "SIMULATION")

            output_port = topo["layers"][-1]["ports"]["outputs"][0]
            result = parse_aiesim_results(target, topo.get("sim_iterations", 4), output_port)
            if result == FAILED:
                print(f"\n[Trial {trial.number}] build output:\n{summarize_output(build.stdout)}")
            return result
        except (subprocess.CalledProcessError, UnicodeDecodeError, OSError, ValueError) as e:
            if not isinstance(e, subprocess.CalledProcessError):
                print(f"\n[Trial {trial.number}] {type(e).__name__}: {e}")
            return FAILED
        finally:
            # Each workspace takes several hundred MB; only the objectives are kept.
            shutil.rmtree(workspace, ignore_errors=True)

    return objective


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--topology", required=True, help="topology file of the network")
    ap.add_argument("--journal", help="journal file (default: <study_name>.journal.log, "
                    "next to the topology file)")
    ap.add_argument("--work-dir", help="where trial workspaces are created "
                    "(default: dse_work/<study_name>, next to the topology file)")
    ap.add_argument("--trials", type=int, default=500, help="total trials, seeds included")
    ap.add_argument("--workers", type=int, default=4, help="trials run at the same time")
    args = ap.parse_args()

    topo = fw.load_topology(args.topology)
    base = os.path.dirname(topo["_path"])
    study_name = topo.get("study_name", topo.get("network_name", "dse"))
    journal = args.journal or os.path.join(base, f"{study_name}.journal.log")
    work_dir = os.path.abspath(args.work_dir or os.path.join(base, "dse_work", study_name))
    os.makedirs(work_dir, exist_ok=True)

    study = optuna.create_study(
        study_name=study_name,
        storage=JournalStorage(JournalFileBackend(journal)),
        directions=["maximize", "minimize", "minimize"],
        sampler=optuna.samplers.TPESampler(n_startup_trials=10),
        load_if_exists=True,
    )
    done = len(study.trials)
    print(f"Design: {topo['_design_dir']}\nJournal: {journal} ({done} trials already recorded)")

    objective = make_objective(topo, work_dir)

    # Seed divisions run first, on a new study only, so known designs are part of the result.
    seeds = topo.get("warm_start_trials", []) if done == 0 else []
    if seeds:
        for params in seeds:
            study.enqueue_trial(params)
        print(f"Evaluating {len(seeds)} seed division(s)")
        study.optimize(objective, n_trials=len(seeds), n_jobs=min(args.workers, len(seeds)))

    remaining = args.trials - len(study.trials)
    if remaining > 0:
        print(f"Running {remaining} trials, {args.workers} at a time")
        study.optimize(objective, n_trials=remaining, n_jobs=args.workers)

    valid = [t for t in study.trials if t.state == TrialState.COMPLETE and t.values[0] > 0]
    print(f"\n{len(study.trials)} trials, {len(valid)} valid. "
          f"Summarize with: python3 -m analysis.summarize_study {journal}")


if __name__ == "__main__":
    main()
