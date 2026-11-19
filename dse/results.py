"""
Reading the trials of a search, from either of the two records a search leaves:

  journal       the Optuna journal file the optimizer appends every result to
  terminal log  the optimizer's standard output, which prints every trial as it starts
                and Optuna's line for every trial as it finishes

Both give the same Trial records, so the analysis scripts accept either. The terminal log
is the only record of a search run without a journal, and also the only one holding the
error messages of failed trials.
"""

import ast
import datetime
import json
import re
from dataclasses import dataclass, field

# Objectives in optimizer order: throughput (inf/s, max), latency (ps, min), tiles (min).
# A trial that fails to compile or to complete its simulation returns this sentinel.
SENTINEL = (0.0, 9999999.0, 999.0)
PS_PER_US = 1.0e6


@dataclass
class Trial:
    number: int
    state: str                       # COMPLETE, PRUNED, FAIL or RUNNING
    values: tuple = None
    params: dict = field(default_factory=dict)
    start: datetime.datetime = None
    complete: datetime.datetime = None
    seeded: bool = False

    @property
    def ok(self):
        return self.state == "COMPLETE" and self.values is not None and self.values[0] > 0.0

    @property
    def throughput(self):
        return self.values[0]

    @property
    def latency_us(self):
        return self.values[1] / PS_PER_US

    @property
    def tiles(self):
        return self.values[2]

    @property
    def duration_s(self):
        if self.start and self.complete:
            return (self.complete - self.start).total_seconds()
        return None

    def division(self):
        """Instances of every layer, without the stream depths."""
        return tuple(sorted((k, v) for k, v in self.params.items() if k.endswith("_instances")))


def _is_journal(path):
    with open(path) as fh:
        first = fh.readline().strip()
    try:
        return "op_code" in json.loads(first)
    except ValueError:
        return False


def _load_journal(path, study_name=None):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    storage = JournalStorage(JournalFileBackend(path))
    if study_name is None:
        names = [s.study_name for s in optuna.get_all_study_summaries(storage)]
        if len(names) != 1:
            raise ValueError(f"{path} holds studies {names}; choose one with --study")
        study_name = names[0]
    study = optuna.load_study(study_name=study_name, storage=storage)
    return [Trial(number=t.number, state=t.state.name,
                  values=tuple(t.values) if t.values else None,
                  params=dict(t.params), start=t.datetime_start,
                  complete=t.datetime_complete,
                  seeded=bool(t.system_attrs.get("fixed_params")))
            for t in study.trials]


_TS = r"\[I (?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)\]\s+"
_STARTED = re.compile(_TS + r"Trial (?P<num>\d+) started with parameters: (?P<params>\{.*\})")
_FINISHED = re.compile(_TS + r"Trial (?P<num>\d+) finished with values: \[(?P<vals>[^\]]+)\]"
                       r"\s+and parameters: (?P<params>\{.*\})\.")
_PRUNED = re.compile(_TS + r"Trial (?P<num>\d+) pruned\.")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f")


def _load_terminal_log(path):
    trials = {}
    with open(path, errors="replace") as fh:
        for raw in fh:
            line = _ANSI.sub("", raw).strip()
            m = _STARTED.search(line)
            if m:
                n = int(m.group("num"))
                t = trials.setdefault(n, Trial(number=n, state="RUNNING"))
                t.start = _ts(m.group("ts"))
                t.params = ast.literal_eval(m.group("params"))
                continue
            m = _FINISHED.search(line)
            if m:
                n = int(m.group("num"))
                t = trials.setdefault(n, Trial(number=n, state="RUNNING"))
                t.state = "COMPLETE"
                t.values = tuple(float(x) for x in m.group("vals").split(","))
                t.complete = _ts(m.group("ts"))
                # Optuna's line holds only the sampled parameters; the optimizer's own line
                # also holds the fixed ones, so it is kept when present.
                if not t.params:
                    t.params = ast.literal_eval(m.group("params"))
                continue
            m = _PRUNED.search(line)
            if m:
                n = int(m.group("num"))
                t = trials.setdefault(n, Trial(number=n, state="RUNNING"))
                t.state = "PRUNED"
                t.complete = _ts(m.group("ts"))
    return [trials[n] for n in sorted(trials)]


def load_trials(path, study_name=None):
    """All trials of a search, in trial order, from a journal or a terminal log."""
    if _is_journal(path):
        return _load_journal(path, study_name)
    return _load_terminal_log(path)


def pareto_front(trials):
    """Valid trials not dominated in (max throughput, min latency, min tiles)."""
    ok = [t for t in trials if t.ok]
    front = []
    for p in ok:
        a = (-p.values[0], p.values[1], p.values[2])
        dominated = False
        for q in ok:
            b = (-q.values[0], q.values[1], q.values[2])
            if all(x <= y for x, y in zip(b, a)) and any(x < y for x, y in zip(b, a)):
                dominated = True
                break
        if not dominated:
            front.append(p)
    return front
