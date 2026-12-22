"""Check that the simulation data reproduce, bit for bit, from the configs.

A trajectory of graph g at a condition (n, beta, p) depends only on the master seeds and on (n, beta, p, g, c), not on
how many graphs a run draws. So running a dataset's configs with one graph per condition reproduces graph 0 of every
condition at a small fraction of the cost. This script does that, digests the trajectory of graph 0 (circuit 0) of
every condition with SparseGF2's digest (sparsegf2.study.digest), and compares it with digests/<dataset>.json(.gz),
made from our data.

    python check_data.py                     # every dataset, one graph per condition (see README for the time)
    python check_data.py part1 prefix-iar    # only these datasets
    python check_data.py --data DIR          # compare the data in DIR/<dataset> (a full regeneration) instead
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sparsegf2.study import config, digest, planner, store

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import common  # noqa: E402  (the datasets and their configs)


def expected(name: str) -> dict:
    """The stored digests of dataset `name`: {condition folder: digest of its graph 0}."""
    path = HERE / "digests" / f"{name}.json"
    if not path.exists():
        path = path.with_suffix(".json.gz")
    text = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return json.loads(text)["graph0"]


def conditions(name: str) -> list[str]:
    """The condition folders of every config of dataset `name`, sorted."""
    names = set()
    for c in common.DATASETS[name]:
        plan = planner.make(config.load(HERE / c), scan=False)
        names.update(cond.folder.name for cond in plan.conditions)
    return sorted(names)


def graph0_digests(data: Path, names: list[str]) -> dict:
    """{condition: the digest of its trajectory of graph 0, circuit 0}, for the conditions of `names` stored in data."""
    out = {}
    for name in names:
        folder = data / "conditions" / name
        if not store.segments(folder):
            continue
        s = digest.read_condition(folder)
        rows = [i for i in range(len(s["g"])) if s["g"][i] == 0 and s["c"][i] == 0]
        if rows:
            out[name] = digest.trajectory_digests(s)[rows[0]].hex()
    return out


def run(name: str, graphs: int, scratch: Path) -> Path:
    """Run the configs of dataset `name` with `graphs` graphs per condition into scratch/<name>; the data folder."""
    data = scratch / name
    for c in common.DATASETS[name]:
        cfg = json.loads((HERE / c).read_text(encoding="utf-8"))
        g = cfg["sampling"]["graphs_per_beta"]
        # a per-size table of graph counts keeps its sizes, each with `graphs` graphs
        cfg["sampling"]["graphs_per_beta"] = {n: graphs for n in g} if isinstance(g, dict) else graphs
        cfg["location"]["data"] = str(data)
        path = scratch / Path(c).name
        path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        with open(scratch / f"{name}.log", "a", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-m", "sparsegf2.cli", "study", "run", str(path)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    return data


def check(name: str, data: Path | None, graphs: int, scratch: Path) -> bool:
    """Compare graph 0 of every condition of dataset `name` with its stored digests; print one line."""
    t0 = time.perf_counter()
    want = expected(name)
    if data is None:
        data = run(name, graphs, scratch)
    names = conditions(name)
    got = graph0_digests(data, names)
    missing = [c for c in names if c not in got]
    differ = [c for c in got if got[c] != want.get(c)]
    ok = not missing and not differ
    result = "all identical" if ok else f"{len(differ)} differ, {len(missing)} missing (e.g. {(differ + missing)[0]})"
    minutes = (time.perf_counter() - t0) / 60
    print(f"{name}: {len(got)} of {len(names)} conditions compared, {result} ({minutes:.1f} min)", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Check that the simulation data reproduce bit for bit from the configs.")
    ap.add_argument("datasets", nargs="*", default=list(common.DATASETS), help="the datasets (default: all)")
    ap.add_argument("--graphs", type=int, default=1, help="graphs per condition to run (default 1)")
    ap.add_argument("--keep", metavar="DIR", help="run into DIR and keep the data (default: a temporary folder)")
    ap.add_argument("--data", metavar="DIR", help="compare the data in DIR/<dataset> instead of running")
    args = ap.parse_args()
    for name in args.datasets:
        if name not in common.DATASETS:
            ap.error(f"unknown dataset {name}: one of {', '.join(common.DATASETS)}")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(args.keep or tmp).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        ok = [check(name, Path(args.data) / name if args.data else None, args.graphs, scratch)
              for name in args.datasets]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
