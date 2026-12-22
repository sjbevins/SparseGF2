"""What the analysis scripts share: the datasets and their configs, opening a dataset with SparseGF2's reader, the
command-line options, and writing the CSVs. A script in analysis/<figure>/ imports it with

    sys.path.insert(0, str(HERE.parent))
    import common
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ANALYSIS = Path(__file__).resolve().parent
SIMULATIONS = ANALYSIS.parent / "simulations"

# dataset -> its configs in simulations/ (simulations/README.md). The configs of a dataset write into one data folder,
# simulations/data/<dataset>; the first is the one a script reads unless it names another.
DATASETS = {
    "theta50": ["purification-transition/theta50.json"],
    "theta50-n512": ["purification-transition/theta50-n512.json"],
    "n1024": ["purification-transition/n1024.json"],
    "fp-10k": ["coding-front/fp-10k.json"],
    "fronts-100k": ["coding-front/fronts-100k.json"],
    "fp-large-n": ["coding-front/fp-large-n.json"],
    "part1": ["supporting/part1.json", "supporting/part1_beta1_to_p0.95.json"],
    "leaky-n2048": ["supporting/leaky-n2048.json"],
    "leaky-part2": ["supporting/leaky-part2.json"],
    "rate-distance": ["supporting/rate-distance_lowp.json", "supporting/rate-distance_n256.json",
                      "supporting/rate-distance_n512.json"],
    "prefix-iar": ["supporting/prefix-iar.json"],
    "astar-large": ["supporting/astar-large.json"],
    "iid-erasure": ["supporting/iid-erasure.json"],
}


def config_path(name: str, config: str | None = None) -> Path:
    """The config file of dataset `name`: its first, or `config` (one of its configs, e.g. "supporting/part1.json")."""
    if config is not None and config not in DATASETS[name]:
        raise ValueError(f"{config} is not a config of {name}")
    return SIMULATIONS / (config or DATASETS[name][0])


def load_config(name: str, config: str | None = None) -> dict:
    """The config of dataset `name`, as written in its JSON file."""
    return json.loads(config_path(name, config).read_text(encoding="utf-8"))


def open_study(name: str, data: dict, config: str | None = None):
    """SparseGF2's reader (sparsegf2.study.studydata) of dataset `name`, reading the folder data[name]."""
    from sparsegf2.study import studydata  # here, so that the scripts reading no data run without SparseGF2

    folder = Path(data[name])
    if not folder.is_dir():
        raise SystemExit(f"no data for {name} in {folder}: run `sparsegf2 study run {config or DATASETS[name][0]}` "
                         f"in simulations/, or give --data DIR or --dataset {name}=DIR")
    return studydata.open(config_path(name, config), data=folder)


def parser(description: str, here: Path, data: bool = True) -> argparse.ArgumentParser:
    """The options of every script: --out DIR (default: here/out) and, for one reading the simulation data (data),
    --data DIR (the datasets in DIR/<dataset>) and --dataset NAME=DIR (one dataset from another folder, repeatable)."""
    ap = argparse.ArgumentParser(description=description)
    if data:
        ap.add_argument("--data", default=str(SIMULATIONS / "data"), help="the folder of the datasets, DIR/<dataset>")
        ap.add_argument("--dataset", action="append", default=[], metavar="NAME=DIR",
                        help="read dataset NAME from DIR instead (repeatable)")
    ap.add_argument("--out", default=str(here / "out"), help="where to write the CSVs (default: out/)")
    return ap


def parse(ap: argparse.ArgumentParser) -> argparse.Namespace:
    """The parsed options, with args.out a Path and args.data {dataset: its folder}."""
    args = ap.parse_args()
    args.out = Path(args.out)
    if hasattr(args, "data"):
        data = {name: Path(args.data) / name for name in DATASETS}
        for item in args.dataset:
            name, _, folder = item.partition("=")
            if name not in DATASETS or not folder:
                ap.error(f"--dataset {item}: give NAME=DIR with NAME one of {', '.join(DATASETS)}")
            data[name] = Path(folder)
        args.data = data
    return args


def num(v) -> str:
    """A number as the CSVs write it: Python's shortest repr; empty for NaN and infinity."""
    v = float(v)
    return repr(v) if np.isfinite(v) else ""


def g6(v: float) -> float:
    """To 6 significant digits."""
    return float(f"{v:.6g}")


def write(path: Path, header: list, rows) -> None:
    """One CSV: the header, then the rows (each cell as csv.writer writes it, Unix line ends)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
