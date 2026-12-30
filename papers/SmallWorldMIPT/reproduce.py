"""Reproduce the figures of "Small-world networks yield tunable quantum codes at short circuit depth" (S. Bevins and
G. Bentsen): the Letter's Figs. 1-4 and the Supplemental Material's Figs. S1-S10.

    python reproduce.py list                 the figures and what each shows
    python reproduce.py figures [fig2 ...]   redraw figures from their plotted numbers (all of them if none is named)
    python reproduce.py check [fig2 ...]     redraw them and compare each, pixel by pixel, with the paper's
    python reproduce.py analysis fig3 [...] [--data DIR]
                                             make the figures' plotted numbers from the simulation data (default
                                             simulations/data) and compare them with figures/<name>/, CSV by CSV
    python reproduce.py check-data [name ...] [--data DIR] [--parallel K] [--graphs G]
                                             run simulations/check_data.py and save receipts in replicated/
    python reproduce.py custom-demo          run the 5-geometry extension demo into replicated/custom_geometries/
    python reproduce.py organize             refresh replicated/manifest.{json,js} and replicated/INDEX.md
    python reproduce.py serve [--port 8765] [--no-browser]
                                             open the interactive HTML guide and results browser

Each figure lives in figures/<name>/: its plotted numbers (one CSV per panel), one short script per panel, and
make_<name>.py, which draws the whole figure into figures/<name>/<name>.pdf, .png, and .svg. The paper's own figures
are in paper_figures/. The analysis that makes the plotted numbers is in analysis/<name>/ (analysis/README.md).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import functools
import http.server
import json
import os
import re
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPLICATED = HERE / "replicated"

FIGURES = {
    "fig1": "Tunable small-world monitored circuits: the graphs, the circuit, and the phase diagram at n = 256",
    "fig2": "Small-world code properties: rate and distance, domain walls, tension difference, and erasure",
    "fig3": "The short-depth coding transition: encoding fronts, their collapse, and the encoding time",
    "fig4": "The purification transition from the ring to fully rewired graphs: p_c, nu, z, and the collapses",
    "figS1": "Graph invariants of the simulated graphs against the rewiring angle",
    "figS2": "The ring and fully rewired graphs on the plane of depth and measurement rate",
    "figS3": "The exponent of the mean contiguous distance against the rewiring angle",
    "figS4": "The mean contiguous distance against depth at the code rate r = 0.25",
    "figS5": "The decoupling size A* at p = p_c/2",
    "figS6": "The encoding time against size at p = p_c/2",
    "figS7": "The encoding time between the ends",
    "figS8": "The finite-size-scaling fits at seven angles",
    "figS9": "Loss landscapes of the finite-size-scaling fits",
    "figS10": "The finite-size-scaling fit at each of the 50 angles: p_c, nu, and z",
}
DATASETS = [
    "theta50",
    "theta50-n512",
    "n1024",
    "fp-10k",
    "fronts-100k",
    "fp-large-n",
    "part1",
    "leaky-n2048",
    "leaky-part2",
    "rate-distance",
    "prefix-iar",
    "astar-large",
    "iid-erasure",
]
FIT = ("fig4", "figS8", "figS9", "figS10")  # these read the shared finite-size-scaling fit, analysis/fss
NO_DATA = ("figS1", "figS8", "figS9", "figS10")  # these read no simulation data (only the graphs, or the fit)


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "matplotlib", "scipy", "sparsegf2"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            out[pkg] = "not installed"
    try:
        import fitz

        out["pymupdf"] = fitz.VersionBind
    except Exception:
        out["pymupdf"] = "not installed"
    return out


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run(args, folder):
    """Run a Python script in folder; stop if it fails; return the seconds it took."""
    start = time.perf_counter()
    if subprocess.run([sys.executable, *args], cwd=folder).returncode:
        sys.exit(f"{folder.name}/{args[0]} failed")
    return time.perf_counter() - start


def redraw(names):
    timings = {}
    for name in names:
        t = run([f"make_{name}.py"], HERE / "figures" / name)
        timings[name] = round(t, 2)
        print(f"{name:7s} redrawn in {t:5.1f} s -> figures/{name}/{name}.pdf")
    return timings


def compare(names):
    """Each redrawn figure against the paper's, both rasterized at 150 dpi; returns (differ_list, receipt_dict)."""
    import fitz  # PyMuPDF

    def pixels(pdf):
        with fitz.open(pdf) as doc:
            page = doc[0].get_pixmap(dpi=150)
            return page.width, page.height, page.samples

    differ = []
    receipt = {}
    for name in names:
        ours, paper = pixels(HERE / "figures" / name / f"{name}.pdf"), pixels(HERE / "paper_figures" / f"{name}.pdf")
        if ours[:2] != paper[:2]:
            msg = f"size mismatch: {ours[0]}x{ours[1]} vs {paper[0]}x{paper[1]}"
            print(f"{name:7s} DIFFERS: {ours[0]} x {ours[1]} pixels against the paper's {paper[0]} x {paper[1]}")
            differ.append(name)
            receipt[name] = {
                "same": False,
                "differ_values": -1,
                "total_values": len(ours[2]),
                "width": ours[0],
                "height": ours[1],
                "note": msg,
                "checked_at": _now_iso(),
            }
            continue
        n = sum(a != b for a, b in zip(ours[2], paper[2]))
        print(f"{name:7s} {'identical to the paper' if n == 0 else f'DIFFERS in {n:,} of {len(ours[2]):,} values'}")
        if n:
            differ.append(name)
        receipt[name] = {
            "same": n == 0,
            "differ_values": int(n),
            "total_values": len(ours[2]),
            "width": ours[0],
            "height": ours[1],
            "note": "identical to the paper at 150 dpi" if n == 0 else f"{n:,} values differ",
            "checked_at": _now_iso(),
        }
    return differ, receipt


def _fss_is_complete() -> bool:
    fss_out = HERE / "analysis" / "fss" / "out"
    return (fss_out / "budget" / "budget.csv").exists() and all(
        (fss_out / f"fit_n{nm}" / "fits.csv").exists() for nm in (256, 512, 1024)
    )


def analyze(names, data, *, skip_fss: bool = False, force_fss: bool = False):
    """Make each figure's plotted numbers from the data, then check them; the fit first, Fig. 4 before Fig. 1."""
    names = sorted(names, key=lambda n: (n != "fig4", n == "fig1"))  # fig1 reads fig4's p_c
    data_args = ["--data", str(Path(data).resolve())]
    receipts = _read_json(REPLICATED / "analysis_check.json", {})
    if any(n in FIT for n in names):
        if skip_fss or (_fss_is_complete() and not force_fss):
            print("fss: reusing existing analysis/fss/out/ (pass --force-fss to recompute)")
        else:
            print("fss: the finite-size-scaling fit (about 2.2 h on one core)")
            print(f"fss     done in {run(['fss.py', 'all', *data_args], HERE / 'analysis' / 'fss'):7.0f} s")
    failed = []
    for name in names:
        t = run([f"make_{name}_data.py", *([] if name in NO_DATA else data_args)], HERE / "analysis" / name)
        proc = subprocess.run([sys.executable, "check.py", name], cwd=HERE / "analysis", capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        ok = proc.returncode == 0
        print(f"{name:7s} made in {t:7.0f} s: {'every CSV identical to figures/' + name if ok else 'DIFFERS'}")
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        summary = lines[-1] if lines else ("every CSV matches" if ok else "differs")
        receipts[name] = {
            "ok": ok,
            "seconds": round(t, 1),
            "summary": summary,
            "partial": False,
            "checked_at": _now_iso(),
        }
        if not ok:
            failed.append(name)
    _write_json(REPLICATED / "analysis_check.json", receipts)
    organize()
    if failed:
        sys.exit(f"\n{len(failed)} figure(s) differ: {', '.join(failed)}")
    print(f"\nAll {len(names)} figure(s): every plotted number reproduced.")


def _run_one_dataset_check(name: str, data_dir: str | None, graphs: int, keep_dir: str | None) -> tuple[str, dict]:
    cmd = [sys.executable, str(HERE / "simulations" / "check_data.py"), name, "--graphs", str(graphs)]
    if data_dir:
        cmd.extend(["--data", str(Path(data_dir).resolve())])
    if keep_dir:
        cmd.extend(["--keep", str(Path(keep_dir).resolve())])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=HERE / "simulations", capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    stdout_lines = proc.stdout.strip().splitlines()
    stderr_lines = proc.stderr.strip().splitlines()
    if proc.returncode != 0 and stderr_lines:
        if stdout_lines:
            line = f"{stdout_lines[-1]} | stderr: {stderr_lines[-1]}"
        else:
            line = f"{name}: failed (exit {proc.returncode}): {stderr_lines[-1]}"
    else:
        line = (stdout_lines or [f"exit {proc.returncode}"])[-1]
    m = re.search(r"(\d+)\s+of\s+(\d+)\s+conditions", line)
    compared = int(m.group(1)) if m else 0
    total = int(m.group(2)) if m else 0
    rec = {
        "ok": proc.returncode == 0,
        "compared": compared,
        "total": total,
        "minutes": round(elapsed / 60.0, 2),
        "summary": line,
        "mode": "stored_data" if data_dir else f"regenerated_g{graphs}",
        "checked_at": _now_iso(),
    }
    return name, rec


def check_data(names: list[str], data_dir: str | None, graphs: int, parallel: int, keep_dir: str | None) -> None:
    receipts = _read_json(REPLICATED / "simulations_check.json", {})
    failed = []
    if parallel > 1 and len(names) > 1:
        print(f"Checking {len(names)} datasets with up to {parallel} concurrent workers...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            futs = [pool.submit(_run_one_dataset_check, n, data_dir, graphs, keep_dir) for n in names]
            for fut in concurrent.futures.as_completed(futs):
                name, rec = fut.result()
                receipts[name] = rec
                print(rec["summary"], flush=True)
                if not rec["ok"]:
                    failed.append(name)
                _write_json(REPLICATED / "simulations_check.json", receipts)
    else:
        for name in names:
            _, rec = _run_one_dataset_check(name, data_dir, graphs, keep_dir)
            receipts[name] = rec
            print(rec["summary"], flush=True)
            if not rec["ok"]:
                failed.append(name)
            _write_json(REPLICATED / "simulations_check.json", receipts)
    organize()
    if failed:
        sys.exit(f"\n{len(failed)} dataset(s) failed digest check: {', '.join(sorted(failed))}")
    print(f"\nAll {len(names)} dataset(s) matched their canonical digests bit for bit.")


def organize() -> Path:
    """Build replicated/manifest.json, replicated/manifest.js, and replicated/INDEX.md."""
    REPLICATED.mkdir(parents=True, exist_ok=True)
    fig_checks = _read_json(REPLICATED / "figures_check.json", {})
    sim_checks = _read_json(REPLICATED / "simulations_check.json", {})
    ana_checks = _read_json(REPLICATED / "analysis_check.json", {})
    custom_demo = _read_json(REPLICATED / "custom_geometries" / "geometry_comparison.json", None)

    figures_state = {}
    for name in FIGURES:
        fdir = HERE / "figures" / name
        files = {
            ext: f"figures/{name}/{name}.{ext}"
            for ext in ("pdf", "png", "svg")
            if (fdir / f"{name}.{ext}").exists()
        }
        out_dir = HERE / "analysis" / name / "out"
        analysis_csvs = (
            [p.relative_to(HERE).as_posix() for p in sorted(out_dir.rglob("*.csv"))] if out_dir.exists() else []
        )
        figures_state[name] = {
            "files": files,
            "redrawn": "pdf" in files,
            "pixel_check": fig_checks.get(name),
            "analysis_check": ana_checks.get(name),
            "analysis_csv_count": len(analysis_csvs),
            "analysis_csvs_sample": analysis_csvs[:12],
        }

    manifest = {
        "generated_at": _now_iso(),
        "versions": _versions(),
        "summary": {
            "figures_total": len(FIGURES),
            "figures_redrawn": sum(1 for v in figures_state.values() if v["redrawn"]),
            "figures_pixel_ok": sum(
                1 for v in figures_state.values() if v["pixel_check"] and v["pixel_check"].get("same")
            ),
            "datasets_total": len(DATASETS),
            "datasets_ok": sum(1 for name in DATASETS if sim_checks.get(name, {}).get("ok")),
            "analysis_ok": sum(1 for name in FIGURES if ana_checks.get(name, {}).get("ok")),
            "custom_demo_ok": custom_demo is not None,
        },
        "figures": figures_state,
        "simulations": {name: sim_checks[name] for name in DATASETS if name in sim_checks},
        "custom_demo": custom_demo,
    }

    _write_json(REPLICATED / "manifest.json", manifest)
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True)
    tmp_js = REPLICATED / "manifest.js.tmp"
    tmp_js.write_text(f"window.SWMIPT_REPLICATION_MANIFEST = {payload};\n", encoding="utf-8")
    os.replace(tmp_js, REPLICATED / "manifest.js")

    s = manifest["summary"]
    v = manifest["versions"]
    md = [
        "# Replicated Results Index",
        "",
        f"Generated: `{manifest['generated_at']}`",
        "",
        f"Environment: Python `{v['python']}`, NumPy `{v['numpy']}`, Matplotlib `{v['matplotlib']}`, "
        f"SciPy `{v['scipy']}`, PyMuPDF `{v['pymupdf']}`, SparseGF2 `{v['sparsegf2']}`.",
        "",
        "Open [`../index.html`](../index.html) (or run `python reproduce.py serve`) for the interactive browser.",
        "",
        "## Summary",
        "",
        f"- **Figures redrawn:** {s['figures_redrawn']} / {s['figures_total']}",
        f"- **Figures pixel-matched (150 dpi):** {s['figures_pixel_ok']} / {s['figures_total']}",
        f"- **Datasets digest-verified (graph 0):** {s['datasets_ok']} / {s['datasets_total']}",
        f"- **Analysis CSV checks passed:** {s['analysis_ok']} / {s['figures_total']}",
        f"- **Custom geometry demo:** {'present' if s['custom_demo_ok'] else 'not run yet'}",
        "",
        "## Figures",
        "",
        "| Figure | Outputs | Pixel check | Analysis CSV check |",
        "|---|---|---|---|",
    ]
    for name in FIGURES:
        st = figures_state[name]
        outs = ", ".join(f"[{ext.upper()}](../{p})" for ext, p in st["files"].items()) or "-"
        pc = st["pixel_check"]
        pc_txt = "PASS (0 differ)" if (pc and pc.get("same")) else (f"FAIL ({pc.get('note')})" if pc else "not run")
        ac = st["analysis_check"]
        if ac:
            tag = "partial " if ac.get("partial") else ""
            ac_txt = f"{'PASS' if ac.get('ok') else 'FAIL'} ({tag}{ac.get('summary', '')})"
        else:
            ac_txt = "not run"
        md.append(f"| `{name}` | {outs} | {pc_txt} | {ac_txt} |")

    if manifest["simulations"]:
        md.extend([
            "",
            "## Simulation Digests",
            "",
            "| Dataset | Status | Conditions | Time | Mode |",
            "|---|---|---|---|---|",
        ])
        for name, rec in manifest["simulations"].items():
            status = "PASS" if rec.get("ok") else "FAIL"
            md.append(
                f"| `{name}` | {status} | {rec.get('compared', 0)}/{rec.get('total', 0)} | "
                f"{rec.get('minutes', 0):.1f} min | `{rec.get('mode', '')}` |"
            )

    if custom_demo:
        md.extend([
            "",
            "## Custom Geometry Demo",
            "",
            f"Parameters: `n = {custom_demo.get('n')}`, `p = {custom_demo.get('p')}`, "
            f"`T = {custom_demo.get('layers')}` layers, "
            f"`{custom_demo.get('trajectories_per_geometry')}` trajectories per geometry.",
            "",
            "- [Comparison plot](custom_geometries/geometry_comparison.png)",
            "- [Summary CSV](custom_geometries/summary.csv)",
            "- [Saved graph (.npz)](custom_geometries/custom_graph.npz) and [(.json)](custom_geometries/custom_graph.json)",
        ])

    (REPLICATED / "INDEX.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return REPLICATED / "manifest.json"


def serve(port: int, open_browser: bool) -> int:
    repo_root = HERE.parent.parent
    serve_from_repo = (
        (repo_root / "papers" / "SmallWorldMIPT").resolve() == HERE
        and (repo_root / "docs").is_dir()
        and (repo_root / "examples").is_dir()
    )
    serve_dir = repo_root if serve_from_repo else HERE
    entry_path = "/papers/SmallWorldMIPT/index.html" if serve_from_repo else "/index.html"

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if serve_from_repo and self.path.split("?", 1)[0] in ("/", "/index.html"):
                self.send_response(302)
                self.send_header("Location", entry_path)
                self.end_headers()
                return
            super().do_GET()

        def log_message(self, format, *args):
            pass

    class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    handler = functools.partial(QuietHandler, directory=str(serve_dir))
    url = f"http://127.0.0.1:{port}{entry_path}"
    with ReusableThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Serving papers/SmallWorldMIPT at {url}  (press Ctrl+C to stop)", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "command",
        choices=["list", "figures", "check", "analysis", "check-data", "custom-demo", "organize", "serve"],
    )
    ap.add_argument("names", nargs="*", help="figures or datasets (default: all)")
    ap.add_argument(
        "--data",
        default=None,
        help="analysis: folder of datasets DIR/<dataset> (default: simulations/data); check-data: verify DIR instead of regenerating",
    )
    ap.add_argument("--skip-fss", action="store_true", help="analysis: reuse existing analysis/fss/out/ without running fss.py")
    ap.add_argument("--force-fss", action="store_true", help="analysis: recompute analysis/fss/out/ even if it already exists")
    ap.add_argument("--graphs", type=int, default=1, help="check-data: graphs per condition (default: 1)")
    ap.add_argument("--parallel", type=int, default=1, help="check-data: concurrent dataset workers (default: 1)")
    ap.add_argument("--keep", metavar="DIR", help="check-data: keep generated study folders in DIR")
    ap.add_argument("--port", type=int, default=8765, help="serve: local port (default: 8765)")
    ap.add_argument("--no-browser", action="store_true", help="serve: do not open a browser tab automatically")
    args = ap.parse_args()

    if args.command == "list":
        for name, what in FIGURES.items():
            print(f"{name:7s} {what}")
        return
    if args.command == "organize":
        out = organize()
        print(f"Updated {out} and {REPLICATED / 'INDEX.md'}")
        return
    if args.command == "serve":
        raise SystemExit(serve(args.port, not args.no_browser))
    if args.command == "custom-demo":
        cmd = [str(HERE / "examples" / "custom_geometries.py"), "--out", str(REPLICATED / "custom_geometries")]
        if subprocess.run([sys.executable, *cmd], cwd=HERE).returncode:
            sys.exit("examples/custom_geometries.py failed")
        organize()
        return
    if args.command == "check-data":
        unknown = [n for n in args.names if n not in DATASETS]
        if unknown:
            sys.exit(f"unknown dataset(s): {', '.join(unknown)}; expected one of {', '.join(DATASETS)}")
        names = args.names or list(DATASETS)
        check_data(names, args.data, args.graphs, max(1, args.parallel), args.keep)
        return

    unknown = [n for n in args.names if n not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure(s): {', '.join(unknown)}; see: python reproduce.py list")
    names = args.names or list(FIGURES)

    if args.command == "analysis":
        data_dir = args.data if args.data is not None else str(HERE / "simulations" / "data")
        analyze(names, data_dir, skip_fss=args.skip_fss, force_fss=args.force_fss)
    else:
        timings = redraw(names)
        if args.command == "check":
            differ, receipt = compare(names)
            existing = _read_json(REPLICATED / "figures_check.json", {})
            for k, v in receipt.items():
                v["redraw_seconds"] = timings.get(k)
                existing[k] = v
            _write_json(REPLICATED / "figures_check.json", existing)
            organize()
            if differ:
                import matplotlib
                import numpy

                print(
                    f"\n{len(differ)} figure(s) differ. The figures were made with numpy 2.5.4 and matplotlib "
                    f"3.11.2; this run used numpy {numpy.__version__} and matplotlib {matplotlib.__version__} "
                    f"(see requirements.txt)."
                )
                sys.exit(1)
            print(f"\nAll {len(names)} figure(s) identical to the paper's.")
        else:
            organize()


if __name__ == "__main__":
    main()
