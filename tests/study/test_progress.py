"""The run display: fields keep their columns from frame to frame, and the ETA follows the work done."""

import io
import re
from fractions import Fraction
from types import SimpleNamespace

from sparsegf2.study import config, planner, points, progress


def _work():
    out = []
    for n in (64, 512):
        for b in ("0", "1"):
            for p in ("0.1", "0.15", "0.2", "0.65"):
                st = points.Point("rational", Fraction(b), b)
                out.append(
                    SimpleNamespace(n=n, stratum=st, p=p, T=n, rows_to_simulate=64, actions=["new"])
                )
    return out


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_fields_keep_their_columns():
    clock = Clock()
    pr = progress.RunProgress("s", _work(), 32, "a56aa4fb32d68705", clock=clock, wall=lambda: 1.7e9)
    frames = []
    for i in range(len(pr.items)):
        pr.start(i)
        clock.t += 1.5
        frames.append(pr.lines())
        pr.chunk(i, 64, 64 * pr.items[i]["T"] // (i % 3 + 1))
        pr.done(i, 64, 64 * pr.items[i]["T"] // (i % 3 + 1))
        clock.t += 0.5
        frames.append(pr.lines())
    # every line keeps its length, and the separators of the "now" and "last" lines their columns
    for row in range(1, 6):
        lengths = {
            len(f[row])
            for f in frames
            if not f[row].startswith(("now   ", "last")) or len(f[row]) > 10
        }
        assert len(lengths) <= 2, (row, lengths)  # running vs idle "now" line
    cols = {
        tuple(m.start() for m in re.finditer(r"p=|trajectories|here", f[3]))
        for f in frames
        if "here" in f[3]
    }
    assert len(cols) == 1
    lasts = {
        tuple(m.start() for m in re.finditer(r"p=| traj | layers", f[4]))
        for f in frames
        if "traj" in f[4]
    }
    assert len(lasts) == 1
    assert "p=0.10 " in "".join(f[3] for f in frames) and "p=0.15 " in "".join(f[3] for f in frames)
    assert frames[-1][1].startswith("[" + "#" * progress.BAR + "] 100.0%")
    assert pr.summary().startswith("16/16 conditions")


def test_eta_learns_from_the_same_rate_at_another_size():
    clock = Clock()
    pr = progress.RunProgress("s", _work(), 32, "x", clock=clock, wall=lambda: 1.7e9)
    assert pr.eta() is None  # nothing measured yet
    for i in range(8):  # all of n = 64: 1 s per condition, a quarter of rows x T applied
        pr.start(i)
        clock.t += 1.0
        pr.chunk(i, 64, 64 * 64 // 4)
        pr.done(i, 64, 64 * 64 // 4)
    # n = 512: the same shares, cost per layer scaled by (512/64)^2, 8 x the layers: 8 * 64 = 512 s per condition
    assert abs(pr.eta() - 8 * 512.0) < 1e-6


def test_the_eta_from_pilots_scales_with_the_run_so_far():
    clock = Clock()
    work = _work()[:4]
    est = {
        "threads": 32,
        "conditions": {f"n{c.n}_{c.stratum.tag}_p{c.p}": 10.0 for c in work},
    }
    pr = progress.RunProgress("s", work, 32, "x", est, clock=clock, wall=lambda: 1.7e9)
    assert pr.use_est and abs(pr.eta() - 40.0) < 1e-9
    pr.start(0)
    clock.t += 20.0  # the first condition took twice its pilot
    pr.chunk(0, 64, 100)
    pr.done(0, 64, 100)
    assert abs(pr.eta() - 3 * 10.0 * 2.0) < 1e-9
    assert "ETA from pilots" in pr.lines()[0]


def test_a_log_line_when_not_a_terminal():
    pr = progress.RunProgress("s", _work(), 32, "x")
    out = io.StringIO()
    d = progress.Display(stream=out, log_every=0.0)
    d.draw(pr)
    assert out.getvalue().startswith("0/16 conditions, 0/1,024 trajectories")
    assert "\x1b" not in out.getvalue()


class _Terminal(io.StringIO):
    def isatty(self):
        return True


def test_a_terminal_redraws_in_place_and_restores_the_cursor():
    pr = progress.RunProgress("s", _work(), 32, "x")
    out = _Terminal()
    d = progress.Display(stream=out)
    assert out.getvalue() == "\x1b[?25l"
    d.draw(pr)
    first = out.getvalue()
    assert first.count("\x1b[2K") == 6
    d.draw(pr)
    assert out.getvalue().count("\x1b[6F") == 1  # the second frame moves back up over the first
    d.close(pr)
    assert out.getvalue().endswith("\x1b[?25h")


def test_step_progress_keeps_its_fields_and_the_ticker_draws_it():
    clock = Clock()
    sp = progress.StepProgress("plot s", 4, clock=clock, wall=lambda: 1.7e9)
    assert sp.eta() is None
    sp.count("figures", 0, total=4)
    sp.count("drawn", 2, width_of=100)
    sp.set_now("figure a")
    sp.set_last("figure b drawn in 1.0 s")
    clock.t += 3.0
    sp.advance(1)
    assert abs(sp.eta() - 9.0) < 1e-9
    lines = sp.lines()
    assert lines[0].startswith("plot s | started") and "figures 0/4" in lines[2]
    assert "drawn   2" in lines[2] and len(lines) == 5
    sp.advance(10)
    assert sp.eta() == 0.0 and "100%" in sp.summary()
    out = io.StringIO()
    with progress.Ticker(progress.Display(stream=out, log_every=0.0, interval=0.01), sp):
        pass
    assert out.getvalue().count("plot s:") >= 1
    assert progress.hms(None) == "--:--:--" and progress.hms(3725) == "1:02:05"


def test_a_depth_table_run_shows_its_condition_labels():
    cfg = config.check(
        {
            "study": "s",
            "betas": {"list": ["0", "1"]},
            "sampling": {"mode": "direct", "graphs_per_beta": 2},
            "sizes": [8],
            "rates": {"list": ["0.1"]},
            "depth": 8,
            "record": ["k"],
        }
    )
    work = planner.make(cfg, scan=False).conditions
    pr = progress.RunProgress("s", work, "auto", "x", every=4)
    pr.start(1)
    assert "n=8 beta=1" in pr.lines()[3] and "new" in pr.lines()[3]
