"""The progress display of `run`: a block of lines redrawn in place, every field at a fixed width so nothing jumps.

    survey 2026-10-22-ws-survey | 32 threads | engine a56aa4fb | started 23:04:11 | ETA from pilots
    [######################------------------]  55.1%  elapsed  0:14:03  ETA  0:11:28  ends 23:29:42
    conditions  291/528   trajectories  18,624/33,792   layers applied   1,804,221   2,140 layers/s
    now  n= 512 beta=1  p=0.150  new    trajectories  32/ 64   1 chunk done   0:00:41 here  |
    last n= 512 beta=1  p=0.140  new    64 traj   32,768 layers     12.4 s
    sizes  n=64 100%  n=128 100%  n=256  98%  n=512   9%

Rates are printed with the same number of decimals and labels padded to the longest, so a frame for p = 0.1 lines up
with one for p = 0.15. The block is cut to the terminal's width so it never wraps.

ETA. With `plan --estimate` pilots for every condition: the remaining pilot seconds times how fast the run is going
against them (time spent / pilot seconds of what is done). Without: each condition's layers are predicted from the
same (stratum, p) already run at another size (the share of rows x T it applied), else from the same (n, stratum) at
the nearest rate done, else rows x T; the seconds per layer are the size's own, or the largest size measured scaled by
n^2. The bar is elapsed / (elapsed + ETA).

When the output is not a terminal, a one-line summary is printed every `log_every` seconds instead.
"""

from __future__ import annotations

import shutil
import sys
import time
from fractions import Fraction

BAR = 40
SPIN = "|/-\\"


def hms(seconds) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "--:--:--"
    s = int(round(max(seconds, 0)))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _places(p: str) -> int:
    return len(p.split(".")[1]) if "." in p else 0


class RunProgress:
    """What the run has done and how long it will take (see the module docstring). work: planner.Condition list in
    run order; estimate: resolved/estimate.json (or None)."""

    def __init__(
        self,
        study: str,
        work: list,
        threads,
        engine_id: str,
        estimate: dict | None = None,
        clock=time.monotonic,
        wall=time.time,
        every: int | None = None,
    ):
        self.clock, self.wall = clock, wall
        self.study, self.threads, self.engine_id = study, threads, engine_id
        self.every = every if every is not None else (threads if isinstance(threads, int) else None)
        self.by_size: dict = {}  # n -> threads chosen by tuning ("threads": "auto")
        self.tuning_n: int | None = None
        self.items = [
            {
                "n": c.n,
                "key": c.stratum.key,
                "label": c.stratum.key_label,
                "p": c.p,
                "T": c.T,
                "rows": c.rows_to_simulate,
                "work": "+".join(c.actions),
                "est_key": f"n{c.n}_{c.stratum.tag}_p{c.p}",
            }
            for c in work
        ]
        self.places = max(_places(it["p"]) for it in self.items)
        self.w_label = max(len(it["label"]) for it in self.items)
        self.w_n = len(str(max(it["n"] for it in self.items)))
        self.w_work = max(len(it["work"]) for it in self.items)
        self.rows_total = sum(it["rows"] for it in self.items)
        self.sizes = sorted({it["n"] for it in self.items})
        self.rows_by_size = {
            n: sum(it["rows"] for it in self.items if it["n"] == n) for n in self.sizes
        }
        est = (estimate or {}).get("conditions", {})
        self.est = [est.get(it["est_key"]) for it in self.items]
        self.use_est = (
            bool(est)
            and (estimate or {}).get("threads") == threads
            and all(e is not None for e in self.est)
        )
        self.started = clock()
        self.started_wall = wall()
        self.current: int | None = None  # index of the condition running
        self.cur_rows = self.cur_chunks = 0
        self.cur_since: float | None = None
        self.finished: list[tuple[int, int, int, float]] = []  # (index, rows, layers, seconds)
        self.rows_done = self.layers_done = 0
        self.done_by_size = {n: 0 for n in self.sizes}
        self.time_by_size = {n: 0.0 for n in self.sizes}
        self.layers_by_size = {n: 0 for n in self.sizes}
        self.share: dict = {}  # (stratum key, p) -> {n: applied layers / (rows T)}
        self.tick = 0

    # events ------------------------------------------------------------------------------------

    def start(self, i: int) -> None:
        self.current, self.cur_rows, self.cur_chunks, self.cur_since = i, 0, 0, self.clock()

    def tuning(self, n: int) -> None:
        self.tuning_n = n

    def tuned(self, n: int, threads: int, rates: dict) -> None:
        self.tuning_n = None
        self.by_size[n] = threads
        self.cur_since = self.clock()  # the condition's own time starts after the tuning

    def _threads_text(self) -> str:
        if self.threads == "auto":
            every = f"{self.every}" if self.every else "all"
            tuned = ", ".join(f"n={n}: {t}" for n, t in sorted(self.by_size.items()))
            return f"auto threads ({tuned + ', ' if tuned else ''}others {every})"
        return f"{self.every if self.threads == 'all' and self.every else self.threads} threads"

    def chunk(self, i: int, rows: int, layers: int) -> None:
        self.cur_rows += rows
        self.cur_chunks += 1
        self.rows_done += rows
        self.layers_done += layers
        self.done_by_size[self.items[i]["n"]] += rows

    def done(self, i: int, rows: int, layers: int) -> None:
        it = self.items[i]
        now = self.clock()
        seconds = now - (self.cur_since if self.cur_since is not None else now)
        self.finished.append((i, rows, layers, seconds))
        self.time_by_size[it["n"]] += seconds
        self.layers_by_size[it["n"]] += layers
        if rows and it["T"]:
            self.share.setdefault((it["key"], it["p"]), {})[it["n"]] = layers / (rows * it["T"])
        self.current = None

    # estimates ---------------------------------------------------------------------------------

    def _seconds_per_layer(self, n: int):
        if self.layers_by_size.get(n):
            return self.time_by_size[n] / self.layers_by_size[n]
        measured = [m for m in self.sizes if self.layers_by_size.get(m)]
        if not measured:
            return None
        m = max(measured)
        return self.time_by_size[m] / self.layers_by_size[m] * (n / m) ** 2

    def _predicted_layers(self, it: dict) -> float:
        shares = self.share.get((it["key"], it["p"]))
        if shares:
            m = min(shares, key=lambda k: abs(k - it["n"]))
            return it["rows"] * it["T"] * shares[m]
        near = [
            (abs(Fraction(p) - Fraction(it["p"])), s[it["n"]])
            for (k, p), s in self.share.items()
            if k == it["key"] and it["n"] in s
        ]
        return it["rows"] * it["T"] * (min(near)[1] if near else 1.0)

    def eta(self):
        """Seconds still to go (None while there is nothing to go on)."""
        now = self.clock()
        on_current = (
            now - self.cur_since if self.current is not None and self.cur_since is not None else 0.0
        )
        left = [i for i in range(len(self.items)) if i not in {f[0] for f in self.finished}]
        if self.use_est:
            done_est = sum(self.est[f[0]] for f in self.finished)
            spent = sum(f[3] for f in self.finished)
            k = spent / done_est if self.finished and done_est > 0 else 1.0
            return max(sum(self.est[i] for i in left) * k - on_current, 0.0)
        total = 0.0
        for i in left:
            it = self.items[i]
            spl = self._seconds_per_layer(it["n"])
            if spl is None:
                return None
            total += self._predicted_layers(it) * spl
        return max(total - on_current, 0.0)

    # text --------------------------------------------------------------------------------------

    def _p(self, p: str) -> str:
        return f"{float(Fraction(p)):.{self.places}f}"

    def _where(self, it: dict) -> str:
        return (
            f"n={it['n']:>{self.w_n}d} {it['label']:<{self.w_label}s}  p={self._p(it['p'])}  "
            f"{it['work']:<{self.w_work}s}"
        )

    def lines(self) -> list[str]:
        now = self.clock()
        elapsed = now - self.started
        eta = self.eta()
        frac = (
            (elapsed / (elapsed + eta))
            if eta is not None and elapsed + eta > 0
            else (self.rows_done / self.rows_total if self.rows_total else 1.0)
        )
        if self.current is None and len(self.finished) == len(self.items):
            frac, eta = 1.0, 0.0
        filled = int(round(BAR * min(max(frac, 0.0), 1.0)))
        ends = (
            time.strftime("%H:%M:%S", time.localtime(self.wall() + eta))
            if eta is not None
            else "--:--:--"
        )
        w_c, w_r = len(str(len(self.items))), len(f"{self.rows_total:,}")
        rate = self.layers_done / elapsed if elapsed > 0 else 0.0
        self.tick += 1
        out = [
            f"survey {self.study} | {self._threads_text()} | engine {self.engine_id[:8]} | started "
            f"{time.strftime('%H:%M:%S', time.localtime(self.started_wall))} | ETA from "
            + ("pilots" if self.use_est else "this run"),
            f"[{'#' * filled}{'-' * (BAR - filled)}] {100 * frac:5.1f}%  elapsed {hms(elapsed):>9s}  "
            f"ETA {hms(eta):>9s}  ends {ends}",
            f"conditions {len(self.finished):>{w_c}d}/{len(self.items)}   trajectories "
            f"{self.rows_done:>{w_r},d}/{self.rows_total:,}   layers applied {self.layers_done:>13,d}   "
            f"{rate:>9,.0f} layers/s",
        ]
        if self.current is not None:
            it = self.items[self.current]
            w_cr = len(str(it["rows"]))
            what = (
                f"tuning the threads at n={self.tuning_n} (a short wave at each count, nothing stored)"
                if self.tuning_n is not None
                else f"trajectories {self.cur_rows:>{w_cr}d}/{it['rows']}   {self.cur_chunks:>3d} chunk(s) done"
            )
            out.append(
                f"now  {self._where(it)}  {what}   {hms(now - self.cur_since):>9s} here  "
                f"{SPIN[self.tick % len(SPIN)]}"
            )
        else:
            out.append("now  " + " " * len(self._where(self.items[0])))
        if self.finished:
            i, rows, layers, seconds = self.finished[-1]
            out.append(
                f"last {self._where(self.items[i])}  {rows:>{w_r},d} traj {layers:>13,d} layers "
                f"{seconds:>9.1f} s"
            )
        else:
            out.append("last")
        out.append(
            "sizes  "
            + "  ".join(
                f"n={n}{100 * self.done_by_size[n] / self.rows_by_size[n] if self.rows_by_size[n] else 100:>4.0f}%"
                for n in self.sizes
            )
        )
        return out

    def summary(self) -> str:
        """One line for a log (no terminal)."""
        elapsed = self.clock() - self.started
        return (
            f"{len(self.finished)}/{len(self.items)} conditions, {self.rows_done:,}/{self.rows_total:,} "
            f"trajectories, {self.layers_done:,} layers, elapsed {hms(elapsed)}, ETA {hms(self.eta())}"
        )


class Display:
    """Draws RunProgress.lines() in place on a terminal (ANSI cursor moves; colorama makes them work in the Windows
    console), or logs a summary line every `log_every` seconds when stdout is not a terminal."""

    def __init__(self, stream=None, log_every: float = 60.0, interval: float = 0.25):
        self.stream = stream or sys.stdout
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.log_every, self.interval = log_every, interval
        self.drawn = 0
        self._last_log = time.monotonic()
        if self.tty:
            try:
                import colorama  # type: ignore[import-untyped]

                colorama.just_fix_windows_console()
            except ImportError:
                pass
            self.stream.write("\x1b[?25l")  # hide the cursor while drawing

    def draw(self, progress: RunProgress, force: bool = False) -> None:
        if not self.tty:
            now = time.monotonic()
            if force or now - self._last_log >= self.log_every:
                self.stream.write(progress.summary() + "\n")
                self.stream.flush()
                self._last_log = now
            return
        width = max(shutil.get_terminal_size((120, 20)).columns - 1, 20)
        lines = [ln[:width] for ln in progress.lines()]
        text = (f"\x1b[{self.drawn}F" if self.drawn else "") + "".join(
            f"\x1b[2K{ln}\n" for ln in lines
        )
        if self.drawn > len(lines):  # fewer lines than last time: clear the rest
            text += (
                "".join("\x1b[2K\n" for _ in range(self.drawn - len(lines)))
                + f"\x1b[{self.drawn - len(lines)}F"
            )
        self.stream.write(text)
        self.stream.flush()
        self.drawn = len(lines)

    def close(self, progress: RunProgress) -> None:
        self.draw(progress, force=True)
        if self.tty:
            self.stream.write("\x1b[?25h")
            self.stream.flush()


class StepProgress:
    """A general display for commands that work through steps (plot, the estimate's pilots, analyses):

        plot 2026-10-22-ws-survey | started 23:20:01
        [################------------------------]  41.7%  elapsed   0:00:12  ETA   0:00:17  ends 23:20:30
        figures   5/12   drawn   3   up to date   2   waiting   0   conditions read  264 (computed  64)
        now  01_dcont_heatmap  n0512_b1  reading p=0.150   34/66   |
        last 01_dcont_heatmap  n0256_b1  drawn in 1.8 s

    `units` is the total work; the caller advances `done` (fractions allowed) and sets the counters and the "now" and
    "last" texts. Counter fields keep their width (from their totals, or the widest value so far), and the "now" and
    "last" texts are padded to the widest seen, so nothing jumps between frames. ETA: elapsed time per unit done."""

    def __init__(self, title: str, units: float, clock=time.monotonic, wall=time.time):
        self.title, self.units = title, max(float(units), 1e-12)
        self.clock, self.wall = clock, wall
        self.started, self.started_wall = clock(), wall()
        self.done = 0.0
        self.counts: dict[str, list] = {}  # name -> [value, total or None, width]
        self.now = self.last = ""
        self.w_now = self.w_last = 0
        self.tick = 0

    def count(
        self, name: str, add: int = 1, total: int | None = None, width_of: int | None = None
    ) -> None:
        """Add to a counter. total: shown as value/total; width_of: a number as wide as the counter will get."""
        c = self.counts.setdefault(name, [0, None, 1])
        c[0] += add
        if total is not None:
            c[1] = total
        c[2] = max(
            c[2],
            len(f"{c[1] if c[1] is not None else c[0]:,}"),
            len(f"{c[0]:,}"),
            len(f"{width_of:,}") if width_of is not None else 1,
        )

    def advance(self, units: float = 1.0) -> None:
        self.done = min(self.done + units, self.units)

    def set_now(self, text: str) -> None:
        self.now = text
        self.w_now = max(self.w_now, len(text))

    def set_last(self, text: str) -> None:
        self.last = text
        self.w_last = max(self.w_last, len(text))

    def eta(self):
        elapsed = self.clock() - self.started
        if self.done >= self.units:
            return 0.0
        return elapsed / self.done * (self.units - self.done) if self.done > 0 else None

    def lines(self) -> list[str]:
        elapsed = self.clock() - self.started
        eta = self.eta()
        frac = min(self.done / self.units, 1.0)
        filled = int(round(BAR * frac))
        ends = (
            time.strftime("%H:%M:%S", time.localtime(self.wall() + eta))
            if eta is not None
            else "--:--:--"
        )
        self.tick += 1
        counts = "   ".join(
            f"{name} {v:>{w},d}" + (f"/{t:,}" if t is not None else "")
            for name, (v, t, w) in self.counts.items()
        )
        spin = SPIN[self.tick % len(SPIN)] if self.done < self.units else " "
        return [
            f"{self.title} | started {time.strftime('%H:%M:%S', time.localtime(self.started_wall))}",
            f"[{'#' * filled}{'-' * (BAR - filled)}] {100 * frac:5.1f}%  elapsed {hms(elapsed):>9s}  "
            f"ETA {hms(eta):>9s}  ends {ends}",
            counts,
            f"now  {self.now:<{self.w_now}s}  {spin}",
            f"last {self.last:<{self.w_last}s}",
        ]

    def summary(self) -> str:
        counts = ", ".join(
            f"{name} {v:,}" + (f"/{t:,}" if t is not None else "")
            for name, (v, t, _) in self.counts.items()
        )
        return (
            f"{self.title}: {100 * min(self.done / self.units, 1.0):.0f}%, {counts}, elapsed "
            f"{hms(self.clock() - self.started)}, ETA {hms(self.eta())}"
        )


class Ticker:
    """Redraws a progress object on a Display from a background thread every display.interval seconds, for work done
    in Python (numpy, matplotlib) that lets other threads run. Use as a context manager; the last frame is drawn on
    exit."""

    def __init__(self, display: Display, prog):
        import threading

        self.display, self.prog = display, prog
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.display.interval):
            with self._lock:
                self.display.draw(self.prog)

    def __enter__(self):
        self.display.draw(self.prog, force=True)
        self._thread.start()
        return self.prog

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        with self._lock:
            self.display.close(self.prog)
