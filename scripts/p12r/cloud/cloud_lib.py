"""Rules of the rented-machine launcher (phase 12r, spec section 13): pure functions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterable, Sequence
from itertools import pairwise
from pathlib import Path

MARGIN_S = 4500
MIN_WALL_S = 600
MAX_RESTARTS = 8
WARMUP_ITERS = 100
MIN_SPAN_ITERS = 200
WINDOW_ITERS = 1000


def ledger_hours(lines: Iterable[str]) -> float:
    best: dict[int, int] = {}
    for line in lines:
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            start = int(parts[0])
            seconds = int(parts[1])
        except ValueError:
            continue
        if start not in best or seconds > best[start]:
            best[start] = seconds
    return sum(best.values()) / 3600


def cost_so_far(hours: float, rate: float, spent: float) -> float:
    return rate * hours + spent


def wall_limit_s(cap: float, rate: float, hours: float, spent: float) -> int:
    return round((cap - cost_so_far(hours, rate, spent)) / rate * 3600) - MARGIN_S


def wall_ok(limit_s: int) -> bool:
    return limit_s >= MIN_WALL_S


def next_action(exit_code: int, it_now: int, it_start: int, restarts: int, n: int) -> str:
    if it_now >= n:
        return "done"
    if exit_code == 0:
        return "cap_stop"
    if it_now > it_start and restarts < MAX_RESTARTS:
        return "restart"
    return "stopped"


def speed_s_per_it(samples: Sequence[tuple[int, int, int]]) -> float | None:
    if not samples:
        return None
    first: dict[int, int] = {}
    for _clock, it_done, start_no in samples:
        if start_no not in first:
            first[start_no] = it_done
    top = max(it_done for _clock, it_done, _start in samples)
    kept = [
        (clock, it_done, start_no)
        for clock, it_done, start_no in samples
        if it_done >= first[start_no] + WARMUP_ITERS and it_done >= top - WINDOW_ITERS
    ]
    dt = 0
    di = 0
    for (c1, i1, s1), (c2, i2, s2) in pairwise(kept):
        if s1 == s2:
            dt += c2 - c1
            di += i2 - i1
    if di < MIN_SPAN_ITERS:
        return None
    return dt / di


def projected_cost(cost_now: float, rate: float, speed: float, it_done: int, n: int, next_n: int) -> float:
    return cost_now + rate * ((n - it_done) + next_n) * speed / 3600


MANIFEST_SKIP = ("MANIFEST.sha256", "PULLED", "shutdown.txt", "resume.pt.tmp")


def proc1_start_epoch(stat_text: str, btime: int, clk_tck: int) -> int:
    rest = stat_text.rsplit(")", 1)[1].split()
    ticks = int(rest[19])
    return btime + ticks // clk_tck


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_lines(out_dir: Path) -> list[str]:
    rows = []
    for path in sorted(out_dir.rglob("*"), key=lambda p: p.relative_to(out_dir).as_posix()):
        if not path.is_file():
            continue
        if path.parent == out_dir and path.name in MANIFEST_SKIP:
            continue
        rel = path.relative_to(out_dir).as_posix()
        rows.append(f"{_sha256_file(path)}  {rel}")
    return rows


def write_manifest(out_dir: Path) -> str:
    lines = manifest_lines(out_dir)
    data = ("\n".join(lines) + "\n").encode()
    tmp = out_dir / "MANIFEST.sha256.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, out_dir / "MANIFEST.sha256")
    return hashlib.sha256(data).hexdigest()


def pulled_ok(out_dir: Path) -> bool:
    pulled = out_dir / "PULLED"
    manifest = out_dir / "MANIFEST.sha256"
    if not pulled.is_file() or not manifest.is_file():
        return False
    return pulled.read_text().strip() == _sha256_file(manifest)


def check_hardware(smi_csv: str, gpu_gb: int) -> str:
    if gpu_gb not in (40, 80):
        raise ValueError(f"unsupported GPU size {gpu_gb}")
    rows = [x.strip() for x in smi_csv.splitlines() if x.strip()]
    if len(rows) != 1:
        raise ValueError("expected exactly one GPU row")
    name, mib = rows[0].rsplit(",", 1)
    name = name.strip()
    mib = int(mib.strip())
    if "A100" not in name:
        raise ValueError(f"not an A100: {name}")
    lo, hi = (39000, 42000) if gpu_gb == 40 else (79000, 82500)
    if not (lo <= mib <= hi):
        raise ValueError(f"MiB {mib} not in {lo}..{hi} for {gpu_gb} GB")
    return f"{name} | {mib} MiB"


def build_command(arm: str, seed: str, n: str, out: str, pools: str, wall: str, variant: str) -> list[str]:
    if variant not in ("", "nosucc"):
        raise ValueError(f"unknown VARIANT '{variant}' (empty or nosucc)")
    if arm not in ("mlp", "gru"):
        raise ValueError("ARM must be mlp or gru on the rented machine")
    cmd = ["-m", "dreamnav.supermimic.runner", "--arm", arm, "--seed", seed, "--max-iterations", n, "--out", out,
           "--resume", "--pool", pools + "/train.pt", "--score-pool", pools + "/score.pt", "--wall-limit", wall,
           "--compile"]
    if variant == "nosucc":
        cmd.append("--no-success-term")
    return cmd


def last_iterations_done(log_path: Path) -> int:
    if not log_path.is_file():
        return 0
    last = None
    for line in log_path.read_text().splitlines():
        if line.strip():
            last = line
    if last is None:
        return 0
    return int(json.loads(last)["iteration"]) + 1


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return path.read_text().splitlines()


def _money() -> tuple[float, float, float] | None:
    try:
        rate = float(os.environ["P12R_RATE"])
        cap = float(os.environ["P12R_CAP"])
        spent = float(os.environ.get("P12R_SPENT", "0"))
    except (KeyError, ValueError):
        return None
    if rate <= 0 or cap <= 0:
        return None
    return rate, cap, spent


def _parse_samples(lines: Iterable[str]) -> list[tuple[int, int, int]]:
    out = []
    for line in lines:
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            out.append((int(parts[0]), int(parts[1]), int(parts[2])))
        except ValueError:
            continue
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cloud")
    sub = parser.add_subparsers(dest="sub", required=True)
    p = sub.add_parser("tick")
    p.add_argument("ledger")
    p = sub.add_parser("hours")
    p.add_argument("ledger")
    p = sub.add_parser("wall-limit")
    p.add_argument("ledger")
    p = sub.add_parser("next-action")
    for name in ("exit", "it_now", "it_start", "restarts", "n"):
        p.add_argument(name, type=int)
    p = sub.add_parser("sample")
    p.add_argument("samples")
    p.add_argument("log")
    p.add_argument("start_no", type=int)
    p = sub.add_parser("project")
    p.add_argument("ledger")
    p.add_argument("samples")
    p.add_argument("n", type=int)
    p.add_argument("next_n", type=int)
    p = sub.add_parser("manifest")
    p.add_argument("out")
    p = sub.add_parser("pulled-ok")
    p.add_argument("out")
    p = sub.add_parser("hardware")
    p.add_argument("gb", type=int)
    p = sub.add_parser("command")
    for name in ("arm", "seed", "n", "out", "pools", "wall"):
        p.add_argument(name)
    p.add_argument("variant", nargs="?", default="")
    args = parser.parse_args(argv)

    if args.sub == "tick":
        stat = Path("/proc/1/stat").read_text()
        btime = 0
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("btime "):
                btime = int(line.split()[1])
        start = proc1_start_epoch(stat, btime, os.sysconf("SC_CLK_TCK"))
        now = int(time.time())
        with open(args.ledger, "a") as f:
            f.write(f"{start} {now - start}\n")
        return 0
    if args.sub == "hours":
        print(f"{ledger_hours(_read_lines(Path(args.ledger))):.4f}")
        return 0
    if args.sub == "wall-limit":
        money = _money()
        if money is None:
            print("refused: P12R_RATE and P12R_CAP must be set to positive numbers")
            return 2
        rate, cap, spent = money
        hours = ledger_hours(_read_lines(Path(args.ledger)))
        limit = wall_limit_s(cap, rate, hours, spent)
        print(limit)
        return 0 if wall_ok(limit) else 3
    if args.sub == "next-action":
        print(next_action(args.exit, args.it_now, args.it_start, args.restarts, args.n))
        return 0
    if args.sub == "sample":
        with open(args.samples, "a") as f:
            f.write(f"{int(time.time())} {last_iterations_done(Path(args.log))} {args.start_no}\n")
        return 0
    if args.sub == "project":
        money = _money()
        if money is None:
            print("refused: P12R_RATE and P12R_CAP must be set to positive numbers")
            return 2
        rate, cap, spent = money
        hours = ledger_hours(_read_lines(Path(args.ledger)))
        samples = _parse_samples(_read_lines(Path(args.samples)))
        it_done = samples[-1][1] if samples else 0
        cost = cost_so_far(hours, rate, spent)
        speed = speed_s_per_it(samples)
        projected = projected_cost(cost, rate, speed, it_done, args.n, args.next_n) if speed is not None else None
        s = f"{speed:.4f}" if speed is not None else "none"
        p_str = f"{projected:.4f}" if projected is not None else "none"
        over = 1 if speed is not None and projected > cap else 0
        print(f"speed={s} cost={cost:.4f} projected={p_str} cap={cap:.4f} over={over}")
        return 0
    if args.sub == "manifest":
        print(write_manifest(Path(args.out)))
        return 0
    if args.sub == "pulled-ok":
        return 0 if pulled_ok(Path(args.out)) else 1
    if args.sub == "hardware":
        try:
            print(check_hardware(sys.stdin.read(), args.gb))
        except ValueError as error:
            print(f"refused: {error}")
            return 2
        return 0
    if args.sub == "command":
        try:
            print("python " + " ".join(build_command(args.arm, args.seed, args.n, args.out, args.pools, args.wall,
                                                     args.variant)))
        except ValueError as error:
            print(f"refused: {error}")
            return 2
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
