import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _lib():
    spec = importlib.util.spec_from_file_location("cloud_lib", ROOT / "scripts/p12r/cloud/cloud_lib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ledger_sums_highest_per_start():
    lines = ["1000 60", "1000 3600", "1000 1800", "5000 7200", "garbage", "5000 ", "", "5000 72"]
    assert _lib().ledger_hours(lines) == pytest.approx(3.0)       # (3600 + 7200) / 3600
    assert _lib().ledger_hours([]) == 0.0


def test_wall_limit_margin_and_floor():
    lib = _lib()
    assert lib.cost_so_far(10.0, 3.45, 34.5) == pytest.approx(69.0)
    assert lib.wall_limit_s(297.5625, 3.45, 0.0, 0.0) == 306000   # 86.25 h paid, less 75 min
    assert lib.wall_limit_s(297.5625, 3.45, 10.0, 34.5) == 234000
    assert lib.wall_limit_s(2.8, 2.0, 0.0, 0.0) == 540
    assert lib.wall_limit_s(2.84, 2.0, 0.0, 0.0) == 612
    assert lib.wall_limit_s(1.0, 2.0, 1.0, 0.0) < 0               # cap already passed
    assert [lib.wall_ok(x) for x in (-1, 0, 540, 599, 600, 612)] == [False, False, False, False, True, True]


def test_next_action_table():
    na = _lib().next_action
    assert na(0, 75000, 1, 0, 75000) == "done"
    assert na(1, 75000, 1, 0, 75000) == "done"
    assert na(0, 5001, 1, 0, 75000) == "cap_stop"                 # exit 0 before N is never restarted
    assert na(1, 1001, 1, 0, 75000) == "restart"
    assert na(137, 1001, 1001, 1, 75000) == "stopped"             # no progress since the previous start
    assert na(1, 0, 0, 0, 75000) == "stopped"
    assert na(1, 9001, 8001, 7, 75000) == "restart"
    assert na(1, 9001, 8001, 8, 75000) == "stopped"               # at most 8 restarts


def _run(first_it, last_it, clock0, start_no, warm=0):
    # one sample per 50 iterations, 60 s apart (1.2 s per iteration); `warm` extra seconds per sample
    # during the first 100 iterations after the start
    out, clock = [], clock0
    for it in range(first_it, last_it + 1, 50):
        out.append((clock, it, start_no))
        clock += 60 + (warm if it < first_it + 100 else 0)
    return out


def test_speed_skips_warmup_and_gaps():
    lib = _lib()
    assert lib.speed_s_per_it(_run(0, 1500, 0, 0, warm=340)) == pytest.approx(1.2)
    assert lib.speed_s_per_it(_run(0, 250, 0, 0, warm=340)) is None       # 150 iterations of samples
    assert lib.speed_s_per_it(_run(0, 300, 0, 0, warm=340)) == pytest.approx(1.2)
    two = _run(0, 1400, 0, 0, warm=340) + _run(1001, 1601, 99999, 1, warm=340)   # restart, clock gap
    assert lib.speed_s_per_it(two) == pytest.approx(1.2)
    assert lib.speed_s_per_it([]) is None


def test_projected_cost():
    lib = _lib()
    assert lib.projected_cost(10.0, 3.45, 1.2, 1000, 75000, 75000) == pytest.approx(181.35)
    assert lib.projected_cost(10.0, 3.45, 1.2, 75000, 75000, 0) == pytest.approx(10.0)


LIB = str(ROOT / "scripts/p12r/cloud/cloud_lib.py")


def test_proc1_start_epoch():
    stat = "1 (a b) c) S 0 1 1 0 -1 4194560 100 0 0 0 5 6 0 0 20 0 1 0 360000 1000 10 18446744073709551615"
    assert _lib().proc1_start_epoch(stat, 1700000000, 100) == 1700003600


def _tree(d):
    (d / "ckpt-000000").mkdir()
    (d / "ckpt-000000" / "actor.pt").write_bytes(b"A")
    (d / "ckpt-000000" / "PULLED").write_bytes(b"kept: only top-level names are skipped")
    (d / "log.jsonl").write_bytes(b'{"iteration": 0}\n{"iteration": 10}\n')
    for name in ("PULLED", "shutdown.txt", "resume.pt.tmp", "MANIFEST.sha256"):
        (d / name).write_bytes(b"old")


def test_manifest_and_pulled(tmp_path):
    lib = _lib()
    _tree(tmp_path)
    lines = lib.manifest_lines(tmp_path)
    assert [x.split("  ", 1)[1] for x in lines] == ["ckpt-000000/PULLED", "ckpt-000000/actor.pt", "log.jsonl"]
    assert lines[1].split("  ", 1)[0] == hashlib.sha256(b"A").hexdigest()
    digest = lib.write_manifest(tmp_path)
    data = (tmp_path / "MANIFEST.sha256").read_bytes()
    assert data == ("\n".join(lines) + "\n").encode() and digest == hashlib.sha256(data).hexdigest()
    assert not (tmp_path / "MANIFEST.sha256.tmp").exists()
    assert not lib.pulled_ok(tmp_path)                            # PULLED still says "old"
    (tmp_path / "PULLED").write_text(digest + "\n")
    assert lib.pulled_ok(tmp_path)
    (tmp_path / "log.jsonl").write_bytes(b"changed")
    lib.write_manifest(tmp_path)
    assert not lib.pulled_ok(tmp_path)                            # PULLED of an earlier manifest
    (tmp_path / "PULLED").unlink()
    assert not lib.pulled_ok(tmp_path)
    assert lib.last_iterations_done(tmp_path / "ckpt-000000" / "none.jsonl") == 0


def test_last_iterations_done(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text('{"iteration": 0}\n{"iteration": 990}\n\n')
    assert _lib().last_iterations_done(p) == 991


def test_check_hardware():
    lib = _lib()
    assert lib.check_hardware("NVIDIA A100-PCIE-40GB, 40960\n", 40) == "NVIDIA A100-PCIE-40GB | 40960 MiB"
    assert lib.check_hardware("NVIDIA A100-SXM4-80GB, 81920\n", 80).endswith("81920 MiB")
    for csv, gb in (("NVIDIA A100-PCIE-40GB, 40960\n", 80), ("NVIDIA A100-SXM4-80GB, 81920\n", 40),
                    ("NVIDIA GeForce RTX 4090, 24564\n", 40), ("NVIDIA RTX A6000, 40960\n", 40), ("", 40), ("NVIDIA A100-PCIE-40GB, 40960\n", 48),
                    ("NVIDIA A100-PCIE-40GB, 40960\nNVIDIA A100-PCIE-40GB, 40960\n", 40)):
        with pytest.raises(ValueError):
            lib.check_hardware(csv, gb)


def test_build_command():
    lib = _lib()
    base = ["-m", "dreamnav.supermimic.runner", "--arm", "mlp", "--seed", "0", "--max-iterations", "75000",
            "--out", "/o", "--resume", "--pool", "/p/train.pt", "--score-pool", "/p/score.pt",
            "--wall-limit", "306000", "--compile"]
    assert lib.build_command("mlp", "0", "75000", "/o", "/p", "306000", "") == base
    assert lib.build_command("mlp", "0", "75000", "/o", "/p", "306000", "nosucc") == [*base, "--no-success-term"]
    for arm, variant in (("mlp", "x"), ("ppo", ""), ("ppo", "nosucc")):
        with pytest.raises(ValueError):
            lib.build_command(arm, "0", "75000", "/o", "/p", "1", variant)


def _cli(*args, env=None, stdin=""):
    return subprocess.run([sys.executable, LIB, *args], capture_output=True, text=True, input=stdin,
                          env={"PATH": "/usr/bin:/bin", **(env or {})}, check=False)


def test_cli_money(tmp_path):
    led = tmp_path / "ledger.txt"
    led.write_text("1000 36000\n")                                # 10 h
    env = {"P12R_RATE": "3.45", "P12R_CAP": "297.5625", "P12R_SPENT": "34.5"}
    r = _cli("wall-limit", str(led), env=env)
    assert (r.returncode, r.stdout.strip()) == (0, "234000")
    r = _cli("wall-limit", str(led), env={"P12R_RATE": "3.45", "P12R_CAP": "36"})   # 1.5 yuan left
    assert r.returncode == 3
    r = _cli("wall-limit", str(led), env={"P12R_CAP": "70"})
    assert r.returncode == 2 and "refused" in r.stdout
    assert _cli("next-action", "0", "5001", "1", "0", "75000").stdout.strip() == "cap_stop"
    smp = tmp_path / "samples.txt"
    smp.write_text("".join(f"{60 * i} {50 * i} 0\n" for i in range(3, 31)))   # 1.2 s/it, 150..1500
    r = _cli("project", str(led), str(smp), "150000", "75000", env=env)
    assert "over=1" in r.stdout and "speed=1.2" in r.stdout       # 69 + 3.45 * 223500 * 1.2 / 3600 = 326.0
    r = _cli("project", str(led), str(smp), "75000", "75000", env=env)
    assert "over=0" in r.stdout                                   # 69 + 170.8 = 239.8 < 297.56
    assert _cli("hours", str(tmp_path / "missing.txt")).stdout.strip() == "0.0000"
    r = _cli("project", str(led), str(smp), "1600", "0", env=env)
    assert "over=0" in r.stdout
    assert _cli("hardware", "40", stdin="NVIDIA GeForce RTX 4090, 24564\n").returncode == 2
