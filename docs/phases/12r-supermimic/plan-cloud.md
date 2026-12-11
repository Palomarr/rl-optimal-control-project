# Phase 12r rented-A100 launcher: implementation plan (rev 2, 2026-12-07, APPROVED by the user 2026-12-07 with its five choices)

> **For agentic workers:** executed task by task under the "Delegate protocol" of `plan-part2.md` (lines
> 184 to 200), with the file prefix `pc` in place of `p2` (`scripts/p12r/pct<N>_block.md`, `pct<N>.sha`,
> `pct<N>_mutants.sh`). Steps use checkbox syntax. Tasks marked (Claude) are not delegated.

**Goal:** the scripts that train the two long section 12 runs on one rented AutoDL A100 under a spending cap
enforced by the launcher, copy the results to the user's PC, and shut the machine down.

**Architecture:** every rule that involves money, restarts, hashes or the hardware check is a pure function in
one stdlib-only Python module, tested on the PC without a GPU. Three bash scripts (setup, launcher, pull) only
call that module, the training command and system tools. The training command is the one of `train.sbatch`
lines 87 to 88, proven equal by a test.

**Tech stack:** bash, Python 3.12 standard library, pytest under WSL (`scripts/p12r/pytest.sh`), rsync, ssh,
tmux.

**Spec:** `docs/phases/12r-supermimic/spec.md` section 13 (rev 5; 13.9 approved 2026-12-07). Section numbers
below (13.x) refer to it.

## Global constraints

1. Nothing under `dreamnav/` changes. The runs use the code of `9d14f6d`.
2. No credential on the rented machine: no NYU login, no GitHub token, no private key. The repo comes from the
   public fork over https. Every copy is pulled from the PC.
3. Pulled `.pt` files are loaded only with `weights_only=True`.
4. No port is opened and no server is started, on either machine.
5. The final-test courses 1430000 to 1430149 are never flown or scored by anything in this plan.
6. No instance is started before the reading of job 63788 exists and says "parking removed" (13, condition).
   Tasks T0 to T5 cost nothing and may be done before it.
7. Money is in yuan. `P12R_RATE` = the hourly rate on the order screen; default cap = 86.25 x rate.
   Pay-as-you-go instances only.
8. Ruff baseline 323 must not grow; suite baseline 1354 passed plus the new tests.
9. One-line commit messages, no trailers: `Phase 12r cloud T<N>: ...`. Never push to `origin`; pushes to the
   fork need the user's yes.
10. Delegated tests run on CPU, need no GPU, no network, no `data/`, no `runs/`; they write only under
    pytest's `tmp_path`.
11. Test command `P12R_PYTEST <args>` = `scripts/p12r/pytest.sh <args>` (WSL wrapper).

## Review focus (traps; each pinned by a named test or a live check)

1. A stop at the cap exits 0 and must never be restarted: `test_next_action_table`,
   `test_loop_exit_zero_is_cap_stop`.
2. The ledger must take the highest second count of each instance start, not the last line, and must survive
   a half-written line: `test_ledger_sums_highest_per_start`.
3. The 75-minute margin and the 600-second floor (0 means "no limit" to the runner):
   `test_wall_limit_margin_and_floor`.
4. In a container the boot time is the host's: the ledger key is the start of process 1:
   `test_proc1_start_epoch`, and live check 0.
5. A `PULLED` left from an earlier manifest must not shut the machine down: `test_pulled_ok`,
   `test_loop_stale_pulled_does_not_power_off`.
6. The cloud command must equal the cluster command: `test_command_equals_train_sbatch`.
7. A crash that made no progress since the last start must stop the loop: `test_loop_two_crashes_no_progress`.
8. The projection must not use compile warm-up or the gap across a restart: `test_speed_skips_warmup_and_gaps`.

## File structure

| File | Responsibility |
|---|---|
| `scripts/p12r/cloud/cloud_lib.py` | all rules as pure functions, plus a CLI the bash scripts call |
| `scripts/p12r/cloud/train_cloud.sh` | launcher on the rented machine: pre-flight, run loop, manifest, shutdown |
| `scripts/p12r/cloud/setup_cloud.sh` | one-time setup on the rented machine: tools, clone, venv, pools |
| `scripts/p12r/cloud/pull_cloud.sh` | on the PC (WSL): rsync loop, manifest check, writes `PULLED`, idle warning |
| `scripts/p12r/cloud/requirements.lock` | `pip freeze` of the cluster overlay (T0) |
| `tests/test_p12r_cloud.py` | tests of the module (T1, T2) |
| `tests/test_p12r_cloud_sh.py`, `tests/p12r_cloud_fake_py.sh` | tests of the scripts with a fake runner (T3, T4) |
| `docs/phases/12r-supermimic/cloud-runsheet.md` | the user's steps, checks 0 to 6 (T5) |

## Shared definitions

```
BASE_COMMIT = "9d14f6d"     MARGIN_S = 4500 (75 min)     MIN_WALL_S = 600      MAX_RESTARTS = 8
WARMUP_ITERS = 100          MIN_SPAN_ITERS = 200         WINDOW_ITERS = 1000   PULLED_WAIT_S = 3600
MANIFEST_SKIP = ("MANIFEST.sha256", "PULLED", "shutdown.txt", "resume.pt.tmp")
Ledger file: one line per minute, "<start_epoch> <seconds_since_start>", two integers.
Samples file (in the ledger's directory): one line per minute, "<clock_s> <iterations_done> <start_no>", three integers;
  iterations_done = the "iteration" of the last line of OUT/log.jsonl + 1 (0 if no log);
  start_no = 0 for the first start of a run in this OUT, +1 at every restart.
Work directory on the machine: W=/root/autodl-tmp  REPO=$W/repo  VENV=$W/venv  POOLS=$W/pools
  OUT=$W/runs/<name>   ledger=$P12R_LEDGER (/root/p12r-ledger.txt)   samples=$(dirname ledger)/p12r-samples-$(basename OUT).txt
```

## Task overview

| Task | Title | Who |
|---|---|---|
| T0 | Baseline, lock file, cluster reference lines | Claude + user |
| T1 | Money and restart rules (`cloud_lib.py`, part 1) | Delegate |
| T2 | Files, hardware, command, CLI (`cloud_lib.py`, part 2) | Delegate |
| T3 | Launcher `train_cloud.sh` | Delegate |
| T4 | `setup_cloud.sh` and `pull_cloud.sh` | Delegate |
| T5 | Gates, run-sheet, records | Claude |
| T6 | Live checks 0 to 6 on the rented machine, then the two runs | Claude + user, after the verdict |

---

### T0: Baseline, lock file, cluster reference lines (Claude + user)

- [ ] `P12R_PYTEST -q` gives 1354 passed; `ruff check .` gives 323. Stop if either differs.
- [ ] The user runs on the cluster (Jupyter terminal) and pastes the output or brings the file by run-sheet
  step 9:

```bash
cd /scratch/$USER/p12r-repo && singularity exec --overlay /scratch/$USER/p12r/overlay.ext3:ro $(cat /scratch/$USER/p12r/image.txt) /bin/bash -c "source /ext3/env.sh && pip freeze > ~/p12r-freeze.txt && python -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())'"; wc -l ~/p12r-freeze.txt; sha256sum /scratch/$USER/p12r-pools/train.pt /scratch/$USER/p12r-pools/score.pt; grep -m1 'model name' /proc/cpuinfo; grep -m1 "TRAIN gpu" p12r-train-63788.out
```

- [ ] Claude saves the freeze text as `scripts/p12r/cloud/requirements.lock` unchanged, and records the two
  pool hashes, the Python/torch/CUDA/cuDNN line and the driver line in `part2-results.md` under
  "### Rented machine: cluster reference". Commit.

### T1: Money and restart rules (Delegate)

**Files:** Create `scripts/p12r/cloud/cloud_lib.py`; Test `tests/test_p12r_cloud.py`.

**Interfaces (produces; standard library only, no torch, no numpy):**

```python
MARGIN_S = 4500; MIN_WALL_S = 600; MAX_RESTARTS = 8
WARMUP_ITERS = 100; MIN_SPAN_ITERS = 200; WINDOW_ITERS = 1000
def ledger_hours(lines: Iterable[str]) -> float
    # lines "<start_epoch> <seconds>"; a line that is not exactly two integers is skipped;
    # result = sum over start_epoch of the highest seconds seen, divided by 3600
def cost_so_far(hours: float, rate: float, spent: float) -> float            # rate * hours + spent
def wall_limit_s(cap: float, rate: float, hours: float, spent: float) -> int
    # int(round((cap - cost_so_far(hours, rate, spent)) / rate * 3600)) - MARGIN_S
def wall_ok(limit_s: int) -> bool                                            # limit_s >= MIN_WALL_S
def next_action(exit_code: int, it_now: int, it_start: int, restarts: int, n: int) -> str
    # "done" if it_now >= n; else "cap_stop" if exit_code == 0; else "restart" if it_now > it_start and
    # restarts < MAX_RESTARTS; else "stopped".  it_now / it_start = the iteration in resume.pt now / at the
    # previous start (0 when there was no resume.pt)
def speed_s_per_it(samples: Sequence[tuple[int, int, int]]) -> float | None
    # samples (clock_s, iterations_done, start_no) in file order. Keep a sample if iterations_done >=
    # (first iterations_done of its start_no) + WARMUP_ITERS and iterations_done >= (largest iterations_done
    # of all samples) - WINDOW_ITERS. Over consecutive kept samples with the same start_no: speed =
    # sum(clock differences) / sum(iteration differences). None if that iteration sum < MIN_SPAN_ITERS.
def projected_cost(cost_now: float, rate: float, speed: float, it_done: int, n: int, next_n: int) -> float
    # cost_now + rate * ((n - it_done) + next_n) * speed / 3600
```

- [ ] **Step 1: write the red tests** (`tests/test_p12r_cloud.py`):

```python
import importlib.util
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
```

- [ ] **Step 2:** `P12R_PYTEST tests/test_p12r_cloud.py` fails: the file `cloud_lib.py` does not exist.
- [ ] **Step 3 (delegate):** implement the Interfaces block exactly. No other function, no I/O.
- [ ] **Step 4:** the five tests pass; `ruff check scripts/p12r/cloud tests/test_p12r_cloud.py` is clean.
- [ ] **Step 5 (Claude) mutants** `scripts/p12r/pct1_mutants.sh`, each must turn its test red: ledger `max`
  replaced by the last value (`test_ledger_sums_highest_per_start`); `- MARGIN_S` dropped, and `>=` replaced
  by `>` in `wall_ok` (`test_wall_limit_margin_and_floor`); `exit_code == 0` branch moved after the restart
  branch, and `restarts < 8` replaced by `<= 8` (`test_next_action_table`); the warm-up filter dropped, and
  the same-`start_no` condition dropped (`test_speed_skips_warmup_and_gaps`); `next_n` dropped
  (`test_projected_cost`).
- [ ] **Step 6:** commit `Phase 12r cloud T1: money and restart rules`.

### T2: Files, hardware, command, CLI (Delegate)

**Files:** Modify `scripts/p12r/cloud/cloud_lib.py`; Modify `tests/test_p12r_cloud.py` (append).

**Interfaces (consumes T1; produces):**

```python
MANIFEST_SKIP = ("MANIFEST.sha256", "PULLED", "shutdown.txt", "resume.pt.tmp")
def proc1_start_epoch(stat_text: str, btime: int, clk_tck: int) -> int
    # stat_text = /proc/1/stat. Take the text after the LAST ")" and split it; index 19 of that list is the
    # start time in clock ticks since boot (field 22 of the file). Return btime + ticks // clk_tck.
def manifest_lines(out_dir: Path) -> list[str]
    # every regular file under out_dir, recursive, except files directly in out_dir whose name is in
    # MANIFEST_SKIP; one line "<sha256 hex>  <posix path relative to out_dir>" (two spaces, as sha256sum
    # prints); sorted by path
def write_manifest(out_dir: Path) -> str
    # writes the lines plus a final newline to out_dir/MANIFEST.sha256 (compute the lines first, write
    # MANIFEST.sha256.tmp, os.replace); returns the sha256 hex of the manifest file's bytes
def pulled_ok(out_dir: Path) -> bool
    # True only if out_dir/PULLED and out_dir/MANIFEST.sha256 both exist and PULLED's text, stripped,
    # equals the sha256 hex of the manifest file's bytes
def check_hardware(smi_csv: str, gpu_gb: int) -> str
    # smi_csv = output of `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`.
    # ValueError unless gpu_gb in (40, 80), exactly one non-empty line, "A100" in the name, and the MiB
    # value is in 39000..42000 for 40 or 79000..82500 for 80. Returns "<name> | <MiB> MiB".
def build_command(arm: str, seed: str, n: str, out: str, pools: str, wall: str, variant: str) -> list[str]
    # ValueError("unknown VARIANT '<v>' (empty or nosucc)") unless variant in ("", "nosucc");
    # ValueError("ARM must be mlp or gru on the rented machine") unless arm in ("mlp", "gru").
    # Returns ["-m", "dreamnav.supermimic.runner", "--arm", arm, "--seed", seed, "--max-iterations", n,
    #  "--out", out, "--resume", "--pool", pools + "/train.pt", "--score-pool", pools + "/score.pt",
    #  "--wall-limit", wall, "--compile"] and, for nosucc, one more token "--no-success-term".
def last_iterations_done(log_path: Path) -> int   # "iteration" of the last non-empty line + 1; 0 if no file
def main(argv: list[str] | None = None) -> int    # the CLI below
```

CLI (`python cloud_lib.py <sub> ...`; only `wall-limit` and `project` read money, from the environment:
`P12R_RATE`, `P12R_CAP`, `P12R_SPENT` default 0; every other sub-command works with none of them set; in
those two a missing or non-positive rate or cap prints `refused: P12R_RATE and P12R_CAP ...`
and returns 2; a ledger or samples file that does not exist counts as empty):

| Sub-command | Prints | Exit |
|---|---|---|
| `tick LEDGER` | appends `"<proc1_start_epoch> <now - start>"` from `/proc/1/stat`, `btime` of `/proc/stat`, `os.sysconf("SC_CLK_TCK")` | 0 |
| `hours LEDGER` | hours, 4 decimals | 0 |
| `wall-limit LEDGER` | the integer of `wall_limit_s` | 0, or 3 if not `wall_ok` |
| `next-action EXIT IT_NOW IT_START RESTARTS N` | the word | 0 |
| `sample SAMPLES LOG START_NO` | appends `"<now> <last_iterations_done> <start_no>"` | 0 |
| `project LEDGER SAMPLES N NEXT_N` | `speed=<s or none> cost=<c> projected=<p or none> cap=<cap> over=<0 or 1>` (numbers with 4 decimals); `it_done` = the iterations_done of the last sample; `over=1` only when a speed exists and projected > cap | 0 |
| `manifest OUT` | the manifest's sha256 | 0 |
| `pulled-ok OUT` | nothing | 0 if `pulled_ok`, else 1 |
| `hardware GB` (csv on stdin) | the returned string, or `refused: <error>` | 0 or 2 |
| `command ARM SEED N OUT POOLS WALL [VARIANT]` | `python ` + the tokens joined by spaces, or `refused: <error>` | 0 or 2 |

- [ ] **Step 1: write the red tests** (appended; each uses `tmp_path`, no network):

```python
import hashlib
import subprocess
import sys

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
                          env={"PATH": "/usr/bin:/bin", **(env or {})})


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
```

- [ ] **Step 2:** the new tests fail with `AttributeError` (missing functions).
- [ ] **Step 3 (delegate):** implement the Interfaces block and the CLI table exactly, with `argparse`
  sub-parsers. `tick` and `sample` are the only functions that read the clock or `/proc`.
- [ ] **Step 4:** `P12R_PYTEST tests/test_p12r_cloud.py` passes (11 tests); ruff clean.
- [ ] **Step 5 (Claude) mutants** `pct2_mutants.sh`: `proc1_start_epoch` returns `btime` (the boot-id
  defect) (`test_proc1_start_epoch`); `"PULLED"` removed from `MANIFEST_SKIP`, and `pulled_ok` returns True
  whenever `PULLED` exists (`test_manifest_and_pulled`); `"A100" in name` dropped, and the memory range
  dropped (`test_check_hardware`); `"--compile"` dropped, and `"--no-success-term"` replaced by
  `"--no-success"` (`test_build_command`); exit 3 replaced by 0 (`test_cli_money`).
- [ ] **Step 6:** commit `Phase 12r cloud T2: manifest, hardware check, command, CLI`.

### T3: Launcher `train_cloud.sh` (Delegate)

**Files:** Create `scripts/p12r/cloud/train_cloud.sh`, `tests/test_p12r_cloud_sh.py`,
`tests/p12r_cloud_fake_py.sh`.

**Interfaces:** consumes the CLI of T2. Usage: `train_cloud.sh ARM SEED N OUT [VARIANT]` and
`train_cloud.sh --print-command ARM SEED N OUT [VARIANT]`.

Settings (environment): `P12R_RATE`, `P12R_CAP` (required), `P12R_SPENT` (0), `P12R_GPU_GB` (required: 40 or
80), `P12R_NEXT` (empty, or `"ARM SEED N OUT VARIANT"`), `P12R_POWEROFF_CMD` (`/usr/bin/shutdown`),
`P12R_NO_POWEROFF` (0), `P12R_POWEROFF_KEEPS_DISK` (0), `P12R_POOLS` (`/root/autodl-tmp/pools`),
`P12R_LEDGER` (`/root/p12r-ledger.txt`), `P12R_PY` (`python`: the venv's python, used for the runner and for
`cloud_lib.py`). Test-only settings, each printed as `CLOUD TEST SETTING <name>=<value>` when set and refused
(exit 2) unless OUT starts with `/tmp/`: `P12R_TEST_NO_PREFLIGHT=1`, `P12R_TICK_S` (60), `P12R_PULLED_WAIT_S`
(3600).

Behaviour, in this order. Every refusal prints `CLOUD refused: <reason>` and exits 2.

1. `--print-command`: print the output of `cloud_lib.py command ARM SEED N OUT $P12R_POOLS WALL
   VARIANT` (the sixth argument is the literal word `WALL`) and exit with its code. Nothing else runs.
2. Refusals before anything else, in this order: `cloud_lib.py command ...` (with `1` as WALL) must exit 0
   (unknown VARIANT, `ppo`); a test-only setting with OUT outside `/tmp/` (the message names `/tmp/`); `P12R_RATE`, `P12R_CAP`
   missing or not positive (the message names `P12R_RATE`); `P12R_GPU_GB` not 40 or 80. Then `mkdir -p OUT`.
3. Pre-flight (skipped only by `P12R_TEST_NO_PREFLIGHT=1`): inside tmux (`$TMUX` set); `gcc` and `rsync`
   found; `git -C REPO status --porcelain` empty and `git -C REPO diff --quiet 9d14f6d HEAD -- dreamnav/`;
   `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | cloud_lib.py hardware
   $P12R_GPU_GB` exits 0; if `OUT/hardware.txt` exists its text must equal the returned string, else it is
   written; 20 GB free on OUT's disk; both pool files exist; unless `P12R_NO_POWEROFF=1`, the first word of
   `P12R_POWEROFF_CMD` is an executable file. REPO = the repo that contains the script.
4. `OUT/env.txt`, written before the first start only: Python version, `nvidia-smi` driver version,
   `torch.__version__`, `torch.version.cuda`, cuDNN version, CPU model, `git rev-parse HEAD`, `9d14f6d`, the
   full `pip freeze`.
5. Delete `OUT/PULLED`. Run `cloud_lib.py tick` once now, so that the time since power-on is counted
   before the first start. Start the minute loop in the background (stopped when the launcher exits): every
   `P12R_TICK_S` seconds `cloud_lib.py tick` and `sample` (samples file: see Shared definitions); every 10th pass `project` with NEXT_N = the N of
   `P12R_NEXT` or 0; on `over=1` create `OUT/.cap-pending` once and remember the line.
6. Run loop. `IT_START` = iteration in `OUT/resume.pt` (0 if none), read with the line of `train.sbatch` 62
   using `$P12R_PY`. `WALL=$(cloud_lib.py wall-limit LEDGER)`; exit 3 means: ACTION=`cap_stop`, write
   `cap-stop.txt`, go to 8. `cd REPO` once, then start `PYTHONPATH=REPO $P12R_PY <tokens of cloud_lib.py
   command ... WALL VARIANT> &` directly, not inside a subshell or a pipe, so that `$!` is the training
   process itself, and wait for it. While it runs, if `.cap-pending` exists: wait until `resume.pt` is newer than
   `.cap-pending`, then send the training process SIGTERM and set `CAPKILL=1`.
7. After the exit: `ACTION=$(cloud_lib.py next-action RC IT_NOW IT_START RESTARTS N)`; if `CAPKILL=1` and
   ACTION is not `done`, ACTION=`cap_stop`. `restart`: append `"<date -Is> iteration=<IT_NOW> exit=<RC>"` to
   `OUT/restarts.txt`, RESTARTS+1, START_NO+1, back to 6. `cap_stop`: write `OUT/cap-stop.txt` (ledger
   hours, cost, cap, iteration, the remembered projection line). `stopped`: print `CLOUD STOPPED unfinished`.
8. Stop the minute loop (kill it and wait for it; nothing of it may outlive this point, in particular not
   across the `exec` below). Remove `.cap-pending`; `cloud_lib.py manifest OUT` (always last). If ACTION is
   `done` and `P12R_NEXT` is not empty: `exec` the script with the words of `P12R_NEXT` (four, or five with
   a VARIANT; split on spaces, so no path with a space) and `P12R_NEXT=` (empty).
9. Otherwise this was the last run: wait for `cloud_lib.py pulled-ok OUT`, checking every `P12R_TICK_S`
   seconds and running `cloud_lib.py tick` at every check (the machine is still billed), up to `P12R_PULLED_WAIT_S`. On success, or on timeout with `P12R_POWEROFF_KEEPS_DISK=1`: write
   the reason to `OUT/shutdown.txt` and run `P12R_POWEROFF_CMD`. On timeout without it: write
   `still waiting for PULLED` to `OUT/shutdown.txt` and keep waiting without a bound; a later valid `PULLED`
   still powers off. With `P12R_NO_POWEROFF=1` there is no wait: print `CLOUD done: stop the machine by hand`.
10. Exit code: 0 for `done`, 4 for `cap_stop`, 5 for `stopped`.

`tests/p12r_cloud_fake_py.sh` (the fake `P12R_PY`; literal):

```bash
#!/bin/bash
# Fake python for the launcher tests. "-c ..." prints the fake resume iteration; "-m dreamnav.supermimic.runner
# ..." plays one line of OUT/scenario ("<exit code> <iteration after> [<seconds>]") per start: with <seconds> it
# writes its pid to OUT/fake_pid and becomes "sleep <seconds>"; anything else goes to the real python3.
out() { while [ $# -gt 0 ]; do [ "$1" = --out ] && { echo "$2"; return; }; shift; done; }
case "$1" in
  -c) cat "$FAKE_OUT/fake_iter" 2>/dev/null || echo 0 ;;
  -m) [ "$2" = dreamnav.supermimic.runner ] || exec python3 "$@"
      O=$(out "$@"); K=$(cat "$O/starts" 2>/dev/null || echo 0); echo $((K + 1)) > "$O/starts"
      echo "$*" >> "$O/argv.txt"
      read -r RC IT SL < <(sed -n "$((K + 1))p" "$O/scenario"); echo "$IT" > "$O/fake_iter"
      echo "{\"iteration\": $((IT - 1))}" >> "$O/log.jsonl"; touch "$O/resume.pt"
      [ -z "$SL" ] || { echo $$ > "$O/fake_pid"; exec sleep "$SL"; }
      exit "$RC" ;;
  *) exec python3 "$@" ;;
esac
```

- [ ] **Step 1: write the red tests** (`tests/test_p12r_cloud_sh.py`):

```python
import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="bash launcher tests run under WSL")
ROOT = Path(__file__).resolve().parents[1]
SH = str(ROOT / "scripts/p12r/cloud/train_cloud.sh")
FAKE = str(ROOT / "tests/p12r_cloud_fake_py.sh")
WILD = ("--out", "--pool", "--score-pool", "--wall-limit")


def _mask(tokens):
    return ["*" if i and tokens[i - 1] in WILD else t for i, t in enumerate(tokens)]


def _sbatch_tokens(variant):
    lines = (ROOT / "scripts/p12r/hpc/train.sbatch").read_text(encoding="utf-8").splitlines()
    text = (lines[86].rstrip().rstrip("\\") + " " + lines[87]).strip()       # lines 87 and 88
    assert text.startswith("py -m dreamnav.supermimic.runner"), text
    flags = re.search(r'^\s*nosucc\) FLAGS="([^"]*)"', "\n".join(lines), re.M).group(1)
    env = {"ARM": "mlp", "SEED": "0", "N": "75000", "OUT": "o", "POOLS": "p", "WALL": "1",
           "FLAGS": flags if variant == "nosucc" else ""}
    return shlex.split(re.sub(r"\$(\w+)", lambda m: env[m.group(1)], text[len("py "):]))


@pytest.mark.parametrize("variant", ["", "nosucc"])
def test_command_equals_train_sbatch(variant):
    r = subprocess.run(["bash", SH, "--print-command", "mlp", "0", "75000", "/x/out", variant],
                       capture_output=True, text=True, env={**os.environ, "P12R_PY": "python3"})
    assert r.returncode == 0, r.stdout + r.stderr
    mine = shlex.split(r.stdout.strip())
    assert mine[0] == "python"
    assert _mask(mine[1:]) == _mask(_sbatch_tokens(variant))
    assert ("--no-success-term" in mine) == (variant == "nosucc") and "--compile" in mine


def test_refusals(tmp_path):
    env = {**os.environ, "P12R_PY": "python3"}
    for args in (["mlp", "0", "10", str(tmp_path), "bogus"], ["ppo", "0", "10", str(tmp_path)]):
        r = subprocess.run(["bash", SH, *args], capture_output=True, text=True, env=env)
        assert r.returncode == 2 and "CLOUD refused" in r.stdout
    r = subprocess.run(["bash", SH, "mlp", "0", "10", "/tmp/p12r-x"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "P12R_RATE" in r.stdout                     # no rate, no cap
    r = subprocess.run(["bash", SH, "mlp", "0", "10", str(ROOT / "nope")], capture_output=True, text=True,
                       env={**env, "P12R_TEST_NO_PREFLIGHT": "1", "P12R_RATE": "1", "P12R_CAP": "99",
                            "P12R_GPU_GB": "40"})
    assert r.returncode == 2 and "/tmp/" in r.stdout                         # test setting outside /tmp


def _launch(scenario, n="3000", extra=None, hang=False):
    out = Path("/tmp") / f"p12r-cloud-{os.getpid()}-{abs(hash(scenario))}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "scenario").write_text(scenario)
    (out / "PULLED").write_text("0" * 64 + "\n")                  # stale: the launcher must delete it
    env = {**os.environ, "P12R_PY": FAKE, "FAKE_OUT": str(out), "P12R_TEST_NO_PREFLIGHT": "1",
           "P12R_RATE": "1", "P12R_CAP": "100000", "P12R_GPU_GB": "40", "P12R_TICK_S": "1",
           "P12R_PULLED_WAIT_S": "3", "P12R_LEDGER": str(out.parent / (out.name + ".ledger")),
           "P12R_POWEROFF_CMD": f"touch {out}.off", "P12R_POOLS": "/tmp/pools", **(extra or {})}
    Path(f"{out}.off").unlink(missing_ok=True)
    Path(env["P12R_LEDGER"]).unlink(missing_ok=True)
    cmd = ["bash", SH, "mlp", "0", n, str(out), "nosucc"]
    if hang:                                                      # the caller ends it with _stop
        return subprocess.Popen(cmd, env=env, start_new_session=True, stdout=subprocess.DEVNULL), out
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    return r, out


def _stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _lines(p):
    return p.read_text().splitlines() if p.exists() else []


def test_loop_crash_then_finish():
    r, out = _launch("1 1001\n0 3000\n", extra={"P12R_POWEROFF_KEEPS_DISK": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / "starts").read_text().strip() == "2" and len(_lines(out / "restarts.txt")) == 1
    assert "iteration=1001" in _lines(out / "restarts.txt")[0]
    assert all("--resume" in a and "--no-success-term" in a for a in _lines(out / "argv.txt"))
    assert (out / "MANIFEST.sha256").exists() and not (out / "cap-stop.txt").exists()
    assert Path(f"{out}.off").exists()                    # no PULLED in 3 s, disk kept: powered off
    assert "restarts.txt" in (out / "MANIFEST.sha256").read_text()


def test_loop_exit_zero_is_cap_stop():
    r, out = _launch("0 1001\n0 3000\n", extra={"P12R_NO_POWEROFF": "1"})
    assert r.returncode == 4
    assert (out / "starts").read_text().strip() == "1" and (out / "cap-stop.txt").exists()
    assert not (out / "restarts.txt").exists() and "cap-stop.txt" in (out / "MANIFEST.sha256").read_text()
    assert not Path(f"{out}.off").exists()


def test_loop_two_crashes_no_progress():
    r, out = _launch("1 1001\n1 1001\n0 3000\n", extra={"P12R_NO_POWEROFF": "1"})
    assert r.returncode == 5 and (out / "starts").read_text().strip() == "2"
    assert len(_lines(out / "restarts.txt")) == 1 and "stop the machine by hand" in r.stdout


def test_loop_stale_pulled_does_not_power_off():
    proc, out = _launch("0 3000\n", hang=True)                   # disk not confirmed kept: waits without bound
    try:
        time.sleep(8)
        assert not (out / "PULLED").exists()                     # the stale one was deleted at the start
        (out / "PULLED").write_text("1" * 64 + "\n")             # the sha256 of another manifest
        time.sleep(6)
        assert proc.poll() is None and not Path(f"{out}.off").exists()
        assert "still waiting for PULLED" in (out / "shutdown.txt").read_text()
        good = hashlib.sha256((out / "MANIFEST.sha256").read_bytes()).hexdigest()
        (out / "PULLED").write_text(good + "\n")
        assert proc.wait(timeout=20) == 0 and Path(f"{out}.off").exists()
    finally:
        _stop(proc)


def test_wall_limit_refusal_starts_nothing():
    r, out = _launch("0 3000\n", extra={"P12R_CAP": "1.3", "P12R_NO_POWEROFF": "1"})   # under the floor
    assert r.returncode == 4 and not (out / "starts").exists() and (out / "cap-stop.txt").exists()


def test_next_run_starts_only_after_done():
    nxt = Path("/tmp") / f"p12r-cloud-next-{os.getpid()}"
    shutil.rmtree(nxt, ignore_errors=True)
    nxt.mkdir()
    (nxt / "scenario").write_text("0 3000\n")
    r, out = _launch("0 3000\n", extra={"P12R_NEXT": f"mlp 1 3000 {nxt} nosucc", "P12R_NO_POWEROFF": "1"})
    assert r.returncode == 0 and (nxt / "MANIFEST.sha256").exists() and "--seed 1" in (nxt / "argv.txt").read_text()
    shutil.rmtree(nxt)
    nxt.mkdir()
    (nxt / "scenario").write_text("0 3000\n")
    r, out = _launch("0 1001\n", extra={"P12R_NEXT": f"mlp 1 3000 {nxt} nosucc", "P12R_NO_POWEROFF": "1"})
    assert r.returncode == 4 and not (nxt / "starts").exists()


def test_cap_pending_sigterm_after_save():
    proc, out = _launch("0 1001 60\n", extra={"P12R_NO_POWEROFF": "1"}, hang=True)
    try:
        time.sleep(4)
        pid = int((out / "fake_pid").read_text())
        (out / ".cap-pending").write_text("")
        time.sleep(3)
        assert proc.poll() is None                               # no save since the mark: not stopped yet
        os.kill(pid, 0)                                          # the training process is alive
        (out / "resume.pt").touch()                              # the next save
        assert proc.wait(timeout=20) == 4 and (out / "cap-stop.txt").exists()
        assert (out / "starts").read_text().strip() == "1" and not (out / ".cap-pending").exists()
        with pytest.raises(ProcessLookupError):                  # the training process itself was ended
            os.kill(pid, 0)
    finally:
        _stop(proc)
```

  Note for the fake: with `P12R_NEXT` the fake's `-c` reads `FAKE_OUT`, the first run's directory; the second
  run therefore starts with `IT_START` 3000 and still finishes (`it_now >= n`). The tests rely on nothing else.

- [ ] **Step 2:** the tests fail: `train_cloud.sh` does not exist.
- [ ] **Step 3 (delegate):** write the two files; `set -uo pipefail`; no `eval` except for running
  `P12R_POWEROFF_CMD`.
- [ ] **Step 4:** `P12R_PYTEST tests/test_p12r_cloud_sh.py` passes (10 tests); `bash -n` clean.
- [ ] **Step 5 (Claude) review beyond the tests:** behaviour items 3 and 4 line by line (no test reaches
  them; live checks 2 and 6 do), the projection that creates `.cap-pending` (live check 5), no secret or
  network use.
  **Mutants** `pct3_mutants.sh`: the `cap_stop` branch restarts (`test_loop_exit_zero_is_cap_stop`); the
  `rm OUT/PULLED` dropped, and `pulled-ok` replaced by `[ -f OUT/PULLED ]`
  (`test_loop_stale_pulled_does_not_power_off`); `P12R_NEXT` started on any ACTION
  (`test_next_run_starts_only_after_done`); exit 3 of `wall-limit` ignored
  (`test_wall_limit_refusal_starts_nothing`); `CAPKILL` ignored, and the SIGTERM sent without waiting for
  the newer `resume.pt` (`test_cap_pending_sigterm_after_save`); manifest written before `restarts.txt`
  (`test_loop_crash_then_finish`); `--resume` dropped in `build_command` (`test_command_equals_train_sbatch`).
- [ ] **Step 6:** commit `Phase 12r cloud T3: launcher`.

### T4: `setup_cloud.sh` and `pull_cloud.sh` (Delegate)

**Files:** Create `scripts/p12r/cloud/setup_cloud.sh`, `scripts/p12r/cloud/pull_cloud.sh`; Modify
`tests/test_p12r_cloud_sh.py` (append).

**`setup_cloud.sh`** (run once on the machine as root; no arguments; idempotent; prints `SETUP <step> ok`
per step and stops at the first failure):
1. `apt-get update && apt-get install -y tmux rsync gcc git` (skipped per tool already found).
2. `source /etc/network_turbo` if the file exists; `git clone https://github.com/<fork>/<repo>.git
   /root/autodl-tmp/repo` and `git checkout yikai-supermimic` (the fork URL is taken by Claude from
   `git remote get-url yikai` when writing the block); `python3.12 -m venv /root/autodl-tmp/venv`;
   `pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0`; then
   `pip install -r` the lock file without its line starting `torch==` and without any line containing
   ` @ file://` (a path of the cluster); then `unset http_proxy https_proxy`.
3. `pip freeze | diff - scripts/p12r/cloud/requirements.lock > /root/p12r-freeze-diff.txt`; print the number
   of differing lines (reported, not a failure).
4. Pools: `PYTHONPATH=REPO python scripts/p12r/timing_probe.py --build-pools` with the output directory
   `/root/autodl-tmp/pools` (Claude copies the exact flags from `timing_probe.py` into the block); print
   `sha256sum` of `train.pt` and `score.pt`.

**`pull_cloud.sh HOST PORT REMOTE_OUT LOCAL_OUT [once]`** (on the PC, in WSL):
- `remote() { ssh -p "$PORT" -o ForwardAgent=no "root@$HOST" "$@"; }`; with `P12R_PULL_LOCAL=1` (tests only)
  `remote() { bash -c "$*"; }` and rsync reads `REMOTE_OUT` as a local path.
- One pass: `rsync -a --exclude resume.pt.tmp` from `REMOTE_OUT/` to `LOCAL_OUT/` (over
  `-e "ssh -p PORT -o ForwardAgent=no"`). If `LOCAL_OUT/MANIFEST.sha256` exists and
  `(cd LOCAL_OUT && sha256sum -c --quiet MANIFEST.sha256)` passes: write the manifest's sha256 into
  `REMOTE_OUT/PULLED` through `remote` and print `PULL verified, PULLED written`. If the check fails print
  `PULL manifest mismatch` (the next pass retries). Then, if `remote "pgrep -f '[d]reamnav.supermimic.runner'"`
  finds nothing (the bracket keeps the remote shell's own command line from matching), print `PULL WARNING: the machine is up and no training command is running (it is billing)`.
  If `remote true` fails print `PULL machine unreachable` and, when `PULLED` was written before, exit 0.
- Without `once`: repeat every 1800 seconds.

- [ ] **Step 1: red tests** (appended): `test_pull_local_writes_pulled` builds a fake `REMOTE_OUT` under
  `tmp_path` with `_tree`-like files plus a manifest written by `cloud_lib.py manifest`, runs
  `pull_cloud.sh x 0 REMOTE LOCAL once` with `P12R_PULL_LOCAL=1`, and asserts: `LOCAL/resume.pt.tmp` absent,
  `REMOTE/PULLED` holds the manifest's sha256, `cloud_lib.py pulled-ok REMOTE` exits 0, and the warning line
  is printed. `test_pull_mismatch_writes_nothing`: one remote file is changed after the manifest was written;
  `PULL manifest mismatch` is printed and `REMOTE/PULLED` does not exist. `test_bash_syntax`: `bash -n` on
  the three scripts exits 0. Claude writes these three tests as literal code in the block, in the style of
  T3's.
- [ ] **Step 2:** they fail (missing scripts). **Step 3 (delegate).** **Step 4:** all pass.
- [ ] **Step 5 (Claude):** review `setup_cloud.sh` line by line (no test runs it; live check 1 does).
  **Mutants** `pct4_mutants.sh`: `--exclude resume.pt.tmp` dropped; `PULLED` written before the
  `sha256sum -c`; `PULLED` filled with the sha256 of an empty string.
- [ ] **Step 6:** commit `Phase 12r cloud T4: setup and pull scripts`.

### T5: Gates, run-sheet, records (Claude)

- [ ] `bash -n` on the three scripts; `ruff check .` gives 323; `P12R_PYTEST -q` gives 1354 plus the new
  tests (11 + 10 + 3 = 24, so 1378); all four mutant scripts report every mutant red.
- [ ] `git diff --quiet 9d14f6d HEAD -- dreamnav/` passes.
- [ ] Write `docs/phases/12r-supermimic/cloud-runsheet.md` for the user, plain words, complete commands:
  account and payment; order one A100-PCIE-40GB pay-as-you-go instance with a Python 3.12 image; add the SSH
  key made for this machine; `setup_cloud.sh`; then the checks, each with what must be printed:
  - check 0 (13.9): `cloud_lib.py tick` then `hours` against the console's power-on time, within 2 minutes;
  - check 1 (13.2): pool hashes against the cluster's two (T0);
  - check 2: 300 iterations, seconds per iteration between log lines 100 and 290 at most 1.5, GPU memory
    sampled every 10 s at most 36 GB;
  - check 3: N = 2300, `kill -9` of the training process between iterations 1100 and 1900, one line in
    `restarts.txt`, `log.jsonl` with no missing and no repeated iteration;
  - check 4: one `pull_cloud.sh ... once`, `PULL verified`;
  - check 5: N = 2300 with a cap that the projection passes between iterations 300 and 900: `ckpt-001000`
    present, `ckpt-002000` absent, `cap-stop.txt`, then `--resume` under a raised cap reaches 2300; and a cap
    under the 600-second floor is refused;
  - check 6: after `PULLED` the instance is unreachable within 5 minutes; a stale `PULLED` does not trigger
    it; restart from the console.
  Then the two runs: seed 0 with `P12R_NEXT` naming seed 1, the pull loop on the PC, the comparison of 13.6
  at iteration 8000, and the copy of the saves to the cluster for the C flights.
- [ ] Record in `part2-results.md` ("### Rented machine: launcher gates"), update the continuation note,
  commit. Ask the user before any push to the fork (the machine clones the fork, so the push precedes T6).

### T6: Live checks and the two runs (Claude + user; only after the verdict of job 63788 allows the rental)

Not planned in detail here: the run-sheet of T5 is the procedure, the spec's 13.5 and 13.6 are the criteria,
and every check result is recorded in `part2-results.md` before the next one. A failed check stops the
rental and goes to the user.

---

## Self-review against section 13

| Spec item | Where |
|---|---|
| Commit rule, clean tree, `env.txt`, `hardware.txt`, one A100 of one size (13, 13.1) | T3 items 3, 4; T2 `check_hardware` |
| Lock file, torch from cu132, PYTHONPATH (13.1) | T0, T4 setup |
| No credential, https clone, PC-side pull (13.1, 13.4) | constraints 2, 4; T4 |
| Pools rebuilt and compared (13.2) | T4 setup step 4; run-sheet check 1. The tensor-by-tensor fallback is done by hand if the hashes differ: not scripted |
| Command equality, refusals (13.3) | T3 `test_command_equals_train_sbatch`, `test_refusals` |
| Crash restart, 8 at most, exit 0 never (13.3) | T1 `next_action`; T3 loop tests |
| Cap: ledger, hard stop, 600-second floor, projected stop (13.3, 13.9 item 2) | T1, T2 `tick`/`project`; T3 items 5 to 7; live checks 0 and 5 |
| Manifest last, `PULLED` sha256, shutdown, 60-minute wait (13.3, 13.9 item 1) | T2; T3 items 8, 9 |
| Pull every 30 minutes, idle warning (13.4) | T4 |
| Checks before a long run (13.5, 13.9) | T5 run-sheet, T6 |
| Reading of the runs (13.6) | not in this plan: it needs no new code beyond `select_part2.py`; T6 records it |
| Gates (13.7) | T5 |

Resolved while planning (each is a choice the spec leaves open; the user sees them with this plan):
1. `ppo` is refused outright on the rented machine (the spec allows only the two S-mlp runs there).
2. The projected stop ends the run with SIGTERM right after the save's `resume.pt` appears; the launcher,
   not the exit code, marks it as a cap stop.
3. The fall-back ledger of 13.9 item 2 (count only the launcher's own minutes) is not coded. If check 0
   fails, the plan stops and the fall-back is planned then.
4. Test-only settings exist (`P12R_TEST_NO_PREFLIGHT`, `P12R_TICK_S`, `P12R_PULLED_WAIT_S`,
   `P12R_PULL_LOCAL`); the launcher refuses them unless OUT is under `/tmp/`.
5. A run that is resumed on a different card is refused by the `hardware.txt` comparison; there is no
   override setting. An approved move is made by the user deleting `hardware.txt`, and Claude labels the run.

Rev 2 (2026-12-07, Claude's line-by-line reading of the tests before any block is written; no behaviour of
section 13 changed):
1. Test counts corrected (T1 five, T1+T2 eleven; total 1378).
2. `check_hardware` gains a case with a non-A100 name and an A100-sized memory; without it the "A100 in the
   name" mutant survived.
3. Only `wall-limit` and `project` read the money settings (the tests already required it; the text did not
   say it).
4. `--print-command` passes the literal word `WALL` (rev 1 named an undefined `CAP_SECONDS`).
5. `mkdir -p OUT` after the refusals; the samples file sits next to the ledger (rev 1 fixed it under `/root`,
   which the tests cannot write).
6. The minute loop is stopped before the manifest and before the `exec` of the next run (rev 1 left it
   running across the `exec`, for ever); the wait for `PULLED` ticks the ledger itself.
7. The fake python plays a scenario only for `-m dreamnav.supermimic.runner` (rev 1 also caught
   `-m pip freeze` of `env.txt`).
8. New test `test_cap_pending_sigterm_after_save`: the projected stop waits for the next save, ends the
   training process itself, and is marked as a cap stop. Rev 1 left this path to the paid live check 5.
9. The idle check of `pull_cloud.sh` uses a pattern that cannot match its own remote shell.

AutoDL image chosen by the user (2026-12-07): PyTorch 2.12.1 / Python 3.12 (ubuntu22.04) / CUDA 13.0. The
image's own torch is not used: `setup_cloud.sh` builds a venv with torch 2.15.0 cu132, whose wheel carries its
own CUDA libraries; live check 2 is where the host driver is shown to accept it.
