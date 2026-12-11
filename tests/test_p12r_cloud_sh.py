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


def _sbatch_tokens(variant, arm):
    lines = (ROOT / "scripts/p12r/hpc/train.sbatch").read_text(encoding="utf-8").splitlines()
    text = (lines[86].rstrip().rstrip("\\") + " " + lines[87]).strip()       # lines 87 and 88
    assert text.startswith("py -m dreamnav.supermimic.runner"), text
    flags = re.search(r'^\s*nosucc\) FLAGS="([^"]*)"', "\n".join(lines), re.MULTILINE).group(1)
    env = {"ARM": arm, "SEED": "0", "N": "75000", "OUT": "o", "POOLS": "p", "WALL": "1",
           "FLAGS": flags if variant == "nosucc" else ""}
    return shlex.split(re.sub(r"\$(\w+)", lambda m: env[m.group(1)], text[len("py "):]))


@pytest.mark.parametrize("arm", ["mlp", "gru"])
@pytest.mark.parametrize("variant", ["", "nosucc"])
def test_command_equals_train_sbatch(variant, arm):
    r = subprocess.run(["bash", SH, "--print-command", arm, "0", "75000", "/x/out", variant],
                       capture_output=True, text=True, check=False, env={**os.environ, "P12R_PY": "python3"})
    assert r.returncode == 0, r.stdout + r.stderr
    mine = shlex.split(r.stdout.strip())
    assert mine[0] == "python"
    assert _mask(mine[1:]) == _mask(_sbatch_tokens(variant, arm))
    assert mine[mine.index("--arm") + 1] == arm
    assert ("--no-success-term" in mine) == (variant == "nosucc") and "--compile" in mine


def test_refusals(tmp_path):
    env = {**os.environ, "P12R_PY": "python3"}
    for args in (["mlp", "0", "10", str(tmp_path), "bogus"], ["ppo", "0", "10", str(tmp_path)]):
        r = subprocess.run(["bash", SH, *args], capture_output=True, text=True, check=False, env=env)
        assert r.returncode == 2 and "CLOUD refused" in r.stdout
    r = subprocess.run(["bash", SH, "mlp", "0", "10", "/tmp/p12r-x"], capture_output=True, text=True, check=False,
                       env=env)
    assert r.returncode == 2 and "P12R_RATE" in r.stdout                     # no rate, no cap
    r = subprocess.run(["bash", SH, "mlp", "0", "10", str(ROOT / "nope")], capture_output=True, text=True, check=False,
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
    r = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env, timeout=120)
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
    r, _out = _launch("0 3000\n", extra={"P12R_NEXT": f"mlp 1 3000 {nxt} nosucc", "P12R_NO_POWEROFF": "1"})
    assert r.returncode == 0 and (nxt / "MANIFEST.sha256").exists() and "--seed 1" in (nxt / "argv.txt").read_text()
    shutil.rmtree(nxt)
    nxt.mkdir()
    (nxt / "scenario").write_text("0 3000\n")
    r, _out = _launch("0 1001\n", extra={"P12R_NEXT": f"mlp 1 3000 {nxt} nosucc", "P12R_NO_POWEROFF": "1"})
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




PULL = str(ROOT / "scripts/p12r/cloud/pull_cloud.sh")
LIB = str(ROOT / "scripts/p12r/cloud/cloud_lib.py")
WARN = "PULL WARNING: the machine is up and no training command is running (it is billing)"


def _remote(tmp_path):
    remote = tmp_path / "remote"
    (remote / "ckpt-000000").mkdir(parents=True)
    (remote / "ckpt-000000" / "actor.pt").write_bytes(b"A")
    (remote / "log.jsonl").write_bytes(b'{"iteration": 0}\n')
    (remote / "resume.pt").write_bytes(b"R")
    (remote / "resume.pt.tmp").write_bytes(b"half written")
    subprocess.run(["python3", LIB, "manifest", str(remote)], check=True, capture_output=True)
    return remote


def _pull(remote, local):
    return subprocess.run(["bash", PULL, "x", "0", str(remote), str(local), "once"], capture_output=True, text=True,
                          check=False, env={**os.environ, "P12R_PULL_LOCAL": "1"}, timeout=60)


def test_pull_local_writes_pulled(tmp_path):
    remote, local = _remote(tmp_path), tmp_path / "local"
    r = _pull(remote, local)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PULL verified, PULLED written" in r.stdout and WARN in r.stdout
    assert (local / "ckpt-000000" / "actor.pt").read_bytes() == b"A" and (local / "resume.pt").read_bytes() == b"R"
    assert not (local / "resume.pt.tmp").exists()
    good = hashlib.sha256((remote / "MANIFEST.sha256").read_bytes()).hexdigest()
    assert (remote / "PULLED").read_text().strip() == good
    assert subprocess.run(["python3", LIB, "pulled-ok", str(remote)], check=False).returncode == 0


def test_pull_mismatch_writes_nothing(tmp_path):
    remote = _remote(tmp_path)
    (remote / "log.jsonl").write_bytes(b'{"iteration": 0}\n{"iteration": 10}\n')     # changed after the manifest
    r = _pull(remote, tmp_path / "local")
    assert r.returncode == 1 and "PULL manifest mismatch" in r.stdout and "PULL verified" not in r.stdout
    assert not (remote / "PULLED").exists()


def test_bash_syntax():
    for name in ("train_cloud.sh", "setup_cloud.sh", "pull_cloud.sh"):
        r = subprocess.run(["bash", "-n", str(ROOT / "scripts/p12r/cloud" / name)], check=False)
        assert r.returncode == 0, name


_FAKE_SMI = """#!/bin/bash
echo "$*" >> "$FAKE_SMI_LOG"
IDX="0 1 2"
while [ $# -gt 0 ]; do
  if [ "$1" = "-i" ]; then IDX=${2//,/ }; shift; fi
  shift
done
for K in $IDX; do echo "NVIDIA A100-PCIE-40GB, 40960"; done
"""


def _preflight(tmp_path, visible):
    """Run the real pre-flight on a fake three-card machine; it stops at the missing pools."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    (fake_bin / "nvidia-smi").write_text(_FAKE_SMI)
    for name in ("git", "gcc", "rsync"):
        (fake_bin / name).write_text("#!/bin/bash\nexit 0\n")
    for f in fake_bin.iterdir():
        f.chmod(0o755)
    out = tmp_path / f"out-{visible}"
    log = tmp_path / f"smi-{visible}.log"
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES" and not k.startswith("P12R_")}
    env.update({"PATH": f"{fake_bin}:{env['PATH']}", "TMUX": "x", "P12R_PY": "python3", "P12R_RATE": "1",
                "P12R_CAP": "100000", "P12R_GPU_GB": "40", "P12R_LEDGER": str(tmp_path / "ledger.txt"),
                "P12R_POOLS": str(tmp_path / "nopools"), "P12R_NO_POWEROFF": "1", "FAKE_SMI_LOG": str(log)})
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    r = subprocess.run(["bash", SH, "gru", "0", "10", str(out), "nosucc"], capture_output=True, text=True,
                       check=False, env=env)
    return r, out / "hardware.txt", log.read_text()


def test_preflight_hardware_checks_only_the_visible_card(tmp_path):
    r, hw, log = _preflight(tmp_path, "1")
    assert log.split()[:2] == ["-i", "1"]
    assert hw.read_text() == "NVIDIA A100-PCIE-40GB | 40960 MiB\n"
    assert r.returncode == 2 and "refused: hardware" not in r.stdout       # stops later, at disk or pools


def test_preflight_hardware_refuses_more_than_one_card(tmp_path):
    for visible in (None, "0,1"):
        r, hw, log = _preflight(tmp_path, visible)
        assert r.returncode == 2 and "CLOUD refused: hardware" in r.stdout
        assert not hw.exists()
        assert ("-i" in log.split()) == (visible is not None)
