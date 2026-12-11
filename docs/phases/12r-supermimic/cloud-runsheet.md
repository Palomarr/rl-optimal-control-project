# Phase 12r: run sheet for the rented A100 (spec section 13)

Written 2026-12-07, before any machine was rented. It covers the setup, the seven checks (0 to 6) and the two
long runs. Lines marked **machine** are typed in an SSH terminal on the rented machine; lines marked **PC**
are typed in a WSL terminal on the PC.

Rules for the whole sheet:

- **Do not rent anything yet.** Two things must be true first: (1) the reading of the cluster diagnostic
  (job 63788) exists and its verdict is "parking removed"; (2) the branch `yikai-supermimic` with the launcher
  is on the fork (the machine clones the fork).
- Go check by check. Paste each "must print" output to Claude before the next check. A failed check stops
  the rental: shut the machine down in the console and tell Claude.
- The machine bills by the second from power-on to shutdown, also while nothing runs. Do not leave it idle.
- Only pay-as-you-go (`按量计费`). The prepaid modes bill while the machine is off, and the launcher's cost
  count does not cover that.
- Nothing of yours goes onto the machine: no NYU login, no GitHub token, no private key.
- The time estimates are Claude's, from the cluster's speed (about 1.2 s per iteration). They are not
  measurements on this machine.

## Before renting (PC)

Make an SSH key for this machine only:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/p12r_autodl -C p12r-autodl
```

An empty passphrase lets the 30-minute copy loop run unattended. The key is deleted when the rental ends.

## Order the machine (AutoDL console)

1. Register and top up no more than the cap (the balance is not a hard stop, so a small balance is a second
   line of defence).
2. Order one instance: GPU `A100-PCIE-40GB`, one card, pay-as-you-go, an image with **Python 3.12**. Note the
   hourly rate shown on the order screen: it is `RATE` below.
3. Add the public key (`cat ~/.ssh/p12r_autodl.pub` on the PC) as the login key in the console. The console
   key reaches only instances created or restarted after it was added (AutoDL docs, SSH page), and a restart
   gives up the card. If the instance was already running, do not restart it; copy the key in once with the
   console's password instead: `ssh-copy-id -i ~/.ssh/p12r_autodl.pub -p PORT root@<host from the console>`.
4. The console shows the SSH host and port. Put the host into `~/.ssh/config` on the PC:

```
Host p12r
  HostName <host from the console>
  User root
  IdentityFile ~/.ssh/p12r_autodl
  IdentitiesOnly yes
  ForwardAgent no
```

Below, `PORT` is the port from the console. Log in with `ssh -p PORT root@p12r`.

## Setup (about 20 minutes)

**PC**, from the repository folder:

```bash
scp -P PORT scripts/p12r/cloud/setup_cloud.sh root@p12r:/root/
```

**machine:**

```bash
bash /root/setup_cloud.sh
```

Must print, in this order: `SETUP tools ok`, `SETUP repo ok`, `SETUP venv ok`, a line `SETUP freeze: N
differing lines ...`, two `sha256sum` lines, `SETUP pools ok`. The script can be run again after a failure.
If the fork gets a new commit later, update with `git -C /root/autodl-tmp/repo pull`.

Then write the settings file (replace the two numbers; `CAP` is 86.25 times `RATE` unless you choose another
figure, both in yuan):

```bash
cat > /root/p12r-env.sh <<'EOF'
export P12R_PY=/root/autodl-tmp/venv/bin/python
export P12R_GPU_GB=40
export P12R_RATE=3.45
export P12R_CAP=297.56
export P12R_POWEROFF_KEEPS_DISK=1
L=/root/autodl-tmp/repo/scripts/p12r/cloud
RUNS=/root/autodl-tmp/runs
EOF
```

Every new terminal on the machine starts with `source /root/p12r-env.sh`. Every launcher line runs inside
`tmux` (`tmux new -s p12r`; a second window is `Ctrl-b c`; leave with `Ctrl-b d`; come back with
`tmux attach -t p12r`). The launcher refuses to start outside `tmux`.

## Check 0: the launcher's clock against the console

**machine:**

```bash
$P12R_PY $L/cloud_lib.py tick /root/p12r-ledger.txt && TZ=Asia/Shanghai date -d @$(tail -1 /root/p12r-ledger.txt | cut -d' ' -f1) && $P12R_PY $L/cloud_lib.py hours /root/p12r-ledger.txt
```

Prints a time and a number of hours. The time must be within 2 minutes of the power-on time the console
shows (Beijing time). If it is not, stop: the fall-back cost count is not written yet.

## Check 1: the pool files

The two `sha256sum` lines of the setup must be:

```
0b5c560abc19720159538bf3e6f34aa9059b4da04cd1e135c7440afefae2ca37  /root/autodl-tmp/pools/train.pt
5982a22b3c2d5d2727b72cfcb907f50a0f624b5140b8c27cc595b0e759230270  /root/autodl-tmp/pools/score.pt
```

If either differs, no run starts; tell Claude (the cluster's two files are then brought over and compared).

## Check 2: speed and GPU memory (about 10 minutes)

**machine**, inside `tmux`:

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > /root/chk2-mem.txt &
P12R_NO_POWEROFF=1 bash $L/train_cloud.sh mlp 0 300 $RUNS/chk2 nosucc; echo exit=$?; kill %1
$P12R_PY -c "import json;d={json.loads(l)['iteration']:json.loads(l)['wall_s'] for l in open('$RUNS/chk2/log.jsonl')};print('seconds per iteration', (d[290]-d[100])/190)"
sort -n /root/chk2-mem.txt | tail -1
```

Must print `CLOUD done: stop the machine by hand` and `exit=0`; seconds per iteration at most 1.5 (cluster:
about 1.2); the last number at most 36864 (MiB; the cluster's peak was about 25.7 GB). Above either limit:
stop and decide with Claude.

## Check 3: kill and restart (about 60 minutes)

**machine**, inside `tmux`:

```bash
P12R_NO_POWEROFF=1 bash $L/train_cloud.sh mlp 0 2300 $RUNS/chk3 nosucc; echo exit=$?
```

In a second `tmux` window (`source /root/p12r-env.sh` first), watch the iteration:

```bash
tail -1 $RUNS/chk3/log.jsonl | cut -c1-30
```

When it shows an iteration between 1100 and 1900 (about 25 to 40 minutes in), kill the training process once:

```bash
pkill -9 -f dreamnav.supermimic.runner
```

The launcher must start it again by itself. When the first window prints `CLOUD done: stop the machine by
hand` and `exit=0`:

```bash
wc -l < $RUNS/chk3/restarts.txt
$P12R_PY -c "import json;it=[json.loads(l)['iteration'] for l in open('$RUNS/chk3/log.jsonl')];print(len(it), it==list(range(0,2300,10)))"
```

Must print `1` and `230 True` (one restart; no missing and no repeated log line).

## Check 4: one copy to the PC

**PC**, from the repository folder:

```bash
bash scripts/p12r/cloud/pull_cloud.sh p12r PORT /root/autodl-tmp/runs/chk3 ~/p12r-cloud/chk3 once; echo exit=$?
```

Must print `PULL verified, PULLED written` and `exit=0`. It also prints the `PULL WARNING` line, which is
correct here: nothing is training at that moment.

## Check 5: the cap stops a run (about 25 minutes, then about 30 more)

The launcher's projection counts the run named in `P12R_NEXT` too. This check names a second run that is
never meant to start, so that the projection passes a cap set 2 hours above the cost so far.

**machine**, inside `tmux`:

```bash
$P12R_PY $L/cloud_lib.py tick /root/p12r-ledger.txt; H=$($P12R_PY $L/cloud_lib.py hours /root/p12r-ledger.txt)
CAP5=$($P12R_PY -c "print(round($P12R_RATE*($H+2.0),2))"); echo "hours=$H cap5=$CAP5"
P12R_NO_POWEROFF=1 P12R_CAP=$CAP5 P12R_NEXT="mlp 1 5000 $RUNS/chk5-never nosucc" bash $L/train_cloud.sh mlp 0 2300 $RUNS/chk5 nosucc; echo exit=$?
```

After 10 or 20 minutes it prints a line `CLOUD speed=... over=1`; it then waits for the save of iteration
1000 and stops. Must print `exit=4`. Then:

```bash
ls $RUNS/chk5 | grep -E "ckpt|cap-stop"; cat $RUNS/chk5/cap-stop.txt; ls -d $RUNS/chk5-never
```

Must show `cap-stop.txt`, `ckpt-000000`, `ckpt-001000`, no `ckpt-002000`, and `No such file or directory`
for `chk5-never`.

Second part, a cap that pays for less than the reserve of 75 minutes plus 10 minutes: nothing may start.

```bash
$P12R_PY $L/cloud_lib.py tick /root/p12r-ledger.txt; H=$($P12R_PY $L/cloud_lib.py hours /root/p12r-ledger.txt)
P12R_NO_POWEROFF=1 P12R_CAP=$($P12R_PY -c "print(round($P12R_RATE*($H+1.0),2))") bash $L/train_cloud.sh mlp 0 2300 $RUNS/chk5b nosucc; echo exit=$?; ls $RUNS/chk5b
```

Must print `exit=4` within about a minute, and the listing must hold `cap-stop.txt` and no `ckpt-` folder.

Third part, the stopped run continues under the real cap. This line has no `P12R_NO_POWEROFF`: it is also
the start of check 6, and **the machine will shut itself down at the end of check 6**.

```bash
bash $L/train_cloud.sh mlp 0 2300 $RUNS/chk5 nosucc
```

It continues from iteration 1000. After about 30 minutes it prints nothing more and waits. It is waiting when
this prints a file name:

```bash
ls $RUNS/chk5/MANIFEST.sha256 && ls $RUNS/chk5 | grep -c ckpt
```

Must print the file name and `4` (saves 0, 1000, 2000 and the last one).

## Check 6: power-off (last check)

1. **machine**, second window, while the launcher waits: give it the confirmation file of another run.

```bash
cp $RUNS/chk3/PULLED $RUNS/chk5/PULLED; sleep 180; ls $RUNS/chk5/shutdown.txt
```

   Must print `No such file or directory`, and the machine must still be up: a confirmation that belongs to
   another run does not shut it down.
2. **PC:**

```bash
bash scripts/p12r/cloud/pull_cloud.sh p12r PORT /root/autodl-tmp/runs/chk5 ~/p12r-cloud/chk5 once; echo exit=$?
```

   Must print `PULL verified, PULLED written` and `exit=0`.
3. **PC**, 5 minutes later:

```bash
ssh -p PORT -o ConnectTimeout=20 root@p12r true; echo exit=$?
```

   Must fail (`exit=255`), and the console must show the instance as shut down, no longer billing.
4. Start the instance again in the console (it may have to wait for a free card). Log in, then **machine:**

```bash
source /root/p12r-env.sh; cat $RUNS/chk5/shutdown.txt; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

   Must print a line ending `power-off: PULLED confirmed` and an A100 with about 40 GB. Repeat the line of
   check 0: the time must again match the console's new power-on time.

## The two runs (about 27 hours each, one after the other)

**machine**, inside `tmux`:

```bash
source /root/p12r-env.sh
P12R_NEXT="mlp 1 75000 $RUNS/rent-mlp-s1-nosucc nosucc" bash $L/train_cloud.sh mlp 0 75000 $RUNS/rent-mlp-s0-nosucc nosucc
```

Leave with `Ctrl-b d`. Seed 1 starts by itself only when seed 0 has finished all 75000 iterations. Every 10
minutes the launcher prints a line `CLOUD speed=... cost=... projected=... cap=... over=0`. If the projection
passes the cap, it stops after the next save and writes `cap-stop.txt`.

**PC**, two WSL terminals that stay open (the PC must not go to sleep for the whole time):

```bash
bash scripts/p12r/cloud/pull_cloud.sh p12r PORT /root/autodl-tmp/runs/rent-mlp-s0-nosucc ~/p12r-cloud/rent-mlp-s0-nosucc
```

```bash
bash scripts/p12r/cloud/pull_cloud.sh p12r PORT /root/autodl-tmp/runs/rent-mlp-s1-nosucc ~/p12r-cloud/rent-mlp-s1-nosucc
```

Each copies every 30 minutes. The second prints `PULL rsync failed` until seed 1 has started; that is
expected. A `PULL WARNING` line while a run should be training is not expected: look at the machine at once,
because it is billing without working. A line `PULL manifest mismatch` repeats the copy at the next pass.

- **About 3 hours in** (seed 0 past iteration 8000, and one copy made after that): tell Claude. Claude makes
  the comparison with the cluster diagnostic (spec 13.6) and shows it to you. The run goes on unless you stop it.
- **At the end:** when seed 1 has finished, its copy loop prints `PULL verified, PULLED written`, the machine
  shuts itself down, and both loops print `PULL machine unreachable` and end. Check in the console that the
  instance is shut down.
- If the machine is restarted for any reason, no launcher is running any more: log in and type the launcher
  line again (it continues from the last save), or shut the machine down.

## After the runs

1. Tell Claude. Claude checks the local copies in `~/p12r-cloud/` (manifests, `restarts.txt`, `cap-stop.txt`,
   `env.txt`, `hardware.txt`) and records them.
2. The saves go to the cluster for the flights on the C courses (spec 13.6). **PC:**

```bash
cd ~/p12r-cloud && tar -czf p12r-rent.tgz --exclude='resume*.pt' rent-mlp-s0-nosucc rent-mlp-s1-nosucc && ls -la p12r-rent.tgz && sha256sum p12r-rent.tgz
```

   Upload the file with the Jupyter file browser, then on the cluster:
   `tar -C /scratch/$USER/p12r/runs -xzf p12r-rent.tgz`. Claude then gives the flight lines (the same tool as
   step 4 of the cluster run sheet).
3. When Claude has confirmed the local copies, release the instance in the console and delete the key
   (`rm ~/.ssh/p12r_autodl ~/.ssh/p12r_autodl.pub`, and the `Host p12r` block). A shut-down instance is
   released by AutoDL after 15 days in any case.

## Replication: three GRU runs

Written 2026-12-10 for spec section 15. Three machines, one run each, at the same time: `gru` with the
`nosucc` variant, seed 0 on machine 1, seed 1 on machine 2, seed 2 on machine 3. The run names are fixed by
the flight tool: `rent-gru-s0-nosucc`, `rent-gru-s1-nosucc`, `rent-gru-s2-nosucc`.

Before the first line: the freeze commit of spec 15.11 is pushed and Claude has named it. Each machine is
set up at that commit.

On each machine: "Order the machine", "Setup", check 0 and check 1 exactly as above. Then check 2 for `gru`
(**machine**, inside `tmux`):

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > /root/chk2-mem.txt &
P12R_NO_POWEROFF=1 bash $L/train_cloud.sh gru 0 300 $RUNS/chk2-gru nosucc; echo exit=$?; kill %1
$P12R_PY -c "import json;d={json.loads(l)['iteration']:json.loads(l)['wall_s'] for l in open('$RUNS/chk2-gru/log.jsonl')};print('seconds per iteration', (d[290]-d[100])/190)"
sort -n /root/chk2-mem.txt | tail -1
```

Must print `CLOUD done: stop the machine by hand` and `exit=0`; seconds per iteration at most 1.7; the last
number at most 36864 (MiB). Above either limit: stop and decide with Claude. Check 2 always uses seed 0, on
every machine; it writes to `$RUNS/chk2-gru`, not to the run's folder.

Then the run (**machine**, inside `tmux`; SEED is 0, 1 or 2, the machine's own seed, typed twice):

```bash
source /root/p12r-env.sh
bash $L/train_cloud.sh gru SEED 75000 $RUNS/rent-gru-sSEED-nosucc nosucc
```

**PC**, one WSL terminal per machine that stays open (PORT is that machine's port):

```bash
bash scripts/p12r/cloud/pull_cloud.sh p12r PORT /root/autodl-tmp/runs/rent-gru-sSEED-nosucc ~/p12r-cloud/rent-gru-sSEED-nosucc
```

The launcher lines, the copy lines and "After the runs" read as for the two `mlp` runs above. There is no
`P12R_NEXT`: each machine shuts itself down when its one run has finished.

- Cut-off (spec 15.10): a run that has not reached `ckpt-074999` by 2026-12-16 00:00 EST is recorded as not
  finished (`late`, unless a node, provider or queue failure is recorded) and is not flown.
- A provider failure (machine lost, not restartable): tell Claude. The run is recorded as `provider`.

Not tried before this section was written: `gru` on a rented machine (the two earlier rented runs were
`mlp`); three machines at the same time; the 1.7 s/it limit against a real `gru` run on this hardware.
Tried locally: the launcher's command for `gru` equals the cluster's `train.sbatch` command
(`tests/test_p12r_cloud_sh.py`).

## Replication on one machine with three cards (addendum, 2026-12-10)

Written after the freeze. No third machine was free, so the three runs go on one instance with three
A100-PCIE-40GB cards (host 002), one run per card, at the same time: seed K on card K. This replaces "three
machines" in the section above; everything not named here reads as above. The launcher gained one change
for this: its hardware check asks `nvidia-smi` only about the card in `CUDA_VISIBLE_DEVICES`. Without that
variable, or with two cards in it, it still refuses a machine with more than one card.

Set the instance to three cards in the console, start it, and bring the repository to the commit Claude
names (**machine**):

```bash
source /root/p12r-env.sh
git -C /root/autodl-tmp/repo fetch --all && git -C /root/autodl-tmp/repo checkout yikai-nosucc-replication && git -C /root/autodl-tmp/repo pull
git -C /root/autodl-tmp/repo log --oneline -1; git -C /root/autodl-tmp/repo status --porcelain
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
cat /root/p12r-env.sh; $P12R_PY $L/cloud_lib.py hours /root/p12r-ledger.txt
```

Must show the named commit, no line from `status`, and three A100 rows with indexes 0, 1, 2. The last line
shows the settings and the hours the ledger already holds from earlier runs on this machine: with a real
cap (not 99999) those hours count against it, so decide the cap with Claude before going on. `P12R_RATE`
stays the price of one card per hour; the machine costs three times that.

Check 0 and check 1 as above, once. Then check 2 on all three cards at the same time (**machine**, inside
`tmux`, about 10 minutes):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
P=; for K in 0 1 2; do nvidia-smi -i $K --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > /root/chk2-mem-$K.txt & ( CUDA_VISIBLE_DEVICES=$K P12R_NO_POWEROFF=1 bash $L/train_cloud.sh gru 0 300 $RUNS/chk2-gru-c$K nosucc; echo exit=$? ) > /root/chk2-out-$K.txt 2>&1 & P="$P $!"; done; wait $P; kill $(jobs -p)
for K in 0 1 2; do tail -2 /root/chk2-out-$K.txt; cat $RUNS/chk2-gru-c$K/hardware.txt; $P12R_PY -c "import json;d={json.loads(l)['iteration']:json.loads(l)['wall_s'] for l in open('$RUNS/chk2-gru-c$K/log.jsonl')};print('seconds per iteration', (d[290]-d[100])/190)"; sort -n /root/chk2-mem-$K.txt | tail -1; done
```

For each card: `CLOUD done: stop the machine by hand`, `exit=0`, one hardware line, seconds per iteration
at most 1.7, the last number at most 36864 (MiB). Above either limit on any card: stop and decide with
Claude.

Then the runs: three `tmux` windows, one per card (K is 0, 1 or 2, typed three times in the last line):

```bash
source /root/p12r-env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=K P12R_NO_POWEROFF=1 bash $L/train_cloud.sh gru K 75000 $RUNS/rent-gru-sK-nosucc nosucc
```

After a reboot or a stopped window, the same three lines continue that run.

**PC**, three WSL terminals that stay open, the same PORT in each:

```bash
bash scripts/p12r/cloud/pull_cloud.sh p12r PORT /root/autodl-tmp/runs/rent-gru-sK-nosucc ~/p12r-cloud/rent-gru-sK-nosucc
```

Power-off: no run shuts the machine down. A fourth `tmux` window waits until all three folders are
confirmed copied to the PC, then shuts down (**machine**):

```bash
source /root/p12r-env.sh
allpulled() { for S in 0 1 2; do $P12R_PY $L/cloud_lib.py pulled-ok $RUNS/rent-gru-s$S-nosucc || return 1; done; }
until allpulled; do sleep 60; done; date -Is > /root/p12r-all-pulled.txt; /usr/bin/shutdown
```

The machine stays on, and billed, until all three copies are confirmed: if one PC terminal is closed or a
launcher is killed before it writes its manifest, this window waits for ever. Look at it once a day.

Not tried before this addendum was written: three launchers on one machine; the speed of three `gru` runs
side by side; the power-off line. Tried locally: the hardware check on a stand-in three-card `nvidia-smi`
(`tests/test_p12r_cloud_sh.py`, the two `test_preflight_hardware_*` tests).

## What was and was not tried before this sheet was written

- Tried locally: the launcher's loop, restart rule, cap stop, manifest and power-off wait, with a stand-in for
  the training command (24 tests, each guarded by a planted defect); `pull_cloud.sh` between two local
  folders.
- Not tried: `setup_cloud.sh` (no test runs it); `pull_cloud.sh` over SSH; the launcher with the real
  training command; the projection that trips the cap (check 5 is its first real run); anything on AutoDL.
  The AutoDL facts come from its help pages, not from use. Whether the Python 3.12 image provides the command
  `python3.12`, and how fast `download.pytorch.org` is from the machine, are not known.
- Check 5's use of `P12R_NEXT` is Claude's recipe, worked out from the launcher's arithmetic: without a
  second run in the projection, a 2300-iteration run can never be projected past a cap that still allows the
  start (the start needs the cap to pay for 85 more minutes; the whole run takes about 50).
