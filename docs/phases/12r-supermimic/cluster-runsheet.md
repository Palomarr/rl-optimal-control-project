# Phase 12r Part 2: cluster run sheet for T16 checks, selection and the final test

Written 2026-12-06 while the 9 runs (jobs 59879–59887) are in flight. Every line is typed in a Jupyter-app
terminal, from the repository folder on the cluster (the folder the 9 `sbatch` lines were submitted from).
Each job writes `p12r-gpu-<job>.out` or `p12r-fly-<job>.out` into that folder.

Rules for the whole sheet:

- Go step by step. Do not start a step before the "must print" line of the step before it was seen.
- `fly_cpu.sbatch` jobs cost no GPU-hours. `gpu.sbatch` jobs do; their default limit is 30 minutes.
- Every tool continues where it stopped. If a job is killed or times out, submit the same line again.
- The final-test courses 1430000–1430149 are flown once. Never pass `--courses` in steps 6 and 7, and never
  delete `FINAL.json`.
- The time estimates are Claude's estimates from short local trials, not measurements on the cluster.

Shell variables used below (type these two lines first in every new terminal):

```bash
R=/scratch/$USER/p12r/runs
W=/scratch/$USER/p12r
```

## Step A (can be done now, while the runs train): put the P-sim files on the cluster

The P-sim saves of phase 12 and their scores on C are not in git, so the cluster does not have them. The
final test flies the three P-sim final saves, and the report tool reads the P-sim curves.

1. Upload the local file `runs/phase12r/upload/p12r-psim.tgz` (5.3 MB, 243 entries) with the Jupyter file
   browser, then move it to `/scratch/$USER/p12r/`.
2. Check and unpack:

```bash
sha256sum $W/p12r-psim.tgz
tar -C $W -xzf $W/p12r-psim.tgz && ls $W/psim/train $W/psim/c
```

   Must print the sum `fe2e7077b8df5ad1bb043636b28e2cb733b5cf0a60abcbbf64e6f4ec902fd28e`, and `psim-s0
   psim-s1 psim-s2` twice.
3. Check that the cluster's Python can load the three saves (CPU job, about 2 minutes, works on the commit
   the cluster has now, no `git pull`):

```bash
sbatch --time=00:10:00 scripts/p12r/hpc/fly_cpu.sbatch -c 'import os; from dreamnav.gpusim.reference import ppo_policy_fn; [ppo_policy_fn(os.path.expandvars("/scratch/$USER/p12r/psim/train/psim-s%d/ckpt-final" % s)) for s in (0, 1, 2)]; print("PSIM load ok")'
```

   Must print `PSIM load ok` and `FLY exit=0`. If it does not, send Claude the last 20 lines of the output
   file; the final test cannot start until this works.

## Step 0: after the runs end (plan T16 checks)

The P-gpu runs end first (about 14 to 14.6 h after the start), the S runs about 28 to 30 h after the start.

```bash
sacct -X -j 59879,59880,59881,59882,59883,59884,59885,59886,59887 --format=JobID,JobName,State,Elapsed
for a in mlp gru; do for s in 0 1 2; do d=$R/$a-s$s; echo "$a-s$s saves=$(ls -d $d/ckpt-* | wc -l) snaps=$(ls -d $d/snap-* | wc -l) bad=$(grep -cE 'NaN|Infinity' $d/log.jsonl) last=$(ls -d $d/ckpt-* | tail -n 1 | xargs basename)"; done; done
for s in 0 1 2; do d=$R/ppo-s$s; echo "ppo-s$s saves=$(ls -d $d/ckpt-* | wc -l) last=$(ls -d $d/ckpt-* | tail -n 1 | xargs basename)"; done
grep -ciE 'error|traceback|killed|oom' p12r-train-598{79,80,81,82,83,84,85,86,87}.out
```

Expected: all nine `COMPLETED`; each S run `saves=76 snaps=18 bad=0 last=ckpt-074999`; each P-gpu run
`saves=76` and a last save of at least `ckpt-000307200000`; every count of the last line 0.

A run that crashed or diverged is reported as it is. It is not run again with another seed. Send Claude the
output of these four lines before going on.

## Step 1: get the tools onto the cluster

Only after all nine jobs have ended:

```bash
git pull && git log --oneline -1
```

Must print commit `14c7f40` or a later one, and `ls scripts/p12r/final_fly.py` must find the file. The pull
must be a fast-forward; if git reports local changes or a conflict, stop and send Claude the message.

## Step 2: the known-good check of the snapshot scorer (GPU, a few minutes)

```bash
sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/score_snaps.py --run $R/mlp-s0 --score-pool /scratch/$USER/p12r-pools/score.pt --verify 2
```

Must print `VERIFY 2/2 identical` and `GPU exit=0`. This scores two saves of the run again and compares them
with the scores the run wrote; it writes nothing. If it prints anything else, stop: the scorer does not
reproduce the run's scoring, and step 3 must not run.

## Step 3: score the early snapshots of the six S runs (GPU, six jobs, may run at the same time)

```bash
for a in mlp gru; do for s in 0 1 2; do sbatch --time=00:45:00 scripts/p12r/hpc/gpu.sbatch scripts/p12r/score_snaps.py --run $R/$a-s$s --score-pool /scratch/$USER/p12r-pools/score.pt; done; done
```

Each job must print `SNAPS scored 18` and `GPU exit=0`. A job that is submitted again after a timeout prints
the number it scored in that job; then check `ls $R/mlp-s0/snap-*/score.json | wc -l` (18 for every run).
Cost: at most 4.5 GPU-h if all six ran to their limit; expected far less.

## Step 4: selection flights on C (CPU, six jobs, may run at the same time, and at the same time as step 3)

```bash
mkdir -p $W/select
for a in mlp gru; do for s in 0 1 2; do sbatch --time=02:00:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/select_part2.py --run $R/$a-s$s --out $W/select/$a-s$s.json; done; done
```

Each job flies 20 saves of its run (every 4th of the 76, plus the final one) on the 50 courses of C. Each
must end with a line `SELECT picks final=ckpt-074999 best_on_c=… median_of_last3=…` and `FLY exit=0`.
Estimate: 10 to 30 minutes per job.

Check: `ls $W/select` shows six files, `mlp-s0.json` … `gru-s2.json`.

## Step 5: read this before the final test

Steps 6 and 7 are the final test. They are run once. Before step 6:

- Step A printed `PSIM load ok`.
- Steps 3 and 4 are complete for all six S runs.
- `ls $W/final 2>/dev/null` shows nothing (no `FINAL.json` from an earlier try). If a `FINAL.json` is there,
  do not delete it; tell Claude.

## Step 6: final test in PyBullet (CPU, one job)

```bash
sbatch scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_fly.py --runs $R --select $W/select --final $W/final/FINAL.json --sim pybullet --psim-train $W/psim/train
```

It flies 24 rows on 1430000–1430149: three picks per S run (18), the last save per P-gpu run (3), the final
save per P-sim run (3). It prints one `FINAL …` line per row; a row whose save was already flown for another
pick says `(copied from …)`. Must end with `FINAL pybullet rows 24/24` and `FLY exit=0`. Estimate: 20 to 60
minutes; the limit is 4 hours.

If the job stops early, submit the same line again: rows already in the file are not flown again. If it
stops with a `ValueError`, do not change or delete anything; send Claude the line.

## Step 7: final test in the GPU simulator (GPU, one job, only after step 6 printed 24/24)

```bash
sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/final_fly.py --runs $R --select $W/select --final $W/final/FINAL.json --sim gpusim --psim-train $W/psim/train
```

It flies the 12 final saves on the same courses. Must end with `FINAL gpusim rows 12/12` and `GPU exit=0`.
Estimate: under 10 minutes. It refuses to start if a PyBullet row is missing.

## Step 8: the report table (CPU, one job, about a minute)

```bash
sbatch --time=00:10:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_part2.py --runs $R --select $W/select --final $W/final/FINAL.json --psim-c $W/psim/c --psim-train $W/psim/train --out $W/final/part2.json
```

It prints the table of predictions 2 to 5 and writes `part2.json`. It flies nothing. If it prints a line with
`P3 GPU-sim result is UNSUPPORTED` (prediction 5 failed: a final save differs by more than 0.05 between
PyBullet and the GPU simulator), stop and tell Claude: plan T17 then asks for extra flights on C, which are not on this sheet.

## Step 9: bring the results to the local machine

Small file, needed for the report (scores, logs, picks, final test; no network weights):

```bash
cd $W && tar -czf p12r-part2-small.tgz select final psim/c $(find runs -path 'runs/smoke*' -prune -o \( -name score.json -o -name wm_heldout.json -o -name meta.json -o -name log.jsonl \) -print) && ls -la p12r-part2-small.tgz
```

Download it with the Jupyter file browser and put it into the local `runs/phase12r/`. Also download the
output files of steps 2 to 8 (`p12r-gpu-*.out`, `p12r-fly-*.out`).

Plan T16 also asks for the actor checkpoints, the snapshot actors and the P-gpu saves (not `resume.pt`, not
`resume_state.pt`). That file is large (Claude's estimate: about 10 GB). Make it only after the small file is
safe, and tell Claude if the download is not practical:

```bash
cd $W && tar -czf p12r-part2-weights.tgz --exclude='resume*.pt' runs/mlp-s? runs/gru-s? runs/ppo-s? runs/ppo-snap-s? && ls -la p12r-part2-weights.tgz
```

## Follow-up final test (spec 14)

Written 2026-12-08, after steps 1 to 9 were done. It flies the three rented runs (`rent-mlp-s0-nosucc`,
`rent-mlp-s1-nosucc`, `rent-mlp-s2-nosucc`) and the old runs again on the new courses 1440000–1440149. The
old courses 1430000–1430149 are spent: `final_fly.py --span final` now stops with `ValueError: span final is
spent`, and there is no option that switches this off.

Before the first line:

- All three rented runs are unpacked under `$R` (`cloud-runsheet.md`, "After the runs").
- The repository on the cluster is at the commit Claude names for this test (`git rev-parse HEAD` prints it).
  The same commit is used for every line below: do not `git pull` between them.
- `R` and `W` are set as at the top of this sheet.

Rules:

- Never delete or edit `$W/final14/FINAL-followup.json`. If a job stops with a `ValueError`, change nothing
  and send Claude the line.
- All 24 PyBullet rows come from one commit, one `--workers` value and one partition. The file records them;
  a line with another commit, another `--workers` or on another partition is refused and the file stays as
  it was. If a job is killed, submit exactly the same line again.
- `--span final` and `$W/final/FINAL.json` are only read here (`--reference`). Nothing writes to `$W/final`.

### F1: selection flights on C for the rented runs (CPU, three jobs, may run at the same time)

```bash
for s in 0 1 2; do sbatch --time=02:00:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/select_part2.py --run $R/rent-mlp-s$s-nosucc --out $W/select/rent-mlp-s$s-nosucc.json; done
```

1000 flights per job. Check: `ls $W/select` shows the three new files `rent-mlp-s0-nosucc.json` …
`rent-mlp-s2-nosucc.json` beside the six old ones.

### F2: the folder of the follow-up file must not exist yet

```bash
ls $W/final14
```

Must print `No such file or directory`. If it shows a file, do not delete it; tell Claude.

### F3: follow-up flights in PyBullet (CPU, one job)

```bash
sbatch scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_fly.py --span followup --run-list scripts/p12r/followup-runs.json --reference $W/final/FINAL.json --commit $(git rev-parse HEAD) --runs $R --select $W/select --final $W/final14/FINAL-followup.json --sim pybullet --psim-train $W/psim/train --workers 24
```

It flies 24 rows on 1440000–1440149: three picks per rented run (9), the three picks of job 63732 per old
S-mlp run (9), the last save per P-gpu run (3), the final save per P-sim run (3). Before any flight it
compares the labels of the old runs with `$W/final/FINAL.json` and checks that each rented run ended at
`ckpt-074999`. Must end with `FINAL pybullet rows 24/24` and `FLY exit=0`. Job 63732 (the same number of
flights, 24 workers) took 12 min 52 s; the limit is 4 hours.

### F4: follow-up flights in the GPU simulator (GPU, one job, only after F3 printed 24/24)

```bash
sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/final_fly.py --span followup --run-list scripts/p12r/followup-runs.json --reference $W/final/FINAL.json --commit $(git rev-parse HEAD) --runs $R --select $W/select --final $W/final14/FINAL-followup.json --sim gpusim --psim-train $W/psim/train
```

It flies the 12 final saves on the same courses. Must end with `FINAL gpusim rows 12/12` and `GPU exit=0`.

### F5: table and verdicts (CPU, one job, about a minute)

```bash
sbatch --time=00:10:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_part2.py --span followup --final $W/final14/FINAL-followup.json --runs $R --run-list scripts/p12r/followup-runs.json --out $W/final14/followup.json
```

It flies nothing. It prints one `ROW` line per row, the totals, the control reading, the F1 to F3 verdicts
for three seeds and for seeds 1 and 2, and writes `followup.json`. It may also be run after F3 and before
F4; then it prints no `GAP` lines. Send Claude the `.out` files of F1 to F5 and `followup.json`.

Not tried before this section was written: any of these lines on the cluster, and any flight on
1440000–1440149 (the span may be flown only once). Tried locally: the refusals and the table code, on
stand-in files (tests `test_sm_final_fly.py`, `test_sm_followup.py`), and the label comparison on the real
`FINAL.json` of job 63732.

## What was and was not tried before this sheet was written

- Tried locally: every tool on stand-in run directories with a few spent courses (see `part2-results.md`,
  "T17 tools"); the upload file `p12r-psim.tgz` was unpacked again, its three saves loaded, and its P-sim
  curves are identical to the ones from the local `runs/phase12`.
- Not tried: any of these lines on the cluster. `score_snaps.py`, `select_part2.py`, `final_fly.py` and
  `final_part2.py` have never run there or on a trained S run. Step 2 is the first check of that kind.
