# Task: phase 12r cloud T2 — extend `scripts/p12r/cloud/cloud_lib.py` (files, hardware, command, CLI)

Edit exactly ONE file: `scripts/p12r/cloud/cloud_lib.py`. Do not create, edit or delete any other file. Do
not edit `tests/`, `docs/`, `data/`, `runs/`, `dreamnav/`, `.claude/`. Do not install anything. LF line endings.

The red test file is `tests/test_p12r_cloud.py` (already in the tree; do not edit it). All 11 tests must
pass; the reviewer runs it.

**HOW TO WORK.** Keep everything that is already in the file unchanged (constants and the seven existing
functions). Add what is listed below with exactly these names, argument names and order. Standard library
only (`argparse`, `hashlib`, `json`, `os`, `sys`, `time`, `pathlib.Path`; no torch, no numpy). No other
public function (private helpers starting with `_` are allowed). Lines at most 120 characters. Do not explore
the repo. Keep your thinking before the first write under ~1500 tokens.

```python
MANIFEST_SKIP = ("MANIFEST.sha256", "PULLED", "shutdown.txt", "resume.pt.tmp")
def proc1_start_epoch(stat_text: str, btime: int, clk_tck: int) -> int
def manifest_lines(out_dir: Path) -> list[str]
def write_manifest(out_dir: Path) -> str
def pulled_ok(out_dir: Path) -> bool
def check_hardware(smi_csv: str, gpu_gb: int) -> str
def build_command(arm: str, seed: str, n: str, out: str, pools: str, wall: str, variant: str) -> list[str]
def last_iterations_done(log_path: Path) -> int
def main(argv: list[str] | None = None) -> int
```

The file ends with:

```python
if __name__ == "__main__":
    raise SystemExit(main())
```

Exact rules:

- `proc1_start_epoch`: `rest = stat_text.rsplit(")", 1)[1].split()`; `ticks = int(rest[19])`; return
  `btime + ticks // clk_tck`. (The text after the LAST `)`; the process name may itself contain `)`.)
- `manifest_lines`: every regular file under `out_dir`, recursive (`out_dir.rglob("*")`, `is_file()`),
  EXCEPT a file whose parent is `out_dir` itself and whose name is in `MANIFEST_SKIP` (a file with such a
  name in a sub-directory is NOT skipped). One line per file: `"<sha256 hex>  <relative posix path>"` (two
  spaces; `path.relative_to(out_dir).as_posix()`). Sorted by the relative posix path as a plain string.
  Hash each file by reading it in 1 MiB chunks (files can be 700 MB).
- `write_manifest`: `lines = manifest_lines(out_dir)` first; `data = ("\n".join(lines) + "\n").encode()`;
  write `data` to `out_dir / "MANIFEST.sha256.tmp"` in binary mode, then
  `os.replace(tmp, out_dir / "MANIFEST.sha256")`; return `hashlib.sha256(data).hexdigest()`.
- `pulled_ok`: return True only if `out_dir / "PULLED"` and `out_dir / "MANIFEST.sha256"` both exist and
  `PULLED`'s text `.strip()` equals the sha256 hex of the bytes of the manifest FILE (read the file; do not
  recompute the lines). Otherwise False.
- `check_hardware`: raise `ValueError` (with a short message) unless ALL hold: `gpu_gb in (40, 80)`;
  `rows = [x.strip() for x in smi_csv.splitlines() if x.strip()]` has exactly one element;
  `name, mib = rows[0].rsplit(",", 1)`, `name = name.strip()`, `mib = int(mib.strip())`; `"A100" in name`;
  `39000 <= mib <= 42000` when `gpu_gb == 40`, `79000 <= mib <= 82500` when `gpu_gb == 80`.
  Return `f"{name} | {mib} MiB"`.
- `build_command`: first `if variant not in ("", "nosucc"): raise ValueError(f"unknown VARIANT '{variant}'
  (empty or nosucc)")`; then `if arm not in ("mlp", "gru"): raise ValueError("ARM must be mlp or gru on the
  rented machine")`. Return exactly
  `["-m", "dreamnav.supermimic.runner", "--arm", arm, "--seed", seed, "--max-iterations", n, "--out", out,
  "--resume", "--pool", pools + "/train.pt", "--score-pool", pools + "/score.pt", "--wall-limit", wall,
  "--compile"]` and, only when `variant == "nosucc"`, one more last token `"--no-success-term"`.
- `last_iterations_done`: return 0 if the file does not exist or has no non-empty line; otherwise
  `json.loads(<last non-empty line>)["iteration"] + 1`.

CLI: `main` uses `argparse` with sub-parsers (`dest="sub"`, required) and returns the exit code as an int
(it must not call `sys.exit` itself for the codes in this table). Everything is printed to stdout with
`print`. Positional arguments, in this order:

| Sub-command | Does / prints | Returns |
|---|---|---|
| `tick LEDGER` | appends one line `"<start> <now - start>\n"` to LEDGER, where `start = proc1_start_epoch(text of /proc/1/stat, btime, os.sysconf("SC_CLK_TCK"))`, `btime` = the integer on the line of `/proc/stat` that starts with `btime `, `now = int(time.time())` | 0 |
| `hours LEDGER` | `f"{hours:.4f}"` | 0 |
| `wall-limit LEDGER` | the integer `wall_limit_s(cap, rate, hours, spent)` | 0 if `wall_ok(limit)`, else 3 |
| `next-action EXIT IT_NOW IT_START RESTARTS N` (five ints) | the word of `next_action` | 0 |
| `sample SAMPLES LOG START_NO` | appends one line `"<int(time.time())> <last_iterations_done(Path(LOG))> <START_NO>\n"` to SAMPLES | 0 |
| `project LEDGER SAMPLES N NEXT_N` (N, NEXT_N ints) | see below | 0 |
| `manifest OUT` | the string returned by `write_manifest(Path(OUT))` | 0 |
| `pulled-ok OUT` | nothing | 0 if `pulled_ok(Path(OUT))`, else 1 |
| `hardware GB` (GB int; the csv is read from `sys.stdin.read()`) | the string of `check_hardware`, or on `ValueError` `f"refused: {error}"` | 0, or 2 on `ValueError` |
| `command ARM SEED N OUT POOLS WALL [VARIANT]` (all strings; VARIANT optional, default `""`) | `"python " + " ".join(build_command(...))`, or on `ValueError` `f"refused: {error}"` | 0, or 2 on `ValueError` |

- `hours` = `ledger_hours(lines of LEDGER)`; a LEDGER or SAMPLES file that does not exist counts as empty.
- Money is read from the environment ONLY inside `wall-limit` and `project`: `P12R_RATE`, `P12R_CAP`,
  `P12R_SPENT` (default `"0"`), each converted with `float`. If `P12R_RATE` or `P12R_CAP` is missing, is not
  a number, or is `<= 0` (or `P12R_SPENT` is not a number): print
  `refused: P12R_RATE and P12R_CAP must be set to positive numbers` and return 2. Every other sub-command
  must work with none of these variables set.
- `project`: samples = the lines of SAMPLES that are exactly three integers (others skipped), as tuples
  `(clock_s, iterations_done, start_no)` in file order. `it_done` = iterations_done of the last sample (0 if
  none). `cost = cost_so_far(hours, rate, spent)`; `speed = speed_s_per_it(samples)`;
  `projected = projected_cost(cost, rate, speed, it_done, N, NEXT_N)` if `speed is not None`. Print one line
  `speed=<s> cost=<c> projected=<p> cap=<cap> over=<o>`: numbers formatted `:.4f`; `<s>` and `<p>` are the
  word `none` when there is no speed; `<o>` is `1` only when a speed exists and `projected > cap`, else `0`.
- Only `tick` and `sample` read the clock; only `tick` reads `/proc`.

verify: python3 -m pytest tests/test_p12r_cloud.py -q -p no:cacheprovider
