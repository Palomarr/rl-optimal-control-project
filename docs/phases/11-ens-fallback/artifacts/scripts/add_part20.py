"""Append predictions Part 20 (plan T7): set-up paragraph, then spec section 4 and "Decisions 2026-12-02" verbatim
(each asserted to be a byte substring of the spec at its last commit, equal to HEAD's). Keeps CRLF."""
import re
import subprocess
from pathlib import Path

repo = Path(__file__).resolve().parents[2] / "rl-optimal-control-project"
SPEC = "docs/phases/11-ens-fallback/spec.md"
PLAN = "docs/phases/11-ens-fallback/plan.md"


def git(*args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True).stdout.decode()


spec_sha = git("rev-parse", "5ffc265").strip()           # spec rev 2 + Q5 rev 3 (plan rev 3 commit)
spec_rev2 = git("rev-parse", "3895c50").strip()
rules_sha = git("rev-parse", "9c776ae").strip()          # T4 code commit (scripts/phase11_rules.py)
head = git("rev-parse", "HEAD").strip()
assert git("log", "-1", "--format=%H", "--", SPEC).strip() == spec_sha
assert git("log", "-1", "--format=%H", "--", "scripts/phase11_rules.py").strip() == rules_sha
spec = git("show", f"{spec_sha}:{SPEC}")
assert "\r" not in spec and spec == git("show", f"HEAD:{SPEC}"), "spec changed after approval"
s4 = spec[spec.index("## 4. Pre-registered predictions"):spec.index("## 5. Acceptance and gates")].rstrip("\n")
dec = spec[spec.index("## Decisions 2026-12-02"):spec.index("## Plan-review clarifications")].rstrip("\n")
for part in (s4, dec):
    assert part in spec
assert s4.endswith("the rule is revised before Part 20 is committed."), s4[-60:]
assert "**Q4" in dec and "**Q5" in dec and "**Q1–Q3:**" in dec
s4_body = s4.split("\n", 1)[1].strip("\n")
dec_body = dec.split("\n", 1)[1].strip("\n")
c1 = spec[spec.index("- **C1 (erratum, §4 F2 fixture).**"):spec.index("\n- **C2")]
assert c1 in spec and c1.endswith("is unchanged.")
plan = git("show", f"HEAD:{PLAN}").replace("\r\n", "\n")
drop = plan[plan.index("Pre-committed drop order"):plan.index("4. Within code tasks nothing is droppable; T3 is not optional.")]
drop += "4. Within code tasks nothing is droppable; T3 is not optional."
assert drop in plan

EA = "`runs/phase06/world/tf-small/seed{0,1,2}/world-cal.pt`"
EC = "`runs/phase10/world/tf-small/seed{6,7,8}/world-cal.pt`"
GE = "`runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`"
setup = f"""## Part 20 — ensemble no-valid locks (committed 2026-12-02, before any D0, FB, K0 or fresh flight)

Phase 11 asks whether the ensemble planner's "no valid candidate" locks (AND validity: every member must accept a
candidate) cause the E-a / E-c / G-E timeouts of phase 10, and whether a tiered validity quorum (AND first; a K-of-3
re-run only at a step where AND finds no valid candidate) removes them without costing successes. Spec:
`{SPEC}` (rev 2 `{spec_rev2}`, Q5 as changed in rev 3 `{spec_sha}`); plan: `plan.md` in the same directory
(rev 3, rev 3a review rulings). Decision rules: `scripts/phase11_rules.py` at `{rules_sha}` (real-data fixtures
on phase 10 files, `t4_fixtures.py` 19/19 as stated in spec §4 and C1; F3 judges E-a and E-c only; `flight` /
`paired` require exactly 150 courses and one outcome per course; F3 "not testable" (None) is mapped to "not
testable" before `phase10_rules.compound`; F6 also reports the per-ensemble FB-vs-AND McNemar via `paired`).

**Spans.** Spent span 1400000–1400149 (`--layout-offset 400000`, phase 10's courses; stages D0 and K0, a
selection set, not evidence). Fresh span 1410000–1410149 (`--layout-offset 410000`, registered in
`data/planned-ranges.json`, never flown before this commit). Every flight: `evaluate --scenario challenge
--controllers mpc+subgoal --split val --episodes 150 --seed 0 --stop-table runs/phase05/stopping-table.json
--step-log`, arm B, run only by `_scripts/p11/fly.sh`. Members: E-a = {EA}; E-c = {EC}; G-E = {GE};
ensemble configs `runs/phase10/ens/{{E-a,E-c,G-E}}/ensemble.json` (`--ensemble-config`, unchanged from phase 10).

**The 18 flights.** Spent span: `ens-a-D0`, `ens-c-D0`, `gru-ens-D0` (`--validity-stats`); `ens-a-FB`,
`ens-c-FB` (`--fallback-action best-mean`); `ens-a-K2`, `ens-a-K1`, `ens-c-K2`, `ens-c-K1` (`--valid-quorum 2`
/ `1`). Fresh span: `gru-B-seed0..2` (single GRU, {GE} one each); `ens-a-AND`, `ens-c-AND`, `gru-ens-AND` (no
new flag); `ens-a-KSEL`, `ens-c-KSEL`, `gru-ens-KSEL` (`--valid-quorum Ksel`, Ksel ∈ {{1, 2}} chosen by
`k_select` on the K0 flights: higher summed successes, tie → fewer summed collisions, tie → 2; frozen in a
commit before any fresh flight).

**Counters.** `quorum_rescues` = steps where AND found no valid candidate and the K-of-3 tier found one (tier-found,
not necessarily flown: the risk check still applies); rescue rate = `quorum_rescues / (quorum_rescues +
fallbacks_no_valid)`. `best_mean_picks` = steps that flew a best-by-mean-score pick, counted after the risk check:
a risk-vetoed pick counts only `risk_above_threshold`, so hovered picks are bounded by `fallbacks_risk` FB − AND.
`best_mean` counts the planner's returned action, not proof the drone moved under a veto controller; every phase 11
flight is `mpc+subgoal` (no veto), so here it is the flown action. FB's `validity.csv`-style counts are not
recorded (FB flies without `--validity-stats`).

**Drop rule (plan, verbatim).** {drop}

**Spec erratum (plan-review clarification C1, verbatim).**

{c1}

**Predictions (spec section 4, verbatim):**

"""
text = setup + s4_body + "\n\n**Decisions 2026-12-02 (spec, verbatim; binding over §3–§7):**\n\n" + dec_body + "\n"

path = repo / "docs/phases/04-data-and-world-model/predictions.md"
raw = path.read_bytes()
assert raw.count(b"\n") == raw.count(b"\r\n") and raw.endswith(b"\r\n")
headings = re.findall(rb"^## Part (\d+)", raw, flags=re.M)
assert headings[-1] == b"19", headings[-1]
assert b"Part 20" not in raw
raw = raw + b"\r\n" + text.replace("\n", "\r\n").encode()
assert raw.count(b"\n") == raw.count(b"\r\n")
for part in (s4_body, dec_body, c1, drop):
    assert part.replace("\n", "\r\n").encode() in raw
path.write_bytes(raw)
print("appended part 20:", len(text.splitlines()), "lines; HEAD", head[:7])
