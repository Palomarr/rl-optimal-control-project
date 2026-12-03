"""Append "Part 20 outcomes" to predictions.md (CRLF kept; refuses if already present). Run from the repo root."""
from pathlib import Path

P = Path("docs/phases/04-data-and-world-model/predictions.md")
TEXT = """
### Part 20 outcomes (added 2026-12-03, after all flights; the text above is unchanged)

`docs/phases/11-ens-fallback/results.md`, `artifacts/score.json`.

- Gates: D0a passed ×3; D0b passed (E-a `n_any` ≥ 1 at 4089/4109); K0 → Ksel = 1 (K1 259/41/0 vs K2 258/42/0).
- All 9 fresh flights flown on 1410000–1410149 (no deadline drop; `gru-ens` pair flown); prefix check OK
  (flight-level, 1–2 episodes per pair).
- F0: held — Σ AND timeouts 13 ≥ 8.
- F1: held — Σ Ksel timeouts 0 ≤ ¼ × 13; 0 per ensemble; Σ `fallbacks_no_valid` 34 ≤ ¼ × 8468.
- F2: **failed** — gain 4 (404 vs 400) < ½ × 13; McNemar clause holds (E-a 9 / 11, E-c 13 / 6, G-E 6 / 7;
  none significant).
- F3: held — target E-c only (E-a AND already closed, gap 1.7); E-c gap 11.7 (AND) → 4.7 (Ksel), closed.
- F4: held — `n_any` ≥ 1 at E-a 0.995, G-E 0.995 of no-valid steps.
- F5 (descriptive): G-E Ksel vs `gru-B` gap −5.3, 0 against, 1 for (s0 6 / 19, p 0.015); collisions AND →
  Ksel 14 → 18, 17 → 19, 6 → 9; lock courses 13 → 10 S / 3 C; rescue rates 239/248, 289/302, 359/371.
- F6 (descriptive): **inconclusive** — removed_k 15, removed_fb 14 (FB E-a 127 / 23 / 0, E-c 130 / 19 / 1).
- AND aggregation causes the locks: **true**. Relaxing aggregation removes the locks at no collision cost:
  **false** (F2). …and closes the gap: **false**.
"""

raw = P.read_bytes()
assert b"### Part 20 outcomes" not in raw, "already appended"
assert raw.endswith(b"\r\n") and b"\n" not in raw.replace(b"\r\n", b""), "expected pure CRLF"
P.write_bytes(raw + TEXT.replace("\n", "\r\n").encode("utf-8"))
print("appended", TEXT.count("\n"), "lines")
