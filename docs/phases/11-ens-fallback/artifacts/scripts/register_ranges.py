"""Register the phase 11 span in data/planned-ranges.json and seed-ranges.md, keeping CRLF (plan T6)."""
from pathlib import Path

repo = Path(__file__).resolve().parents[2] / "rl-optimal-control-project"

path = repo / "data/planned-ranges.json"
raw = path.read_bytes()
old = b'"last": 1400149, "scenarios": ["challenge"]}\r\n]\r\n'
new = (b'"last": 1400149, "scenarios": ["challenge"]},\r\n'
       b'  {"name": "phase 11 ens-fallback courses", "first": 1410000, "last": 1410149, "scenarios": ["challenge"]}\r\n]\r\n')
assert raw.count(old) == 1 and raw.endswith(old) and b"1410000" not in raw
raw = raw.replace(old, new)
assert raw.count(b"\n") == raw.count(b"\r\n")
path.write_bytes(raw)

path = repo / "docs/phases/04-data-and-world-model/seed-ranges.md"
raw = path.read_bytes()
assert b"1410000" not in raw and raw.count(b"\n") == raw.count(b"\r\n")
row = "| 1400000–1400149 | val | challenge | phase 10 tf-gap courses |\r\n".encode()
add = "| 1410000–1410149 | val | challenge | phase 11 ens-fallback courses |\r\n".encode()
assert raw.count(row) == 1
raw = raw.replace(row, row + add)
line = "1400000–1400149 (val, challenge) are the phase 10 courses: flown in arm B by the GRU, `tf-small` seeds 0–11 and the E-a, E-b, E-c and G-E ensembles, never logged to `data/`.\r\n".encode()
sentence = "1410000–1410149 (val, challenge) are the phase 11 courses: flown in arm B by the GRU seeds 0–2 and the E-a, E-c and G-E ensembles (AND and the K0-selected quorum), never logged to `data/`.\r\n".encode()
assert raw.count(line) == 1
raw = raw.replace(line, line + sentence)
assert raw.count(b"\n") == raw.count(b"\r\n")
path.write_bytes(raw)
print("ok")
