"""members_check.py <ensemble.json> <ckpt>...: exit 0 iff the json's "members" equal the given paths in order."""
import json
import sys

members = json.load(open(sys.argv[1]))["members"]
print("members equal" if members == sys.argv[2:] else f"MISMATCH {members} != {sys.argv[2:]}")
sys.exit(0 if members == sys.argv[2:] else 1)
