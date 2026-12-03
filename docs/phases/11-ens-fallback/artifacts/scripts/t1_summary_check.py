"""t1_summary_check.py SUMMARY K MEMBER...: summary.json mpc_planner.valid_quorum == K and mpc_planner.members ==
the given paths in order; mpc_config.valid_quorum == K. Exit 0 ok, 1 mismatch."""
import json
import sys

summary = json.load(open(sys.argv[1]))
quorum, members = int(sys.argv[2]), sys.argv[3:]
planner = summary["mpc_planner"]
print(f"mpc_planner.valid_quorum={planner.get('valid_quorum')} mpc_config.valid_quorum={summary['mpc_config'].get('valid_quorum')} "
      f"members_equal={planner['members'] == members}")
sys.exit(0 if planner.get("valid_quorum") == quorum and summary["mpc_config"].get("valid_quorum") == quorum
         and planner["members"] == members else 1)
