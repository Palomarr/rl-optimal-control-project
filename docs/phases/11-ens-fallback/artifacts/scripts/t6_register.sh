source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
set +e
$PY "$S/register_ranges.py"; echo "register rc=$?"
$PY scripts/check_ranges.py data --retired data/flights 2>&1 | tail -2; echo "check_ranges rc=${PIPESTATUS[0]}"
$PY -c "raw=open('docs/phases/04-data-and-world-model/seed-ranges.md','rb').read(); print('seed-ranges CRLF', raw.count(b'\n')==raw.count(b'\r\n'))"
$PY -c "raw=open('data/planned-ranges.json','rb').read(); print('planned-ranges CRLF', raw.count(b'\n')==raw.count(b'\r\n'))"
$PY -m pytest -q tests/test_phase11_ranges.py 2>&1 | tail -1
$PY -m pytest -q 2>&1 | tail -1
# smoke 7: evaluate on offset 410000 accepted (1 episode, 5 steps, scratch output)
rm -rf /tmp/p11-span
$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $L5/seed0/world-cal.pt --stop-table $ST \
  --split val --layout-offset 410000 --episodes 1 --max-steps 5 --seed 0 --output /tmp/p11-span > /tmp/p11-span.log 2>&1
echo "smoke7 evaluate rc=$? layout=$(cut -d, -f2 /tmp/p11-span/episodes.csv 2>/dev/null | sed -n 2p)"; rm -rf /tmp/p11-span
