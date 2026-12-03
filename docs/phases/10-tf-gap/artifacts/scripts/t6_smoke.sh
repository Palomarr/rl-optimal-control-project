source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T6 live smoke (spec smoke 4, exempt): seed 6 single on 1950000-1950004. Skip-and-verify.
set +e
W=$R10/world/tf-small/seed6/world-cal.pt; O=~/p10-smoke/t6/seed6; mkdir -p ~/p10-smoke/t6
if [ -e $O ]; then echo "exists: verified seed6"; else
  SECONDS=0
  $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $W --stop-table $ST --step-log \
    --split val --layout-offset 950000 --episodes 5 --seed 0 --output $O 2>&1 | tail -3
  echo "evaluate exit=${PIPESTATUS[0]} wall_seconds=$SECONDS"
fi
$PY $S/t6_smoke_check.py $O $W
