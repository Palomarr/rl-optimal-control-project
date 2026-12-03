source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T0 step 6: the E-a smoke reference at HEAD = phase 10 fly.sh's SMOKE=1 ens-a-B command line (printed by DRY=1),
# re-flown to ~/p11-smoke/ref/ens-a. Skip-and-verify: an existing output is never re-flown, only re-checked.
set +e
echo "p10 route: $(SMOKE=1 DRY=1 bash "$S10/fly.sh" ens-a-B)"
O=~/p11-smoke/ref/ens-a; mkdir -p ~/p11-smoke/ref
if [ -e $O ]; then echo "exists: verified $O"; else
  SECONDS=0
  $PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world $EA --stop-table $ST --step-log \
    --split val --layout-offset 950000 --episodes 5 --seed 0 --output $O \
    --ensemble-config $R10/ens/E-a/ensemble.json > /tmp/p11-ref.log 2>&1
  echo "evaluate exit=$? wall_seconds=$SECONDS"
fi
ls ~/p10-smoke/fly/ens-a-B
$PY "$S7/compare_golden.py" ~/p10-smoke/fly/ens-a-B $O && echo "REF_EQ pass" || echo "REF_EQ FAIL"
$PY -c "import csv; print('fallbacks_no_valid', [r['fallbacks_no_valid'] for r in csv.DictReader(open('$O/episodes.csv'))])"
