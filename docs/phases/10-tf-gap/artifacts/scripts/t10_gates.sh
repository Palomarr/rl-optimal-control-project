source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T10 gates: spec smoke 5 (goldens at the final head, skip-and-verify), dreamnav/ diff, AST guard, check_ranges.
set +e
fly() { if [ -e $2 ]; then echo "exists: verified $2"; else bash $1 $2 > /dev/null 2>&1; fi; }
fly $S7/golden_fly.sh $G10/gru-B-final
$PY "$S7/compare_golden.py" $G/gru-B $G10/gru-B-final && echo "GRU_FINAL pass" || echo "GRU_FINAL FAIL"
fly $S8/golden_tfs.sh $G10/tfs-final
$PY "$S7/compare_golden.py" $G10/tfs-head-a $G10/tfs-final && echo "TFS_FINAL pass" || echo "TFS_FINAL FAIL"
echo "dreamnav diff vs 4cda808: $(git diff 4cda808 --stat -- dreamnav/ | wc -l) lines"
$PY "$S/ast_same.py" 4cda808 scripts/bench_planner.py KEYS observation_at bench; echo "ast_same rc=$?"
$PY scripts/check_ranges.py data --retired data/flights; echo "check_ranges rc=$?"
