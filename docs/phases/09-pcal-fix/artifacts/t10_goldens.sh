source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"
# T10 live smoke 3: goldens at the final head (known-bads for compare_golden were validated in T0).
rm -rf $G9/pcal-final $G9/gru-B-final
bash $S/golden_pcal.sh $G9/pcal-final > /dev/null 2>&1
$PY "$S7/compare_golden.py" $G9/pcal-head-a $G9/pcal-final && echo "PCAL_FINAL pass"
bash $S7/golden_fly.sh $G9/gru-B-final > /dev/null 2>&1
$PY "$S7/compare_golden.py" $G/gru-B $G9/gru-B-final && echo "GRU_FINAL pass"
