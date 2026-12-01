# T11 step 1: nav_compare pairs, then score.py; artifacts copied into the phase docs
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p07/header.inc"
A=docs/phases/07-transformer-diagnosis/artifacts
$PY "$S/score.py" --selftest
for pair in "tf-small tf-small-r22" "tf-small tf-small-pcal" "gru tf-small" "gru tf-small-r22" "gru tf-small-pcal"; do
  set -- $pair; for s in 0 1 2; do
    [ -e $R7/$1-seed$s-B/episodes.csv ] && [ -e $R7/$2-seed$s-B/episodes.csv ] || continue
    $PY scripts/nav_compare.py --runs base=$R7/$1-seed$s-B arm=$R7/$2-seed$s-B --output $R7/compare-$1-vs-$2-seed$s.json > /dev/null
    cp $R7/compare-$1-vs-$2-seed$s.json $A/
  done; done
$PY "$S/score.py"
cp $R7/score.json $A/score.json
