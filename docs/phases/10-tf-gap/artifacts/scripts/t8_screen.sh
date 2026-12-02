source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T8 step 1 check + step 2: check_flight on every screen flight; screen.py known-bads (nothing written); screen.py real.
set +e
bad=0
for NAME in $(grep -v '^\s*$' "$S/t8_names.txt"); do
  R=$(DRY=1 bash "$S/fly.sh" $NAME); CKPT=${R%% | *}; read -r CTRL OFFSET EPISODES OUT EXTRA <<< "${R#* | }"
  r=$(PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $EXTRA 2>&1 | tail -1)
  echo "$NAME: $r"; case "$r" in "flight OK"*) ;; *) bad=1;; esac
done
[ $bad = 0 ] || { echo "CHECK_FLIGHT FAILED; not running screen.py"; exit 9; }
K=~/p10-smoke/t8kgb; rm -rf $K; mkdir -p $K/screen
for d in $R10/screen/*; do [ "$(basename $d)" = tf-small-seed9-SCR ] || ln -s "$PWD/$d" $K/screen/; done
$PY "$S/screen.py" --screen-dir $K/screen --out $K/out | tail -1; echo "  ^ kgb one dir missing rc=${PIPESTATUS[0]} (expect 4)"
P10_KGB=1 P10_REF_SEEDS=0,1,1 $PY "$S/screen.py" --out $K/out | tail -1; echo "  ^ kgb ref seed 1 twice rc=${PIPESTATUS[0]} (expect 4)"
P10_KGB=1 P10_FAKE_PRED=d74f030 $PY "$S/screen.py" --out $K/out | tail -1; echo "  ^ kgb fake PRED rc=${PIPESTATUS[0]} (expect 6)"
P10_REF_SEEDS=0,1,1 $PY "$S/screen.py" --out $K/out-nokgb | tail -1; echo "  ^ ref hook without P10_KGB ignored rc=${PIPESTATUS[0]} (expect 0)"
ls $K/out 2>/dev/null && echo "KGB WROTE OUTPUT" || echo "kgb wrote nothing"
rm -f $R10/screen/screen.json
$PY "$S/screen.py"; echo "screen rc=$?"
cmp $R10/screen/screen.json $K/out-nokgb/screen.json && echo "nokgb run identical to real"
