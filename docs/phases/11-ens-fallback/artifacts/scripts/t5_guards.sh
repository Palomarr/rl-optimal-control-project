source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T5 guard known-goods / known-bads (plan T5). Prints "name rc=X (want Y)" and a final tally; scratch in /tmp/p11-t5.
set +e
T=/tmp/p11-t5; rm -rf $T; mkdir -p $T; SM=~/p11-smoke; J=$R10/ens/E-a/ensemble.json; bad=0
want() { local label=$1 w=$2; shift 2; "$@" > $T/last.out 2>&1; local rc=$?
  [ "$rc" = "$w" ] && echo "ok   $label rc=$rc" || { echo "FAIL $label rc=$rc (want $w): $(tail -2 $T/last.out | tr '\n' ' ')"; bad=$((bad + 1)); }; }
CF() { $PY "$S/check_flight.py" "$1" 1950000 5 mpc+subgoal $EA --ensemble-config $J "${@:2}"; }
# check_flight
want "cf good ref/ens-a" 0 CF $SM/ref/ens-a
want "cf good t1/q2 K2" 0 CF $SM/t1/q2 --valid-quorum 2
want "cf good t2/stats" 0 CF $SM/t2/stats --validity-stats
want "cf good t3/fb" 0 CF $SM/t3/fb --fallback-action best-mean
want "cf bad q2 as K1" 1 CF $SM/t1/q2 --valid-quorum 1
want "cf bad q2 no flag" 1 CF $SM/t1/q2
want "cf bad ref as K2" 1 CF $SM/ref/ens-a --valid-quorum 2
want "cf bad stats no flag" 1 CF $SM/t2/stats
want "cf bad ref as stats" 1 CF $SM/ref/ens-a --validity-stats
cp -r $SM/t2/stats $T/stats-kb; sed -i '2d' $T/stats-kb/validity.csv
want "cf bad stats row deleted" 1 CF $T/stats-kb --validity-stats
want "cf bad fb no flag" 1 CF $SM/t3/fb
want "cf bad ref as fb" 1 CF $SM/ref/ens-a --fallback-action best-mean
want "cf bad phase 10 flight on 1400000 (keys missing)" 1 $PY "$S/check_flight.py" $R10/ens-a-B 1400000 150 mpc+subgoal $EA --ensemble-config $J
grep -q "required for a phase 11 flight" $T/last.out && echo "ok   ... flagged for missing mpc_config keys" || { echo "FAIL key check not the reason"; bad=$((bad + 1)); }
# ksel.py
printf '{"ksel": 2}\n' > $T/k.json; cp $T/k.json $T/k-art.json
printf '{"ksel": 3}\n' > $T/k3.json; printf '{"ksel": 1}\n' > $T/k1.json; printf '{"ksel": true}\n' > $T/kt.json
want "ksel good pair" 0 $PY "$S/ksel.py" --pair $T/k.json $T/k-art.json; echo "     printed $(cat $T/last.out)"
want "ksel bad missing run" 4 $PY "$S/ksel.py" --pair $T/none.json $T/k-art.json
want "ksel bad missing artifact" 4 $PY "$S/ksel.py" --pair $T/k.json $T/none.json
want "ksel bad ksel 3" 4 $PY "$S/ksel.py" --pair $T/k3.json $T/k3.json
want "ksel bad ksel true" 4 $PY "$S/ksel.py" --pair $T/kt.json $T/kt.json
want "ksel bad one byte differs" 4 $PY "$S/ksel.py" --pair $T/k1.json $T/k-art.json
want "ksel bad default (KSEL NONE)" 4 $PY "$S/ksel.py"
FK=$(git commit-tree $(git hash-object -t tree /dev/null) -m "p11 fake KSEL (parentless, known-bad)")
for k in 0123456789abcdef0123456789abcdef01234567 $FK $(git rev-parse HEAD); do
  sed "s/^KSEL = \"NONE\"$/KSEL = \"$k\"/" "$S/ksel.py" > $T/ksel_git.py
  grep -q "^KSEL = \"$k\"$" $T/ksel_git.py || echo "FAIL ksel copy not built for $k"
  want "ksel git mode KSEL=${k:0:8}" 4 $PY $T/ksel_git.py
done
grep -q "not an ancestor" <($PY $T/ksel_git.py 2>&1; sed "s/^KSEL = \"NONE\"$/KSEL = \"$FK\"/" "$S/ksel.py" > $T/ksel_fk.py; $PY $T/ksel_fk.py 2>&1)   && echo "ok   parentless KSEL refused by the ancestor check" || { echo "FAIL parentless KSEL not refused by the ancestor check"; bad=$((bad + 1)); }
# d0a_check.py
want "d0a good ref vs itself" 0 $PY "$S/d0a_check.py" $SM/ref/ens-a $SM/ref/ens-a
cp -r $SM/ref/ens-a $T/ref-flip; $PY - $T/ref-flip/episodes.csv <<'PY'
import csv, sys
p = sys.argv[1]; r = list(csv.reader(open(p, newline=""))); i = r[0].index("success")
r[3][i] = "False" if r[3][i] == "True" else "True"; csv.writer(open(p, "w", newline="")).writerows(r)
PY
want "d0a bad success flipped" 1 $PY "$S/d0a_check.py" $T/ref-flip $SM/ref/ens-a; echo "     $(cat $T/last.out)"
cp -r $SM/ref/ens-a $T/ref-step; $PY - $T/ref-step/steps.csv <<'PY'
import csv, sys
p = sys.argv[1]; r = list(csv.reader(open(p, newline=""))); i = r[0].index("a0")
r[5][i] = r[5][i] + "1"; csv.writer(open(p, "w", newline="")).writerows(r)
PY
want "d0a bad steps cell" 1 $PY "$S/d0a_check.py" $T/ref-step $SM/ref/ens-a; echo "     $(cat $T/last.out)"
cp -r $SM/ref/ens-a $T/ref-col; $PY - $T/ref-col/episodes.csv <<'PY'
import csv, sys
p = sys.argv[1]; r = list(csv.reader(open(p, newline=""))); i = r[0].index("return")
csv.writer(open(p, "w", newline="")).writerows([row[:i] + row[i + 1:] for row in r])
PY
want "d0a exit 2 column dropped" 2 $PY "$S/d0a_check.py" $T/ref-col $SM/ref/ens-a
cp -r $SM/ref/ens-a $T/ref-row; sed -i '$d' $T/ref-row/episodes.csv
want "d0a exit 2 row dropped" 2 $PY "$S/d0a_check.py" $T/ref-row $SM/ref/ens-a
# prefix_runs.sh
printf '%s %s\n' $SM/ref/ens-a $SM/ref/ens-a $SM/ref/ens-a $SM/t1/q2 > $T/pairs-good
want "prefix_runs good (self, q2)" 0 bash "$S/prefix_runs.sh" $T/pairs-good; grep -E "^pair|total" $T/last.out | sed 's/^/     /'
printf '%s %s\n' $SM/ref/ens-a $SM/t1/q2 $SM/ref/ens-a $T/ref-step > $T/pairs-bad
want "prefix_runs bad (early steps cell)" 1 bash "$S/prefix_runs.sh" $T/pairs-bad
# route_check.sh known-bad: one expected row altered in a copy
sed 's#ens-c-K1=\(.*\)--valid-quorum 1$#ens-c-K1=\1--valid-quorum 2#' "$S/route_check.sh" > $T/route_kb.sh
cmp -s "$S/route_check.sh" $T/route_kb.sh && echo "FAIL route known-bad not applied"
want "route_check good" 0 bash "$S/route_check.sh"
want "route_check bad row" 1 bash $T/route_kb.sh
# fly.sh refusals that need no tree mutation (dirty-tree 5 runs in T7)
test -e $SM/fly/ens-a-AND && { echo "FAIL $SM/fly/ens-a-AND already exists"; bad=$((bad + 1)); }
mkdir -p $SM/fly/ens-a-AND
want "fly refuses existing output" 3 env SMOKE=1 bash "$S/fly.sh" ens-a-AND
rmdir $SM/fly/ens-a-AND
if grep -q '^PRED=NONE$' "$S/pred.inc"; then want "fly refuses PRED NONE" 6 env SMOKE=1 bash "$S/fly.sh" ens-a-AND
else echo "note PRED set (T7): PRED-NONE case retired; fake-PRED cases below still refuse"; fi
FAKE=$(git commit-tree $(git hash-object -t tree /dev/null) -m "p11 fake PRED (parentless, known-bad)")
want "fly refuses fake PRED (parentless commit)" 6 env SMOKE=1 P11_KGB=1 P11_FAKE_PRED=$FAKE bash "$S/fly.sh" ens-a-AND
want "fly refuses fake PRED = HEAD" 6 env SMOKE=1 P11_KGB=1 P11_FAKE_PRED=$(git rev-parse HEAD) bash "$S/fly.sh" ens-a-AND
grep -q "ancestor of HEAD" $T/last.out && echo "ok   HEAD-as-fake refused by the ancestor check" || { echo "FAIL HEAD-as-fake not refused by the ancestor check"; bad=$((bad + 1)); }
# exit 4: scratch copies of fly.sh with a missing ensemble.json / checkpoint (refused before pred.inc, never flies)
sed 's#\$R10/ens/\$E/ensemble.json#$R10/ens/$E/missing.json#g' "$S/fly.sh" > $T/fly_noens.sh
sed 's#CKPT=\$L5/seed\${BASH_REMATCH\[1\]}/world-cal.pt#CKPT=$L5/seed${BASH_REMATCH[1]}/missing.pt#' "$S/fly.sh" > $T/fly_nockpt.sh
cmp -s "$S/fly.sh" $T/fly_noens.sh && echo "FAIL noens mutation not applied"; cmp -s "$S/fly.sh" $T/fly_nockpt.sh && echo "FAIL nockpt mutation not applied"
want "fly refuses missing ensemble.json" 4 env SMOKE=1 bash $T/fly_noens.sh ens-a-AND
want "fly refuses missing checkpoint" 4 env SMOKE=1 bash $T/fly_nockpt.sh gru-B-seed0
# exit 9: copy with an unbenchmarked GATE and evaluate replaced by exit 99; needs a real PRED (after T7)
if grep -q '^PRED=NONE$' "$S/pred.inc"; then echo "note latency known-bad deferred (PRED=NONE refuses first)"; else
  sed -e 's#^BENCH=runs/phase06/bench.json; GATE=\$L5/seed0/world-cal.pt#BENCH=runs/phase06/bench.json; GATE=not-benchmarked.pt#'       -e 's#^\$PY -m dreamnav evaluate#exit 99; \#&#' "$S/fly.sh" > $T/fly_lat.sh
  grep -q "GATE=not-benchmarked.pt" $T/fly_lat.sh && grep -q "^exit 99" $T/fly_lat.sh || echo "FAIL latency copy not built"
  want "fly refuses latency gate" 9 env SMOKE=1 bash $T/fly_lat.sh gru-B-seed0
  test -e $SM/fly/gru-B-seed0 && { echo "FAIL latency known-bad left output"; bad=$((bad + 1)); }
fi
test -e $SM/fly/ens-a-AND && { echo "FAIL refusal left $SM/fly/ens-a-AND"; bad=$((bad + 1)); }
want "fly refuses unknown name" 8 bash "$S/fly.sh" ens-a-K3
rm -rf $T
echo "T5 GUARDS: $bad failures"
exit $bad
