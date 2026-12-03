# T8 step 2: check_flight on each named flight (args: names)
S="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
for NAME in "$@"; do
  R=$(DRY=1 bash "$S/fly.sh" $NAME); CKPT=${R%% | *}; read -r CTRL OFFSET EPISODES OUT EXTRA <<< "${R#* | }"
  PYTHONPATH=. ~/venvs/dreamnav/bin/python "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $EXTRA > /tmp/cf-$NAME.out 2>&1
  echo "$NAME check_flight rc=$? :: $(tail -1 /tmp/cf-$NAME.out | cut -c1-150)"
done
