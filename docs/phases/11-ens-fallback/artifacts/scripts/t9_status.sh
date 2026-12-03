tail -6 ~/p11-logs/batch.out
echo "running: $(pgrep -f 'dreamnav evaluate' | wc -l) evaluate procs"
for n in ens-a-K2 ens-a-K1 ens-c-K2 ens-c-K1; do
  f=~/p11-logs/$n.log; [ -f "$f" ] || { echo "$n: no log"; continue; }
  echo "$n: $(grep -c layout_id "$f") episode lines"
done
