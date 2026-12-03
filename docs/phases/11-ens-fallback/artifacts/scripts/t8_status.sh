tail -6 ~/p11-logs/batch.out
echo "running: $(pgrep -f 'dreamnav evaluate' | wc -l) evaluate procs"
for n in ens-a-D0 ens-c-D0 ens-a-FB ens-c-FB gru-ens-D0; do
  f=~/p11-logs/$n.log; [ -f "$f" ] || { echo "$n: no log"; continue; }
  echo "$n: $(grep -c layout_id "$f") episode lines"
done
