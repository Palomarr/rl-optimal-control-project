# T10 status: batch log since the 13:24:53 launch, running evaluate procs, episode lines per running flight log.
sed -n '/T10 LAUNCH 13:24:53/,$p' ~/p11-logs/batch.out
echo "running: $(pgrep -fc 'dreamnav evaluate') evaluate procs"
for n in $(cat "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/t10_names.txt"); do
  f=~/p11-logs/$n.fly.out; [ -f $f ] && echo "$n: $(grep -c layout_id $f) episode lines"
done
