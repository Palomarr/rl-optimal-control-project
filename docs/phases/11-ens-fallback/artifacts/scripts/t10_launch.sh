# T10: detached launch of fly_batch.sh t10_names.txt (survives the Claude session; stop with pkill -f 'fly_batch.sh t10' and pkill -f evaluate)
echo "T10 LAUNCH $(date +%H:%M:%S) pid $$" >> ~/p11-logs/batch.out
exec bash fly_batch.sh t10_names.txt > ~/p11-logs/t10.nohup 2>&1
