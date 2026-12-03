source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc"
# Phase 11 header = phase 10 header.inc (p08 header + G9/G10/R10/R8W/S8/S9) plus the phase 11 names.
G9=~/dreamnav-golden/p09; R8W=runs/phase08/world
S9='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09'
S8='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'
G10=~/dreamnav-golden/p10; G11=~/dreamnav-golden/p11; R10=runs/phase10; R11=runs/phase11
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11'; S10='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10'
EA="$TF6/tf-small/seed0/world-cal.pt $TF6/tf-small/seed1/world-cal.pt $TF6/tf-small/seed2/world-cal.pt"
EC="$R10/world/tf-small/seed6/world-cal.pt $R10/world/tf-small/seed7/world-cal.pt $R10/world/tf-small/seed8/world-cal.pt"
GE="$L5/seed0/world-cal.pt $L5/seed1/world-cal.pt $L5/seed2/world-cal.pt"
# parking guard: never train, fly or score while data/ or runs/ is parked
for d in data runs; do
  [ -e /mnt/c/Users/Palomar/p11-parked/$d ] && { echo "p11-parked/$d exists: run _scripts/p11/unpark.sh"; exit 7; }
  [ -d $d ] || { echo "$d/ missing from the repo: run _scripts/p11/unpark.sh"; exit 7; }
done
