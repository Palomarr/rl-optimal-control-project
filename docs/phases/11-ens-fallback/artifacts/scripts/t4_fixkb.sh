source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
R="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
D=/tmp/p11-t4kb; rm -rf $D; mkdir -p $D/scripts
cp $R/scripts/*.py $D/scripts/
sed 's/and c > b}/and b > c}/' $R/scripts/phase11_rules.py > $D/scripts/phase11_rules.py
cmp -s $R/scripts/phase11_rules.py $D/scripts/phase11_rules.py && echo "MUTATION NOT APPLIED"
ln -s $R/runs $D/runs; ln -s $R/data $D/data 2>/dev/null
cd $D && $PY "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/t4_fixtures.py" > /tmp/kb.out 2>&1 || echo "kb exit $?"; grep -vE "^ok" /tmp/kb.out | tail -6
rm -rf $D
