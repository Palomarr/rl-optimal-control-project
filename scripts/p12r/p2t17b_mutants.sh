#!/usr/bin/env bash
# Phase 12r Part 2 T17 score_snaps mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# Each mutant runs the whole test file; killed = at least one test fails. The module is restored from a copy outside the repo.
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
M=scripts/p12r/score_snaps.py
T=tests/test_sm_score_snaps.py
KD=$(mktemp -d); cp "$M" "$KD/m.py"
restore() { cp "$KD/m.py" "$M"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' $*" 2>&1; }
fail=0
apply() {  # file old new [old new ...]: fixed strings, each must occur exactly once when applied
  python - "$@" <<'PY'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8", newline="").read()
for old, new in zip(pairs[::2], pairs[1::2]):
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="").write(s)
PY
}
mutant() {  # name, old, new [old new ...]
  local name=$1; shift
  restore
  apply "$M" "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed")
  if echo "$out" | grep -qE "^FAILED|^ERROR"; then echo "killed   $name -> $(echo "$out" | grep -cE '^FAILED|^ERROR') red"
  else echo "SURVIVED $name"; fail=1; fi
}
mutant env_default       'ENV = EnvConfig(scenario="challenge")' 'ENV = EnvConfig()'
mutant snap_digits       'SNAP = re.compile(r"snap-\d{6}")' 'SNAP = re.compile(r"snap-\d+")'
mutant ckpt_as_snap      'CKPT = re.compile(r"ckpt-\d{6}")' 'CKPT = re.compile(r"snap-\d{6}")'
mutant fullmatch_match   'pattern.fullmatch(d.name)' 'pattern.match(d.name)'
mutant fullmatch_search  'pattern.fullmatch(d.name)' 'pattern.search(d.name)'
# no_isdir (drop `d.is_dir() and`) is an equivalent mutant: a plain file cannot hold actor.pt, so the next check rejects it.
mutant no_actor_check    ' and (d / "actor.pt").is_file()]' ']'
mutant unsorted_reverse  'return sorted(found, key=lambda d: d.name)' 'return sorted(found, key=lambda d: d.name, reverse=True)'
mutant cfg_no_meta_check '        if meta.is_file():
            return' '        if True:
            return'
mutant cfg_whole_meta    'encoding="utf-8"))["cfg"]' 'encoding="utf-8"))'
mutant cfg_no_stop       '    raise SystemExit(f"no ckpt-NNNNNN/meta.json under {run}")' '    return {}'
mutant cfg_stop_text     'no ckpt-NNNNNN/meta.json under' 'nothing under'
mutant hidden_default    'MultiEncoderAE(hidden=tuple(cfg["actor_hidden"]))' 'MultiEncoderAE()'
mutant no_load           '    actor.load_state_dict(torch.load(Path(d) / "actor.pt", map_location="cpu", weights_only=True))
' ''
mutant train_mode        'actor.to(device).eval()' 'actor.to(device).train()'
mutant dtype_fixed       'getattr(torch, cfg["dtype"])' 'torch.float32'
mutant device_string     'config, getattr(torch, cfg["dtype"]), torch.device(device))' 'config, getattr(torch, cfg["dtype"]), device)'
mutant snaps_use_ckpts   '    for d in dirs(run, SNAP):' '    for d in dirs(run, CKPT):'
mutant no_skip           '        if target.exists():
            continue
' ''
mutant direct_write      '        tmp.write_text(json.dumps(score), encoding="utf-8")
        os.replace(tmp, target)' '        target.write_text(json.dumps(score), encoding="utf-8")'
mutant tmp_name          'tmp = d / "score.json.tmp"' 'tmp = d / "score.tmp"'
mutant json_indent       'tmp.write_text(json.dumps(score), encoding="utf-8")' 'tmp.write_text(json.dumps(score, indent=1), encoding="utf-8")'
mutant snap_log          'log(f"SNAP {d.name} gp_mean={score['"'"'gp_mean'"'"']:.4f}")' 'log(f"SNAP {d.name}")'
mutant done_not_appended '        done.append(d.name)
    return done' '    return done'
mutant snaps_ignore_cfg  '        score = score_dir(d, cfg, pool, config, device)
        tmp' '        score = score_dir(d, cfg, pool, ENV, device)
        tmp'
mutant verify_ignore_cfg '        new = score_dir(d, cfg, pool, config, device)' '        new = score_dir(d, cfg, pool, ENV, device)'
mutant verify_all_dirs   'saves = [d for d in dirs(run, CKPT) if (d / "score.json").is_file()]' 'saves = dirs(run, CKPT)'
mutant verify_on_snaps   'saves = [d for d in dirs(run, CKPT) if' 'saves = [d for d in dirs(run, SNAP) if'
mutant verify_no_limit   'for d in saves[:limit]:' 'for d in saves:'
mutant verify_min_diff   'diff = max(abs(a - b)' 'diff = min(abs(a - b)'
mutant verify_signed     'max(abs(a - b) for a, b in zip' 'max((b - a) for a, b in zip'
mutant verify_same_gp    'rows.append({"label": d.name, "same": old == new,' 'rows.append({"label": d.name, "same": old["gp"] == new["gp"],'
mutant verify_same_true  'rows.append({"label": d.name, "same": old == new,' 'rows.append({"label": d.name, "same": True,'
mutant verify_log        'same={old == new} max_gp_diff={diff:.3g}")' 'same={old == new}")'
mutant verify_writes     '        rows.append({"label"' '        (d / "score.json").write_text(json.dumps(new), encoding="utf-8")
        rows.append({"label"'
mutant main_pool_file    'pool = LayoutPool.load(a.score_pool) if a.score_pool else build_pool(list(cfg["score_ids"]))' 'pool = build_pool(list(cfg["score_ids"]))'
mutant main_pool_ids     'build_pool(list(cfg["score_ids"]))' 'build_pool(list(cfg["train_ids"]))'
mutant main_device       'p.add_argument("--device", default="cuda")' 'p.add_argument("--device", default="cpu")'
mutant main_verify_gate  '    if a.verify > 0:' '    if a.verify > 5:'
mutant main_verify_limit 'rows = verify(a.run, pool, ENV, a.device, limit=a.verify)' 'rows = verify(a.run, pool, ENV, a.device)'
mutant main_verify_count 'same = sum(1 for r in rows if r["same"])' 'same = len(rows)'
mutant main_empty_ok     'return 0 if rows and same == len(rows) else 1' 'return 0 if same == len(rows) else 1'
mutant main_verify_code  'return 0 if rows and same == len(rows) else 1' 'return 0'
mutant main_verify_print '        print(f"VERIFY {same}/{len(rows)} identical")
' ''
mutant main_snaps_print  'print(f"SNAPS scored {len(done)}")' 'print(f"SNAPS scored")'
mutant main_snaps_env    'done = score_snaps(a.run, pool, ENV, a.device)' 'done = score_snaps(a.run, pool, device=a.device)'
restore
echo "restored: $(PT $T | grep -oE '[0-9]+ passed')"
exit $fail
