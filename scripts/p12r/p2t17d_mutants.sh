#!/usr/bin/env bash
# Phase 12r Part 2 T17 final_fly mutants (Claude). Each mutant must turn at least one test red. Run from Git Bash.
# MUT_ROOT=<dir holding scripts/p12r/{final_fly,final_part2}.py and tests/test_sm_final_fly.py> runs it on a copy
# outside the repo (dreamnav is then imported from the repo).
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
WREPO="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
cd "${MUT_ROOT:-$REPO}" || exit 2
M=scripts/p12r/final_fly.py
T=tests/test_sm_final_fly.py
KD=$(mktemp -d); cp "$M" "$KD/m.py"
restore() { cp "$KD/m.py" "$M"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() {
  if [ -n "$MUT_ROOT" ]; then
    MSYS_NO_PATHCONV=1 wsl -e bash -lc "cd '$(wsl -e wslpath -a "$(pwd -W)")' && PYTHONPATH='$WREPO' /home/palomar/venvs/dreamnav/bin/python -m pytest -p no:cacheprovider $*" 2>&1
  else
    MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '$WREPO/scripts/p12r/pytest.sh' $*" 2>&1
  fi
}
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
mutant ids_old_span      'range(1430000, 1430150)' 'range(1420000, 1420150)'
mutant ids_short         'range(1430000, 1430150)' 'range(1430000, 1430149)'
mutant seeds_two         'SEEDS = (0, 1, 2)' 'SEEDS = (0, 1)'
mutant picks_order       'PICKS = ("final", "best_on_c", "median_of_last3")' 'PICKS = ("final", "median_of_last3", "best_on_c")'
mutant s_arms_swap       '(("S-mlp", "mlp"), ("S-gru", "gru"))' '(("S-mlp", "gru"), ("S-gru", "mlp"))'
mutant p_ckpt_digits     'P_CKPT = re.compile(r"ckpt-\d{12}")' 'P_CKPT = re.compile(r"ckpt-\d+")'
mutant files_s_actor     '"s": ("actor.pt", "meta.json")' '"s": ("meta.json",)'
mutant files_s_meta      '"s": ("actor.pt", "meta.json")' '"s": ("actor.pt",)'
mutant files_ppo_zip     '"ppo": ("ppo.zip", "vecnormalize.pkl")' '"ppo": ("vecnormalize.pkl",)'
mutant files_ppo_norm    '"ppo": ("ppo.zip", "vecnormalize.pkl")' '"ppo": ("ppo.zip",)'
mutant write_no_mkdir    '    path.parent.mkdir(parents=True, exist_ok=True)' '    pass'
mutant t_s_seeds         '        for s in seeds:
            select = ' '        for s in SEEDS:
            select = '
mutant t_gpu_seeds       '    for s in seeds:
        run = runs' '    for s in SEEDS:
        run = runs'
mutant t_sim_seeds       '    for s in seeds:
        out.append({"arm": "P-sim"' '    for s in SEEDS:
        out.append({"arm": "P-sim"'
mutant t_label_final     '"label": select[pick],' '"label": select["final"],'
mutant t_dir_final       '/ select[pick]), "kind": "s"})' '/ select["final"]), "kind": "s"})'
mutant t_s_kind          '/ select[pick]), "kind": "s"})' '/ select[pick]), "kind": "ppo"})'
mutant t_ppo_snap        'run = runs / f"ppo-s{s}"' 'run = runs / f"ppo-snap-s{s}"'
mutant t_ppo_match       'P_CKPT.fullmatch(d.name))' 'P_CKPT.match(d.name))'
mutant t_ppo_no_isdir    'if d.is_dir() and P_CKPT' 'if P_CKPT'
mutant t_ppo_first_label '"label": saves[-1],' '"label": saves[0],'
mutant t_ppo_first_dir   '"dir": str(run / saves[-1]), "kind": "ppo"})' '"dir": str(run / saves[0]), "kind": "ppo"})'
mutant t_ppo_empty       '        if not saves:' '        if False:'
mutant t_ppo_pick        '"pick": "final", "label": saves[-1],' '"pick": "best_on_c", "label": saves[-1],'
mutant t_ppo_kind        '"dir": str(run / saves[-1]), "kind": "ppo"})' '"dir": str(run / saves[-1]), "kind": "s"})'
mutant t_psim_dir        '/ f"psim-s{s}" / "ckpt-final"), "kind": "ppo"})' '/ f"psim-s{s}" / "ckpt-t020"), "kind": "ppo"})'
mutant t_psim_kind       '/ "ckpt-final"), "kind": "ppo"})' '/ "ckpt-final"), "kind": "s"})'
mutant t_psim_label      '"pick": "final", "label": "ckpt-final",' '"pick": "final", "label": "ckpt-t020",'
mutant t_no_files_check  'if not (Path(t["dir"]) / name).is_file():' 'if False:'
mutant cs_no_twice       '        if key in have:
            raise' '        if False:
            raise'
mutant cs_no_key         'if key[:3] not in labels or r["sim"] not in SIMS or' 'if r["sim"] not in SIMS or'
mutant cs_no_sim         'if key[:3] not in labels or r["sim"] not in SIMS or' 'if key[:3] not in labels or'
mutant cs_gpusim_picks   'or (r["sim"] == "gpusim" and r["pick"] != "final"):' 'or False:'
mutant cs_no_label       '        if r["label"] != labels[key[:3]]:' '        if False:'
mutant cs_no_lids        '        if list(r["lids"]) != list(lids):' '        if False:'
mutant cs_lids_len       '        if list(r["lids"]) != list(lids):' '        if len(r["lids"]) != len(lids):'
mutant cs_lids_sorted    '        if list(r["lids"]) != list(lids):' '        if sorted(r["lids"]) != sorted(lids):'
mutant cs_have_empty     '        have[key] = r
    return have' '        pass
    return have'
mutant fly_s_file        'Path(__file__).with_name("launch_gate.py")' 'Path(__file__).with_name("select_part2.py")'
mutant fly_s_no_float    'fly_course(ckpt_dir, lid)
    return {"gp": float(f["gp"]), "outcome": f["outcome"]}' 'fly_course(ckpt_dir, lid)
    return {"gp": f["gp"], "outcome": f["outcome"]}'
mutant fly_s_keep_all    'fly_course(ckpt_dir, lid)
    return {"gp": float(f["gp"]), "outcome": f["outcome"]}' 'fly_course(ckpt_dir, lid)
    return f'
mutant fly_ppo_threads   '    torch.set_num_threads(1)' '    torch.set_num_threads(2)'
mutant fly_ppo_nothreads '    torch.set_num_threads(1)' '    pass'
mutant fly_ppo_scenario  '[lid], EnvConfig(scenario="challenge"))[0]' '[lid], EnvConfig())[0]'
mutant fly_ppo_last      '[lid], EnvConfig(scenario="challenge"))[0]' '[lid], EnvConfig(scenario="challenge"))[-1]'
mutant fly_ppo_no_float  '[0]
    return {"gp": float(f["gp"]), "outcome": f["outcome"]}' '[0]
    return {"gp": f["gp"], "outcome": f["outcome"]}'
mutant fly_kind_swap     'if kind == "s" else fly_ppo' 'if kind != "s" else fly_ppo'
mutant fl_always_pool    '    if workers <= 1:' '    if workers < 0:'
mutant fl_never_pool     '    if workers <= 1:' '    if workers <= 3:'
mutant fl_fork           'mp.get_context("spawn")' 'mp.get_context("fork")'
mutant fl_pool_size      '.Pool(workers) as pool:' '.Pool(2) as pool:'
mutant fl_chunk          'pool.map(_fly, jobs, chunksize=1)' 'pool.map(_fly, jobs, chunksize=4)'
mutant pool_not_list     'pool = build_pool(list(lids))' 'pool = build_pool(lids)'
mutant pool_no_order     '    if [int(i) for i in pool.ids] != list(lids):' '    if False:'
mutant ss_hidden         'MultiEncoderAE(hidden=tuple(cfg["actor_hidden"]))' 'MultiEncoderAE()'
mutant ss_no_load        '    actor.load_state_dict(torch.load(Path(ckpt_dir) / "actor.pt", map_location="cpu", weights_only=True))' '    pass'
mutant ss_no_eval        'actor = actor.to(device).eval()' 'actor = actor.to(device)'
mutant ss_dtype          'getattr(torch, cfg["dtype"]),' 'torch.float32,'
mutant ss_device         '                       torch.device(device))' '                       device)'
mutant ss_scenario       'EnvConfig(scenario="challenge"), getattr' 'EnvConfig(), getattr'
mutant sp_device         'PPO.load(Path(ckpt_dir) / "ppo.zip", device=device)' 'PPO.load(Path(ckpt_dir) / "ppo.zip", device="cpu")'
mutant sp_dtype          'torch.float32, ppo.device)' 'torch.float64, ppo.device)'
mutant sp_score_device   'torch.float32, ppo.device)' 'torch.float32, device)'
mutant sp_scenario       'EnvConfig(scenario="challenge"), torch.float32' 'EnvConfig(), torch.float32'
mutant sp_norm           'score_actor(ppo_actor(ppo, norm),' 'score_actor(ppo_actor(ppo, None),'
mutant m_sim_choices     'p.add_argument("--sim", required=True, choices=SIMS)' 'p.add_argument("--sim", required=True)'
mutant m_sim_default     'p.add_argument("--sim", required=True, choices=SIMS)' 'p.add_argument("--sim", default="gpusim", choices=SIMS)'
mutant m_psim_default    'p.add_argument("--psim-train", default="runs/phase12/train")' 'p.add_argument("--psim-train", default="runs/phase12/c")'
mutant m_workers_default 'p.add_argument("--workers", type=int, default=24)' 'p.add_argument("--workers", type=int, default=8)'
mutant m_device_default  'p.add_argument("--device", default="cuda")' 'p.add_argument("--device", default="cpu")'
mutant m_courses_default 'or list(FINAL_IDS)' 'or list(FINAL_IDS[:50])'
mutant m_no_check        'have = check_stored(rows, want, lids)' 'have = {(r["arm"], r["seed"], r["pick"], r["sim"]): r for r in rows}'
mutant m_no_gate         '        if missing:' '        if False:'
mutant m_gate_finals     'missing = [t for t in want if (t["arm"]' 'missing = [t for t in want if t["pick"] == "final" and (t["arm"]'
mutant m_gate_sim        '"pybullet") not in have]' '"gpusim") in have]'
mutant m_gpusim_all      'todo = [t for t in want if t["pick"] == "final"]' 'todo = list(want)'
mutant m_no_skip         '        if key in have:
            continue' '        if False:
            continue'
mutant m_no_twin         '        if twin is not None:' '        if False:'
mutant m_twin_no_arm     'if (r["arm"], r["seed"], r["sim"], r["label"])
                     == (t["arm"], t["seed"], a.sim, t["label"])' 'if (r["seed"], r["sim"], r["label"])
                     == (t["seed"], a.sim, t["label"])'
mutant m_twin_no_seed    'if (r["arm"], r["seed"], r["sim"], r["label"])
                     == (t["arm"], t["seed"], a.sim, t["label"])' 'if (r["arm"], r["sim"], r["label"])
                     == (t["arm"], a.sim, t["label"])'
mutant m_twin_no_sim     'if (r["arm"], r["seed"], r["sim"], r["label"])
                     == (t["arm"], t["seed"], a.sim, t["label"])' 'if (r["arm"], r["seed"], r["label"])
                     == (t["arm"], t["seed"], t["label"])'
mutant m_twin_no_label   'if (r["arm"], r["seed"], r["sim"], r["label"])
                     == (t["arm"], t["seed"], a.sim, t["label"])' 'if (r["arm"], r["seed"], r["sim"])
                     == (t["arm"], t["seed"], a.sim)'
mutant m_twin_how        'f"copied from {twin['"'"'pick'"'"']}"' '"flown"'
mutant m_sim_branch      '        elif a.sim == "pybullet":' '        elif a.sim != "pybullet":'
mutant m_workers_nocap   'min(a.workers, len(lids)))' 'a.workers)'
mutant m_flights_kind    'flown = flights(t["kind"], t["dir"],' 'flown = flights("s", t["dir"],'
mutant m_pool_each       'pool = make_pool(lids) if pool is None else pool' 'pool = make_pool(lids)'
mutant m_score_kind      '(score_s if t["kind"] == "s" else score_ppo)' '(score_ppo if t["kind"] == "s" else score_s)'
mutant m_score_device    '(t["dir"], pool, a.device)' '(t["dir"], pool, "cuda")'
mutant m_score_no_float  '[float(g) for g in score["gp"]], list(score["outcome"]), "flown"' 'list(score["gp"]), list(score["outcome"]), "flown"'
mutant m_score_outcome   '[float(g) for g in score["gp"]], list(score["outcome"]), "flown"' '[float(g) for g in score["gp"]], score["outcome"], "flown"'
mutant m_row_gp_max      '"gp": sum(gps) / len(gps),' '"gp": max(gps),'
mutant m_row_sim         '"sim": a.sim, "label": t["label"],' '"sim": "pybullet", "label": t["label"],'
mutant m_row_lids        '"lids": lids, "gps": gps,' '"lids": list(FINAL_IDS), "gps": gps,'
mutant m_have_no_update  '        have[key] = row' '        pass'
mutant m_write_at_end    '        _write(final, {"rows": rows})' '        if t is todo[-1]:
            _write(final, {"rows": rows})'
mutant m_print_success   "outcomes.count('success')" "outcomes.count('timeout')"
mutant m_print_total     'print(f"FINAL {a.sim} rows {done}/{len(todo)}", flush=True)' 'print(f"FINAL {a.sim} rows {done}/{len(want)}", flush=True)'
mutant m_code            '    return 0


if __name__' '    return 1


if __name__'
restore
echo "restored: $(PT $T | grep -oE '[0-9]+ passed')"
exit $fail
