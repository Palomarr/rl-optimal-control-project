source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T11 static gates (plan T11 step 3): diff scope, ast_same, check_ranges, port grep (+ known-bad), status.
set +e
echo "diff stat: $(git diff 26e10d8 --stat -- dreamnav/ | tail -1)"
$PY "$S/ast_same.py" 3895c50 dreamnav/config.py EnvConfig config_dict save_json; echo "AST config rc=$?"
$PY "$S/ast_same.py" 3895c50 dreamnav/evaluate.py validate_config step_row ece reliability evaluate_world; echo "AST evaluate rc=$?"
$PY "$S/ast_same.py" 3895c50 dreamnav/route_subgoals.py RouteSubgoalController; echo "AST route rc=$?"
$PY "$S/ast_same.py" 3895c50 dreamnav/planner.py observe_transition; echo "AST planner rc=$?"
$PY scripts/check_ranges.py data --retired data/flights > /tmp/p11-ranges.log 2>&1; echo "check_ranges rc=$? ($(tail -1 /tmp/p11-ranges.log))"
PAT='^\+.*(localhost|127\.0\.0\.1|port=|\.bind\(|http\.server)'
echo "port grep (real): [$(git diff 26e10d8 -- dreamnav scripts | grep -nE "$PAT")]"
echo "port grep (known-bad): [$(printf '+    app.run(port=5000)\n' | grep -nE "$PAT")]"
echo "status: [$(git status --short | tr '\n' ' ')]"
