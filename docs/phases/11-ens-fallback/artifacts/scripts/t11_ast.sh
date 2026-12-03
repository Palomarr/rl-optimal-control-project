source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T11: the plan's bare `observe_transition` is a method; ast_same keys methods as Class.method (T1 extension).
set +e
$PY "$S/ast_same.py" 3895c50 dreamnav/planner.py CEMPlanner.observe_transition; echo "AST planner rc=$?"
$PY "$S/ast_same.py" 3895c50 dreamnav/planner.py CEMPlanner.act; echo "known-bad act rc=$? (expect 1)"
