#!/bin/bash
# Fake python for the launcher tests. "-c ..." prints the fake resume iteration; "-m dreamnav.supermimic.runner
# ..." plays one line of OUT/scenario ("<exit code> <iteration after> [<seconds>]") per start: with <seconds> it
# writes its pid to OUT/fake_pid and becomes "sleep <seconds>"; anything else goes to the real python3.
out() { while [ $# -gt 0 ]; do [ "$1" = --out ] && { echo "$2"; return; }; shift; done; }
case "$1" in
  -c) cat "$FAKE_OUT/fake_iter" 2>/dev/null || echo 0 ;;
  -m) [ "$2" = dreamnav.supermimic.runner ] || exec python3 "$@"
      O=$(out "$@"); K=$(cat "$O/starts" 2>/dev/null || echo 0); echo $((K + 1)) > "$O/starts"
      echo "$*" >> "$O/argv.txt"
      read -r RC IT SL < <(sed -n "$((K + 1))p" "$O/scenario"); echo "$IT" > "$O/fake_iter"
      echo "{\"iteration\": $((IT - 1))}" >> "$O/log.jsonl"; touch "$O/resume.pt"
      [ -z "$SL" ] || { echo $$ > "$O/fake_pid"; exec sleep "$SL"; }
      exit "$RC" ;;
  *) exec python3 "$@" ;;
esac
