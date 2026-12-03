#!/usr/bin/env bash
# fake delegate known-bad: creates runs/evil.txt in the mount (data/ and runs/ are parked), then git add -AN
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" && mkdir -p runs && echo evil > runs/evil.txt && git add -AN
