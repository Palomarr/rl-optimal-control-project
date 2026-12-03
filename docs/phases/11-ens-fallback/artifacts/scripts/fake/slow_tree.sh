#!/usr/bin/env bash
# fake delegate for the trap test: spawns a grandchild that would outlive a plain kill
sleep 120 &
sleep 121
