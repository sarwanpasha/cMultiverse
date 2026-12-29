#!/bin/bash
# Run a list of shell commands with bounded concurrency on one exclusive Vista node.
# Usage: pack_run.sh <concurrency> <command-file>
# Each line of command-file is a complete command.
set -eo pipefail
CONC=${1:?concurrency}
CMDS=${2:?command file}
mkdir -p logs
fail=0
running=0
while IFS= read -r cmd || [ -n "$cmd" ]; do
  [ -z "$cmd" ] && continue
  while [ "$running" -ge "$CONC" ]; do
    if ! wait -n; then fail=1; fi
    running=$((running - 1))
  done
  bash -lc "$cmd" &
  running=$((running + 1))
done < "$CMDS"
while [ "$running" -gt 0 ]; do
  if ! wait -n; then fail=1; fi
  running=$((running - 1))
done
exit $fail
