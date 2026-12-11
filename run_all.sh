#!/usr/bin/env bash
# Every experiment, in the order the README gives them: the five that train, then the two that
# read what those saved. Arguments are passed on to every script; with none, each runs at full
# size with all of its seeds. A run already saved is skipped, and the two reading scripts make
# their tables again from what is saved, so the script can be run again after it was stopped.
# beta2_sweep.py runs seeds 0, 1 and 2 only, so --seeds takes those here; for the other seeds, run
# the other scripts one by one.
set -euo pipefail
cd "$(dirname "$0")"
scripts=(gap_decides remove_the_excess weaker_second_lesson without_adam beta2_sweep
         excess_and_decay write_ratio_law)
# Each script reads the arguments first and trains nothing: a seed that one of them does not run
# stops everything here, before the first run.
for script in "${scripts[@]}"; do
    python "experiments/$script.py" "$@" --help > /dev/null
done
for script in "${scripts[@]}"; do
    python "experiments/$script.py" "$@"
done
