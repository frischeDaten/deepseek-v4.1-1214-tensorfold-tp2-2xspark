#!/usr/bin/env bash
# kit_bench_rows.sh — the rows of bertholomus' v0.7.5 README table, run with the recipe's own client
# (tools/kit_bench.py, Apache-2.0) against this lane, up to its 8 streams.
# Env: RECIPE (the recipe checkout, default ./recipe), BASE (default http://127.0.0.1:8000), OUT (default results/kit_bench)
set -u; RECIPE=$(cd "${RECIPE:-recipe}" && pwd); K="python3 $RECIPE/tools/kit_bench.py --base ${BASE:-http://127.0.0.1:8000} --model deepseek-v4.1-flash"
O=${OUT:-results/kit_bench}; mkdir -p $O; cd $O
r(){ n=$1; shift; echo "$(date -Is) row $n: $*"; $K "$@" --out rows-$n.json > rows-$n.log 2>&1; echo "$(date -Is) row $n rc=$?"; }
r 1 decode --set a --tokens 512 --reps 3
r 2 decode --set b --tokens 384 --reps 3
r 3 concurrent --streams 2,4 --tokens 256 --set b --reps 9
r 4 sustained --streams 4 --tokens 256 --set b --seconds 90
r 7 sustained --streams 8 --tokens 256 --set b --seconds 90
r 5 prefill --lengths 8192,32768,65536,131072 --reps 3 --fixed-words
r 6 depth --lengths 131072,131072,131072 --tokens 256 --seed 1023
echo "$(date -Is) done"
