#!/bin/bash
# count_done.sh CELLS_FILE [N_FIRST]: number of finished cells (among the first N_FIRST lines)
f=$1; n=${2:-999999}; c=0
while read l; do o=$(echo "$l" | grep -o -- '--out [^ ]*' | cut -d' ' -f2); [ -f ${KSPACE_ROOT:-.}/$o/metrics.json ] && c=$((c+1)); done < <(head -n $n $f)
echo $c
