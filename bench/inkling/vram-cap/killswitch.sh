#!/bin/bash
# killswitch.sh <limit MiB> [period s] : kill every compute process on GPU 0 other than the ballast when their
# summed VRAM (nvidia-smi's per-process figure) goes over the limit. Logs every sample's peak to stdout.
# Exit 3 after a kill, so a wrapper can tell a tripped switch from a clean stop.
LIMIT=${1:?limit MiB}; PERIOD=${2:-0.25}
peak=0
while :; do
  sum=0; pids=()
  while IFS=', ' read -r pid mem name; do
    [ -z "$pid" ] && continue
    case "$name" in *ballast*) continue;; esac
    sum=$((sum + mem)); pids+=("$pid")
  done < <(nvidia-smi -i 0 --query-compute-apps=pid,used_memory,process_name --format=csv,noheader,nounits 2>/dev/null)
  if [ "$sum" -gt "$peak" ]; then peak=$sum; echo "$(date -u +%FT%TZ) peak ${peak} MiB (limit ${LIMIT})"; fi
  if [ "$sum" -gt "$LIMIT" ]; then
    echo "$(date -u +%FT%TZ) KILL: ${sum} MiB > ${LIMIT} MiB, pids ${pids[*]}"
    kill -9 "${pids[@]}" 2>/dev/null
    exit 3
  fi
  sleep "$PERIOD"
done
