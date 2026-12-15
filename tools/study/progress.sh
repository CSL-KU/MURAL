#!/bin/bash
# One-shot progress view for the MURAL / mural_plus calibration chain.
#
#   ./study/progress.sh          # summary + ETA now
#   watch -n 10 ./study/progress.sh
#   ./study/progress.sh -f       # follow the active log (filtered)
#
# Reads only; safe while a calibration or sweep is running.
set -uo pipefail
cd "$(dirname "$0")/.."

LOGS=(study/runme_calib.log study/runme_plus.log study/runme_sweep.log)
STATE=/tmp/opencode/calib_progress.state

active=""
for f in "${LOGS[@]}"; do
  [ -f "$f" ] || continue
  if [ -z "$active" ] || [ "$f" -nt "$active" ]; then active="$f"; fi
done
if [ -z "$active" ]; then echo "no calibration log yet"; exit 0; fi

if [ "${1:-}" = "-f" ]; then
  echo "following $active (progress + errors)"
  tail -n 20 -f "$active" | grep --line-buffered -aE \
    "eligibility \[|canonical \[|merge [0-9]|tail table|action space|wrote |Traceback|Error|error|CUDA out of memory"
  exit 0
fi

# Phase = latest marker in the log
marker_line() { grep -an "$1" "$active" 2>/dev/null | tail -1 | cut -d: -f1; }
le=$(marker_line "eligibility \\[")
lt=$(marker_line "shape tables for merge points")
lm=$(marker_line "merge [0-9]")
ll=$(marker_line "tail table")
lc=$(marker_line "canonical \\[")
lw=$(marker_line "^wrote ")
last=0; phase="startup / engine build"
for pair in "$le:eligibility" "$lt:suffix tables" "$lm:suffix tables" \
            "$ll:tail table" "$lc:canonical pass" "$lw:done"; do
  ln=${pair%%:*}; name=${pair#*:}
  if [ -n "$ln" ] && [ "$ln" -gt "$last" ]; then last=$ln; phase=$name; fi
done

echo "=== calibration progress  $(date +%H:%M:%S) ==="
echo "log   : $active"
echo "phase : $phase"
case "$active" in
  *runme_calib.log) echo "run   : MURAL per-resolution timing calibration" ;;
  *runme_plus.log)  echo "run   : mural_plus calibration" ;;
  *runme_sweep.log) echo "run   : deadline sweep" ;;
esac

# progress counter of the current phase only
total=""; count=""; pass=""
case "$phase" in
  eligibility) last_prog=$(grep -aoE "eligibility \[[0-9]+/[0-9]+\]" "$active" | tail -1) ;;
  "canonical pass") last_prog=$(grep -aoE "canonical \[[0-9]+/[0-9]+\]" "$active" | tail -1) ;;
  *) last_prog="" ;;
esac
if [ -n "$last_prog" ]; then
  pass=$phase
  nums=${last_prog#*[}; nums=${nums%]}
  count=${nums%%/*}; total=${nums##*/}
fi
if [ -z "$pass" ] && [ "$phase" = "startup / engine build" ]; then
  m=$(grep -aoE "Calibrating resolution [0-9]+" "$active" | tail -1)
  if [ -n "$m" ]; then pass="mural-res"; count=$(( ${m##* } + 1 )); total=6; fi
fi

now=$(date +%s)
if [ -n "$pass" ]; then
  pct=$(awk -v c="$count" -v t="$total" 'BEGIN{printf "%.1f", 100*c/t}')
  echo "step  : $count/$total  (${pct}%)"
  prev=""
  [ -f "$STATE" ] && prev=$(cat "$STATE")
  echo "$now $count $total $active $pass" > "$STATE"
  if [ -n "$prev" ]; then
    read -r pt pc ptot plog ppass <<< "$prev"
    if [ "$plog" = "$active" ] && [ "$ppass" = "$pass" ] \
       && [ "$count" -gt "$pc" ] && [ "$now" -gt "$pt" ]; then
      read -r rate rem last <<< "$(awk -v a="$count" -v b="$pc" -v t="$total" \
        -v s="$now" -v p="$pt" 'BEGIN{
          r=(a-b)/(s-p); l=(s-p)/(a-b);
          e=(r>0)? int((t-a)/r/60) : -1;
          printf "%.3f %d %.1f", r, e, l }')"
      echo "rate  : ${rate} steps/s (~${last}s/step)   ETA ${rem} min"
    fi
  fi
fi

if [ "$phase" = "suffix tables" ]; then
  lastrow=$(grep -aoE "merge [0-9]+: row [0-9]+/[0-9]+" "$active" | tail -1)
  [ -n "$lastrow" ] && echo "step  : $lastrow"
fi

echo "--- milestones ---"
grep -aE "canonical frames|action space|merge [0-9]|tail table|wrote |Traceback|Error" "$active" \
  | tail -6

echo "--- last lines ---"
grep -avE "^\[|Warning|UserWarning|_C\._jit|warn|^$" "$active" | tail -3

n=$(sg docker -c 'docker ps -q --filter ancestor=mural:jp72-orin' 2>/dev/null | grep -vc d18ddeb91f6e)
echo "--- gpu ---"
echo "mural containers: ${n:-?}"
timeout 2 tegrastats --interval 500 2>/dev/null | tail -1 \
  | grep -oE "GR3D_FREQ [0-9]+%|RAM [0-9]+/[0-9]+MB" | tr '\n' ' '
echo
