#!/bin/bash
# Freeze a systemd --user unit at >=HI C package temperature, thaw at <=LO C.
# Usage: thermal_guard.sh <unit> <log> [HI=82] [LO=68]
U=$1; LOG=$2; HI=${3:-82}; LO=${4:-68}; frozen=0
echo "$(date +%T) guard start $U" >> "$LOG"
while systemctl --user is-active --quiet "$U"; do
  t=$(sensors | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4)}')
  if [ $frozen = 0 ] && [ "$t" -ge $HI ]; then systemctl --user freeze "$U" && frozen=1 && echo "$(date +%T) freeze $t" >> "$LOG"; fi
  if [ $frozen = 1 ] && [ "$t" -le $LO ]; then systemctl --user thaw "$U" && frozen=0 && echo "$(date +%T) thaw $t" >> "$LOG"; fi
  sleep 1
done
echo "$(date +%T) guard end" >> "$LOG"
