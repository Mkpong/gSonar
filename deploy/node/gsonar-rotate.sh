#!/bin/sh
# gsonar-rotate — keeps /var/lib/gsonar bounded. Runs every 10 min (systemd timer).
#
# Without this, telemetry grew ~5 GB/day per busy node and filled a 123 GB disk
# in 19 days (DiskPressure evicted the agent and the workloads).
#
# Rules, chosen so no evaluation session ever loses data:
#  1. Per-pod CSVs untouched for 6 h are removed. A running pod's file is
#     written every tick, so it is never idle; kits copy the file to the
#     master at the end of each session, long before 6 h pass.
#  2. A file over its cap is copy-truncated (last 256 MB kept as <file>.1).
#     The agent opens its outputs with O_APPEND, so writing resumes at the new
#     end. Caps sit far above what one session produces (~100 MB/h per pod).
#  3. If / is still over 85 % full, the oldest per-pod CSVs go until it is
#     under 80 %.
set -u
D=/var/lib/gsonar
[ -d "$D" ] || exit 0
GIB=$((1024*1024*1024))

find "$D/pods" -maxdepth 1 -name '*.csv' -mmin +360 -delete 2>/dev/null
find "$D/pods" -maxdepth 1 -name '*.csv.1' -mmin +360 -delete 2>/dev/null

cap() { # file max_bytes
  [ -f "$1" ] || return 0
  sz=$(stat -c %s "$1" 2>/dev/null || echo 0)
  if [ "$sz" -gt "$2" ]; then
    tail -c $((256*1024*1024)) "$1" > "$1.1" && : > "$1"
    logger -t gsonar-rotate "rotated $1 ($sz bytes)"
  fi
}
cap "$D/all.csv" $((20*GIB))
for f in "$D"/pods/*.csv; do cap "$f" $((4*GIB)); done

use() { df --output=pcent / | tail -1 | tr -dc 0-9; }
if [ "$(use)" -gt 85 ]; then
  ls -1tr "$D"/pods/*.csv 2>/dev/null | while read -r f; do
    [ "$(use)" -lt 80 ] && break
    rm -f "$f"; logger -t gsonar-rotate "disk guard removed $f"
  done
fi
