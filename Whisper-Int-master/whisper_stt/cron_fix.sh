#! /bin/bash
# @reboot /home/whisper/whisper_stt/cron_fix.sh

set -eo pipefail

tmp=$(mktemp crontab_fixer.tmp.XXXXX)

trap "rm -f $tmp" EXIT

crontab -l | grep -v run_diagnostic_tool.sh > "$tmp"
crontab "$tmp"
