#!/bin/bash

LOG_DIR="$(dirname $(readlink -f "$0"))"

THRESHOLD=75
DAYS=30

PREV_DISK_UTIL=$(df -h "$LOG_DIR" | awk 'NR==2 {print $5}' | tr -d '%')

while [[ $PREV_DISK_UTIL -gt $THRESHOLD && $DAYS -ge 1 ]]; do
  files_to_remove=$(find "$LOG_DIR" -type f -name "*.log" -mtime +$DAYS)
  open_files=""

  while read -r file; do
    if [[ -z $(lsof -F ft -- "$file" 2>/dev/null) ]]; then
      # File is not open
      :
    else
      open_files+="$file "
    fi
  done <<< "$files_to_remove"

  find "$LOG_DIR" -type f -name "*.log" -mtime +$DAYS ! -path "$open_files" -delete
  DISK_UTIL=$(df -h "$LOG_DIR" | awk 'NR==2 {print $5}' | tr -d '%')

  if [[ $DISK_UTIL -eq $PREV_DISK_UTIL ]]; then
    break
  fi

  PREV_DISK_UTIL=$DISK_UTIL
  DAYS=$((DAYS - 1))
done
