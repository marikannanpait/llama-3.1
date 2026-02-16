#! /bin/bash
# WARNING: This (user writable script predictably executed by root)
#   is scandalously insecure. As is this whole service. This script
#   is just going with the flow.
# @reboot /home/whisper/whisper_stt/cron_install_driver.sh

action() {
  if ! eval nvidia-smi > /dev/null 2>&1
  then
    cd /tmp && /opt/deeplearning/install-driver.sh
  fi
}

if (( EUID != 0))
then
  echo "$0: Not root" 1>&2
  exit 10
fi

! [[ -e /proc/self/fd/100 ]] || exit 11

exec 100> "/tmp/nvidia_driver_install-$EUID.lock" || exit 12
flock 100 || exit 13

action 100>&-
