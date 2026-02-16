#! /bin/bash

export LC_ALL=C.UTF-8
export LANG=C.UTF-8

# Use nvm configured nodejs version even when started from service
[[ -e ~/.bashrc ]] && . ~/.bashrc

now="$(date --iso-8601=seconds)"
log_prefix="server"
port_base=7084

DIR=$(dirname $(readlink -f $0))
cd "$DIR"

# Fixing node provider, this is needed on Lambda instances
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"

for i in "$DIR/$log_prefix"*.log
do
  mv "$i" "$DIR/logs/$(basename $i .log)-$now.log"
  find "$DIR/logs/"* -mtime +60 -exec rm {} \;
done

export PATH="$PATH:/opt/conda/bin"
export NODE_OPTIONS=--openssl-legacy-provider

[[ -e noconfig ]] || ./config_gen.sh
exec node index.js "$port_base" >> "$log_prefix-all.log" 2>&1
