#! /bin/bash

if ! which jq >/dev/null 2>&1
then
  echo "jq missing, apt-get install -y jq"
  exit 1
fi

function usage_exit {
  echo "$0 <input-fn>" >&2
  exit 2
}

[[ -n "$1" ]] || usage_exit

jq -c '.[]' "$1"
