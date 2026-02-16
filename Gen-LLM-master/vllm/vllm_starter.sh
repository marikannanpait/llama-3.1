#! /bin/bash

DIR=$(dirname $(readlink -f $0))
cd "$DIR" || exit 1

CFG="$DIR/config.sh"

[[ -f "$CFG" ]] && . "$CFG"

while ! eval nvidia-smi > /dev/null 2>&1
do
  sleep 5
done

. env/bin/activate

python -m server \
       --model "$MODEL" \
       --host 0.0.0.0 --port 8889 \
       --served-model-name "${MODEL##*/}" \
       2> "vllm_log_$(date '+%Y-%m-%d').txt" 1> /dev/null
