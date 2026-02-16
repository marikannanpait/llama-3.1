#! /bin/bash

export LC_ALL=C.UTF-8
export LANG=C.UTF-8

DIR=$(dirname $(readlink -f $0))
cd "$DIR"

[[ -e config.sh ]] && . config.sh

MODEL_TYPE=${MODEL_TYPE:-large-v3-turbo}
MODEL=${MODEL:-whisper-large-v3-turbo-ct2}

while ! eval nvidia-smi > /dev/null 2>&1
do
  sleep 5
done

. env/bin/activate

# NOTE: this makes intent faster on lambda gpu
PYTORCH_PATH=/usr/lib/python3/dist-packages/torch/lib
if [[ -d "$PYTORCH_PATH" ]]
then
  export LD_LIBRARY_PATH="$PYTORCH_PATH:$LD_LIBRARY_PATH"
fi

exec python threadingserver.py --model "$MODEL_TYPE" --whisper_backend fast --intent_backend fast --api_limit 100 --max_batch 15  --fast_modeldir "$MODEL"
