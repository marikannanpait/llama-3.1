#! /bin/bash

DIR=$(dirname $(readlink -f $0))
cd "$DIR" || exit 1

eval "$(/opt/conda/bin/conda shell.bash hook)"
conda activate "$DIR/env"
export PATH="$DIR/env/bin/:$PATH"

[[ -z "$1" ]] && exit 1

generative_training/scripts/conv2sharegpt.sh "round$1" E_MIX llama-3_1_tokenizer
