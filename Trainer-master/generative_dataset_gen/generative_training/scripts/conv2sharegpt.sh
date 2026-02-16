#! /bin/bash

set -eo pipefail

OUTDIR=$1
SYSMODE=$2
TOK=$3

[[ -z "$OUTDIR" ]] && exit 1
[[ -z "$SYSMODE" ]] && exit 2
[[ -z "$TOK" ]] && exit 3

echo "conv to sharegpt"
for i in pcs pcs/app_exports pcs/app_exports/atypical pcs/fareez pcs/aci-bench \
         pcs/gpt pcs/misnamed pcs/app_exports/multi
do
  python3 generative_training/scripts/conv_conv.py --datadir "generative_training/$i" --outdir "$OUTDIR/$i" --mode pcs --outmode json
  # change E_123
  python3 generative_training/scripts/system_modder.py --datadir "$OUTDIR/$i/" --datatype sharegpt --file_extension json --sysmode "$SYSMODE" --sysfile generative_training/pcs/system/sysmod.csv --outdir "$OUTDIR/out/" --rephrase true --rephrasefile generative_training/pcs/system/sysmod_alternatives.csv
done

# fatten
echo "fatten"
python3 generative_training/scripts/dset_fatter.py --datadir "$OUTDIR/out/$SYSMODE" --outdir "$OUTDIR/out/fat" --filetype json

# infused
mkdir "$OUTDIR/process"
echo "copying infused files"
cp "generative_training/pcs/infused/"* "$OUTDIR/process/"

# pregenerated
cp "generative_training/pcs/pregenerated"/* "$OUTDIR/process/" 

# format to instruct style
echo "formatting data"
mkdir "$OUTDIR/$OUTDIR"
python3 generative_training/scripts/sharegpt2instruct.py --datadir "$OUTDIR/process/" --filetype json --outdir "$OUTDIR/$OUTDIR" --tokenizer "$TOK"

for i in generative_training/other/ generative_training/pcs/repeated-same/ generative_training/pcs/rolerev/
do
  python3 generative_training/scripts/sharegpt2instruct.py --datadir "$i" --filetype jsonl --outdir "$OUTDIR/$OUTDIR" --tokenizer "$TOK"
done
python3 generative_training/scripts/copy2singlejsonl.py --datadir "$OUTDIR/$OUTDIR/jsonl" --outfile "${OUTDIR}_instruct.jsonl"

## create non instruct data
mkdir "$OUTDIR/$OUTDIR/sharegpt"
python3 generative_training/scripts/lineconversion.py --datadir "$OUTDIR/process/" --outdir "$OUTDIR/$OUTDIR/sharegpt" --mode "j2l"

for i in generative_training/other/ generative_training/pcs/repeated-same/ generative_training/pcs/rolerev/
do
  cp "$i"*.jsonl "$OUTDIR/$OUTDIR/sharegpt"
done

python3 generative_training/scripts/copy2singlejsonl.py --datadir "$OUTDIR/$OUTDIR/sharegpt" --outfile "$OUTDIR.jsonl"

echo "Generated training files -> $OUTDIR"
