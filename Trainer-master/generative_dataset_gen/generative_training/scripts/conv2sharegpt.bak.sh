#! /bin/bash

OUTDIR=$1
SYSMODE=$2
TOK=$3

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

# remove existing
echo "filtering train samples"
mkdir "$OUTDIR/test_samples"
cp generative_training/test_samples/*.json "$OUTDIR/test_samples"
cp generative_training/test_samples/curated/*.json "$OUTDIR/test_samples"
echo -- python generative_training/scripts/validation_selector.py --datadir "$OUTDIR/out/fat" --mode reverse --outdir "$OUTDIR/test_samples"
python generative_training/scripts/validation_selector.py --datadir "$OUTDIR/out/fat" --mode reverse --outdir "$OUTDIR/test_samples"

# infuse
echo "infusing"
mkdir "$OUTDIR/to_be_infested"
cp "$OUTDIR/test_samples/train/pcs-session"* "$OUTDIR/to_be_infested/"
python generative_training/scripts/infuser.py --datadir "$OUTDIR/to_be_infested/" --infusor generative_training/scripts/statements1.json --mode json --outdir "$OUTDIR/to_be_infested/infused/" --infuse_chance=0.05

# copy files together
echo "copying files"
cp "$OUTDIR/to_be_infested/infused/json/"* "$OUTDIR/test_samples/train/"
#cp generative_training/other/*.jsonl "$OUTDIR/out/fat/jsonl/"

# format to instruct style
echo "formatting data"
mkdir "$OUTDIR/$OUTDIR"
python3 generative_training/scripts/sharegpt2instruct.py --datadir "$OUTDIR/test_samples/train/" --filetype json --outdir "$OUTDIR/$OUTDIR" --tokenizer "$TOK"

for i in generative_training/other/ generative_training/pcs/repeated-same/ generative_training/pcs/rolerev/
do
  python3 generative_training/scripts/sharegpt2instruct.py --datadir "$i" --filetype jsonl --outdir "$OUTDIR/$OUTDIR" --tokenizer "$TOK"
done
python3 generative_training/scripts/copy2singlejsonl.py --datadir "$OUTDIR/$OUTDIR/jsonl" --outfile "${OUTDIR}_instruct.jsonl"

## create non instruct data
mkdir "$OUTDIR/$OUTDIR/sharegpt"
python3 generative_training/scripts/lineconversion.py --datadir "$OUTDIR/test_samples/train/" --outdir "$OUTDIR/$OUTDIR/sharegpt" --mode "j2l"

for i in generative_training/other/ generative_training/pcs/repeated-same/ generative_training/pcs/rolerev/
do
  cp "$i"*.jsonl "$OUTDIR/$OUTDIR/sharegpt"
done

python3 generative_training/scripts/copy2singlejsonl.py --datadir "$OUTDIR/$OUTDIR/sharegpt" --outfile "$OUTDIR.jsonl"
