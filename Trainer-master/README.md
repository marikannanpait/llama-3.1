# Generative training:

# Log in to (trainer_ip) as trainer user
0. ssh trainer@trainer_ip 

1. Generate training samples:
cd generative_dataset_gen
./wrap_generate.sh 38 # 38 should be increased every time a new training set is generated
# this will generate a round38 directory within generative_dataset_gen
# Data is gathered from generative_training subdirectory, transformed to training framework capable format.

2. Copy the training samples
cp round38.jsonl ~/traindata/generative/

3. Start training
screen -S training
cd ~/unsloth/
# EDIT train_and_stop.sh, change ROUND=N to ROUND=38, save quit
./train_and_stop.sh
# There will be two prompts, first showing the chat template, second showing training sample content, press enter after examining each.
# Training starts, will run for about ~30 hrs on A100. It will stop the vm, when it is ready.

4. After training, the model will be in the directory ~/unsloth/model_Llama-3.1-8B-Instruct_round38. Edit the tokenizer_config.json within that directory, find chat_template and remove '{{- \"<|end_of_text|>\" }}' from the end of it. This token is neccessary when training, but not neccessary when running the trained model.

5. The trained model is ready to use. If you want to try it locally, edit ~/vllm/config.sh and set MODEL=/home/trainer/unsloth/model_Llama-3.1-8B-Instruct_round38. Then cd ~/vllm and run ./vllm_starter.sh

=================================================

# Whisper training:
# Log in to (trainer_ip) as trainer user
0. ssh trainer@trainer_ip 

Train En Whisper:

# NOTE: already trained model is in whisper_train/whisper-small-retrained-3

cd whisper_train
screen -S whisper_en_training
./whisper_en_train.sh
# Wait till it runs, 4-5 hours max.
env/bin/python hf2whisper.py --checkpoint small_en_trained/final --whisper_dump_path small_en_trained/final/model.pt
# NOTE: whisper training will write cache files into the dataset directories, feel free to remove all files starting with cache- after training is done.

# Verify the model:
env/bin/python verify.py --split test --dataset data_10k/en --model small_en_trained/final/model.pt --language en
# You should observe low WER, CER and failed count.

# whisper-small-retrained-3/final now contains the trained model. Note, that this has to be converted to ct2 for faster-whisper backend, before running. This is detailed on the servers README that is running the model.

=================================================

Train Int'l Whisper:

# NOTE: already trained model is in whisper_train/adalora_whisper_turbo_24_silence_re

# Log in to (trainer_ip) as trainer user
0. ssh trainer@trainer_ip 

cd whisper_train
screen -S whisper_intl_training
# NOTE: before you start training, consider saving 
./run_adalora_whisper_int8.sh

# Wait till it runs, more than a day, about 30 hours
# Result is in adalora_whisper_turbo_retrained directory.
# NOTE: whisper training will write cache files into the dataset directories, feel free to remove all files starting with cache- after training is done.

# after the train finished merge the base model with the trained one
env/bin/python mergelora.py --basedir openai/whisper-large-v3-turbo \
  --loradir adalora_whisper_turbo_retrained/best_checkpoint \
  --outdir adalora_whisper_turbo_retrained/merged

# convert it to pytorch model by running hf2whisper.py
env/bin/python hf2whisper.py --checkpoint adalora_whisper_turbo_retrained/merged \
  --whisper_dump_path adalora_whisper_turbo_retrained/merged/model.pt

# verify the model for other languages
for lang in ar el es hu it ko nl pl ro tl vi de fr hi id ms no pt ru tr zh
do
  env/bin/python verify.py --split test --dataset data_10k/"$lang" --model adalora_whisper_turbo_retrained/model.pt  --language "$lang"
done

# Check WER and CER (depending on language, one or the other is relevant) and failed count at end of each test, numbers should be low. Failed should be 0, WER/CER under 15%, but usually under 10%.

# adalora_whisper_turbo_retrained/merged now contains the trained model. Note, that this has to be converted to ct2 for faster-whisper backend, before running. This is detailed on the servers README that is running the model.

