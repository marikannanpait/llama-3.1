## whisper_stt  
Speech-to-text streaming socket server based on whisper.  
Server accepts connections on given port (default 8888).  
The whisper_stt.service has a symlink in the /etc/system/systemd directory.

### Python dependencies  
cd ~/whisper_stt/
Create virtual environment with at least Python 3.9  
python3 -m venv env  
source env/bin/activate  
pip install --upgrade pip    

### Installation  
git clone https://github.com/openai/whisper.git
git clone https://github.com/guillaumekln/faster-whisper.git

cd faster-whisper/
git checkout d57c5b40b06e59ec44240d93485a95799548af50
pip install -e .[conversion]
cd ..
pip install torch==2.5.0+cu121 -f https://download.pytorch.org/whl/torch/
pip install torchaudio==2.5.0+cu121 -f https://download.pytorch.org/whl/torchaudio/
pip install fs openai scipy numba soundfile ctranslate2==4.4.0 onnxruntime-gpu==1.19.2 pyannote-audio==3.3.2 tiktoken==0.8.0 transformers==4.45.2 tokenizers==0.20.0

## Trained model transformation  
cd ~/whisper_stt/  
Activate environment if not activated.  
source env/bin/activate  
Assuming the whisper_int_test directory contains the copied model from the trainer-server.  
The whisper-intl-test-ct2 is the model name for the config.sh.  
ct2-transformers-converter --model whisper_int_test/ --output_dir whisper-intl-test-ct2 --copy_files tokenizer.json --quantization float16

### Running  
You can configure the model and the model_type in the config.sh file.  
You can configure the threadingserver.py in the starter.sh
For parameters use: python threadingserver.py --h  

Once configured you can start/restart the service:  
sudo systemctl restart whisper_stt.service
