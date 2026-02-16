## Install steps  
python3 -m venv env  
source env/bin/activate  
pip install -U pip  
pip install vllm==v0.6.6.post1  
pip install wheel  
pip install flash-attn --no-build-isolation

## Or if you want to reproduce the installed versions
python -m pip install --require-virtualenv --no-deps -r requirements.txt
python -m pip install -r requirements.txt
