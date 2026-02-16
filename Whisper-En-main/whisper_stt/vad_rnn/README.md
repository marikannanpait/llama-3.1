# vad_rnn  
  
## Build  
needs lib from https://github.com/TeamPcsHungary/rnnoise/tree/master/bin/x86_64-linux-gnu_linode 
copy to ./.libs   
  
compile with make  
  
Run vad_rnn -h for help  
time parameters are quantized in 10ms  
  
## Usage  
Expects 48kHz raw audio input on stdin, outputs 16kHz audio on stdout (or file), writes state machine messages on stderr  

important stderr messages:  
WU nn  - waits utterance silence was long enough  
RU nn  - register utterance  
WPRSn nn  - wait pre-silence, initially, or when conditions weren't met  
WPOS nn  - possible wakeword  
  
