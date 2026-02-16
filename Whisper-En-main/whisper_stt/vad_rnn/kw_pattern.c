/* Copyright (c) 2017 Mozilla */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rnnoise.h"
#include "sampleutil.h"
#include "wword_sm.h"

#define OPTPARSE_IMPLEMENTATION
//#define OPTPARSE_API static
#include "optparse.h"

#define AVGBUFLEN 300


void init_ww_params(WakewordParams *wwp){
  wwp->pre_silence = 200; //*10ms;
  wwp->post_silence = 1;
  wwp->audio_min = 50;
  wwp->audio_max = 200;
  wwp->vad_limit = 0.5;
  wwp->debounce_limit = 19;
  wwp->utt_start_limit = 3;
  wwp->audio_scale = 1;
  wwp->frame_delay = FRAME_DELAY;
  wwp->in_rate = 16;
  wwp->out_rate = 16;
};

void init_ww_chars(WakewordCharacteristics *wwc, short *avg_buf, short buflen) {
  wwc->wwavg = 0;
  wwc->avg_buf = avg_buf;
  wwc->avg_buflen = buflen;
  wwc->ww_max = 0;
  wwc->ww_min = 0;
  wwc->ww_audio = 0;
  wwc->ww_silence = 0;
  wwc->ww_length = 0;
};

short ww_avg_buf[AVGBUFLEN]; //TODO a bit dirty... set to max 3sec utterance
short ww_buflen = AVGBUFLEN;


void early_vad(float p) {
  static int speaking = 0;
  static int frame_counter = 0;
  static float accumulator = 0.0;

  accumulator = 0.04 * p + 0.96 * accumulator;
  if (accumulator > 0.75) {
    speaking = 1;
  }
  if (accumulator < 0.25) {
    speaking = 0;
  }

  frame_counter++;
  if ((frame_counter % 25) == 0) {
    fprintf(stderr, "early %d %d\n", speaking, 10 * frame_counter);
  }
}

void simple_vad(float p, int avgcnt) {
  static int frame_counter = 0;
  static float accumulator = 0.0;

  accumulator += p;
  
  frame_counter++;
  if ((frame_counter % avgcnt) == 0) {
	fprintf(stderr, "%.3f %d\n", accumulator / avgcnt, 10 * frame_counter);
	accumulator = 0;
  }
}

//rnnoise expects data sampled 48000Hz in 10ms frames - 480 frame length
//we can feed it with 16kHz and upsample - 160 frame length
//reads data from stdin - sox pipe
//outputs the same data to stdout and outputs va probability to stderr
int main(int argc, char **argv) {
  char *outfile = NULL;// "out.raw";
  bool debugmode = false;
  bool simplemode = false;

  init_ww_params(&ww_params);
  init_ww_chars(&ww_char, ww_avg_buf, ww_buflen);

  struct optparse_long longopts[] = {
    {"outfile", 'o', OPTPARSE_REQUIRED, "Raw audio file or stdout when not given."},
    {"silences", 'c', OPTPARSE_REQUIRED, "<pre>,<inter-word> silence [10ms]"},
    {"audiominmax", 'a', OPTPARSE_REQUIRED, "<min>,<max> ww duration [10ms]"},
    {"vlim", 'v', OPTPARSE_REQUIRED, "0.1 - 1.0 float for speech detection threshold probability of speech."},
    {"in_rate", 'i', OPTPARSE_REQUIRED, "16 or 48 [kHz]."},
    {"in_rate", 'e', OPTPARSE_REQUIRED, "16 or 48 [kHz]."},
    {"debug", 'd', OPTPARSE_NONE, "Writes a debug file."},
    {"simple", 's', OPTPARSE_NONE, "Simple mode, only vad."},
    {"help", 'h', OPTPARSE_NONE, "This help."},
    {0}
  };

  int option;
  struct optparse options;
  int tmp1, tmp2, i;

  optparse_init(&options, argv);
  while ((option = optparse_long(&options, longopts, NULL)) != -1) {
    switch (option) {
    case 'o':
      outfile = options.optarg;
      break;
    case 'c':
      sscanf(options.optarg, "%i,%i", &(ww_params.pre_silence), &(ww_params.debounce_limit));
      break;
    case 'a':
      sscanf(options.optarg, "%i,%i", &(ww_params.audio_min), &(ww_params.audio_max));
      break;
    case 'v':
      sscanf(options.optarg, "%i.%i", &tmp1, &tmp2);
      ww_params.vad_limit = 10 * tmp1 + 0.1 * tmp2;
      break;
    case 'd':
      debugmode = true;
      break;
	case 's':
      simplemode = true;
      break;
    case 'i':
        sscanf(options.optarg, "%i", &(ww_params.in_rate));
        if((ww_params.in_rate != 16) & (ww_params.in_rate != 48)){
            ww_params.in_rate = 16;
            fprintf(stderr, "Wrong input sample rate %s set to default: 16\n", options.optarg);
        }
        break;
    case 'e':
        sscanf(options.optarg, "%i", &(ww_params.out_rate));
        if((ww_params.out_rate != 16) & (ww_params.out_rate != 48)){
            ww_params.out_rate = 16;
            fprintf(stderr, "Wrong output sample rate %s set to default: 16\n", options.optarg);
        }
        break;
    case '?':
      fprintf(stderr, "%s: %s\n", argv[0], options.errmsg);
      fprintf(stderr, "-h for help\n");
      exit(EXIT_FAILURE);
      break;
    case 'h':
      for (i = 0; !optparse_longopts_end(longopts, i); i++)
        fprintf(stderr, "-%c  %s\n", longopts[i].shortname, longopts[i].help);
      return 0;
    }
  }

  FILE *out_f;
  if (outfile) {
    out_f = fopen(outfile, "w");
  }
  else {
    out_f = stdout;
  }
  FILE *f1;
  DenoiseState *st;
  st = rnnoise_create();
  f1 = stdin;
  float vad;
  float x[FRAME_SIZE];
  short xds[FRAME_SIZE / 3];
  short xus[FRAME_SIZE];
  short *p_out_buf;
  wvState wwst = WAIT_PRE_SILENCE;
  bool wwavgRunning = false;
  
  while (1) {
    short tmp[FRAME_SIZE];
    short framesize, outframesize;
    if(ww_params.in_rate == 48){
        framesize = FRAME_SIZE;
    }else{
        framesize = FRAME_SIZE / 3;
    }
    if(ww_params.out_rate == 48){
        outframesize = FRAME_SIZE;
    }else{
        outframesize = FRAME_SIZE / 3;
    }
    fread(tmp, sizeof(short), framesize, f1);
    if (feof(f1)) break;

    //make sure input is 48kHz
    if(ww_params.in_rate == 48){
        for (i = 0; i < FRAME_SIZE; i++) {
            x[i] = (float)(tmp[i]);
        }
    }else{
        ww_char.wwavg = upsample(tmp, x, xus); //from 16 to 48kHz
    }

	vad = rnnoise_get_vad(st, x);

	if (!simplemode){
		run_ww_state(vad, &wwst, debugmode);

		early_vad(vad);
	}else{
		simple_vad(vad, 5);
	}

    //set output samplerate according to settings
    if(ww_params.in_rate == ww_params.out_rate){
        p_out_buf = tmp;
    }else if(ww_params.in_rate < ww_params.out_rate){ //16 in 48 out
        p_out_buf = xus;
    }else if(ww_params.in_rate > ww_params.out_rate){ //48 in 16 out
        ww_char.wwavg = downsample(tmp, xds); //from 48 to 16kHz
        p_out_buf = xds;
    }
    /*if(ww_params.in_rate == 48){
        ww_char.wwavg = downsample(tmp, xds); //from 48 to 16kHz
        p_out_buf = xds;
    }else{
        p_out_buf = tmp;
    }*/

    size_t amt = fwrite(p_out_buf, sizeof(short), outframesize, out_f);
    if (debugmode) {
        switch (wwst) {
        case WAIT_PRE_SILENCE:
        case WAIT_UTTERANCE:
            wwavgRunning = false;
        break;
        case REGISTER_UTTERANCE:
            if (!wwavgRunning) {
                wwavgRunning = true;
                ww_char.avg_buflen = 0;
                ww_char.avg_buf[ww_char.avg_buflen] = ww_char.wwavg;
                ww_char.ww_max = ww_char.wwavg;
                ww_char.ww_min = ww_char.wwavg;
                if (vad > ww_params.vad_limit) ww_char.ww_audio = 1;
                else ww_char.ww_silence = 1;
                ww_char.ww_length = 0;
            }
            else {
                ww_char.avg_buflen++;
                if (ww_char.avg_buflen == AVGBUFLEN) {
                    ww_char.avg_buflen = AVGBUFLEN - 1;
                    fprintf(stderr, "DB OVERFLOW\n");
                }
                ww_char.avg_buf[ww_char.avg_buflen] = ww_char.wwavg;
                if (ww_char.wwavg > ww_char.ww_max) ww_char.ww_max = ww_char.wwavg;
                if (ww_char.wwavg < ww_char.ww_min) ww_char.ww_min = ww_char.wwavg;
                if (vad > ww_params.vad_limit) ww_char.ww_audio++;
                else ww_char.ww_silence++;
                ww_char.ww_length++;
            }
            break;
        case WAIT_POST_SILENCE:
            if (wwavgRunning) {
                wwavgRunning = false;
                ww_char.wwavg = 0;
                for (i = 0; i < ww_char.avg_buflen; i++) {
                    if (ww_char.avg_buf[i] < 0) ww_char.wwavg -= ww_char.avg_buf[i];
                    else ww_char.wwavg += ww_char.avg_buf[i];
                }
                ww_char.wwavg = (float)ww_char.wwavg / ww_char.avg_buflen;
                if (debugmode) {
                    fprintf(stderr, "DB Avg: %d\n", ww_char.wwavg);
                    fprintf(stderr, "DB Frames: %d\n", ww_char.avg_buflen);
                    for (i = 0; i < ww_char.avg_buflen; i++) {
                        fprintf(stderr, " %d", ww_char.avg_buf[i]);
                    }
                    fprintf(stderr, "\n");
                    fprintf(stderr, "DB Max: %d\n", ww_char.ww_max);
                    fprintf(stderr, "DB Min: %d\n", ww_char.ww_min);
                    fprintf(stderr, "DB A, S, L: %d, %d, %d\n", ww_char.ww_audio, ww_char.ww_silence, ww_char.ww_length);
                }
            }
            break;
        }
    }
    if ((int)amt != outframesize){
        fprintf(stderr, "write error\n");
        exit(EXIT_FAILURE);
    }

  }
  rnnoise_destroy(st);
  fclose(f1);
  fclose(out_f);
  return 0;
}


