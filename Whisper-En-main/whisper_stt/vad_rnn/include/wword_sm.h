#ifndef __WWORD_SM_H_
#define __WWORD_SM_H_

#include <stdio.h>
#include <stdbool.h>


#define FRAME_SIZE 480
#define FRAME_DELAY 3

typedef enum {
	WAIT_PRE_SILENCE,
	WAIT_UTTERANCE,
	REGISTER_UTTERANCE,
	WAIT_POST_SILENCE
} wvState;

typedef struct {
	int pre_silence; //*10ms
	int post_silence;
	int audio_min;
	int audio_max;
	float vad_limit;
	int debounce_limit;
	int utt_start_limit;
	int audio_scale;
	int frame_delay;
	int in_rate;
	int out_rate;
} WakewordParams;

typedef struct {
	int wwavg;
	short *avg_buf;
	short avg_buflen;
	int ww_max;
	int ww_min;
	short ww_audio;
	short ww_silence;
	short ww_length;
} WakewordCharacteristics;

void reset_ww_chars(WakewordCharacteristics *wwc);
int run_ww_state(float vad, wvState *wvst, bool debugmode);
extern WakewordParams ww_params;
extern WakewordCharacteristics ww_char;

#endif
