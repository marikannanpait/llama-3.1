#include "wword_sm.h"



WakewordParams ww_params;
WakewordCharacteristics ww_char;
int framecounter = 0;
int debounce = 0;


void reset_ww_chars(WakewordCharacteristics *wwc) {
	wwc->wwavg = 0;
	wwc->ww_max = 0;
	wwc->ww_min = 0;
	wwc->ww_audio = 0;
	wwc->ww_silence = 0;
	wwc->ww_length = 0;
};

int run_ww_state(float vad, wvState *wvst, bool debugmode) {
	switch (*wvst) {
		case  WAIT_PRE_SILENCE:
			if (framecounter > ww_params.pre_silence) {
				*wvst = WAIT_UTTERANCE;
				fprintf(stderr, "WU %d\n", framecounter);
				framecounter = 0;
			}
			if (vad < ww_params.vad_limit) framecounter++;
			else framecounter = 0;
			break;
		case WAIT_UTTERANCE:
			if (vad > ww_params.vad_limit) {
				framecounter++;
			}
			else {
				framecounter = 0;
			}
			if (framecounter > ww_params.utt_start_limit) {
				*wvst = REGISTER_UTTERANCE;
				reset_ww_chars(&ww_char);
				fprintf(stderr, "RU\n");
				framecounter = 0;
			}
			break;
		case REGISTER_UTTERANCE:
			fprintf(stderr, "%.3f\n", vad);
			if (vad > ww_params.vad_limit) {
				framecounter++;
				debounce = 0;
				if (framecounter > ww_params.audio_max) {
					*wvst = WAIT_PRE_SILENCE;
					fprintf(stderr, "WPRS4 %d, %d\n", framecounter, ww_params.audio_max);
					debounce = 0;
					framecounter = 0;
				}
			}
			else {
				debounce++;
				framecounter++;
				if (debounce > ww_params.debounce_limit) {
					debounce = 0;
					if (framecounter > ww_params.audio_min && framecounter < ww_params.audio_max) {
						*wvst = WAIT_POST_SILENCE;
						fprintf(stderr, "WPOS %d\n", framecounter);
						debounce = 0;
						framecounter = 0;
					}
					else {
						*wvst = WAIT_PRE_SILENCE;
						fprintf(stderr, "WPRS1 %d\n", framecounter);
						debounce = 0;
						framecounter = 0;
					}
				}
			}
			break;
		case WAIT_POST_SILENCE:
			if (vad > ww_params.vad_limit) {
				*wvst = WAIT_PRE_SILENCE;
				fprintf(stderr, "WPRS2 %d\n", framecounter);
				framecounter = 0;
			}
			else {
				framecounter++;
			}
			if (framecounter > ww_params.post_silence) {
				/*int hour, minute, sec, msec;
				hour = abs_frame / 60 / 60 / 100;
				minute = (abs_frame - hour * 60 * 60 * 100) / 60 / 100;
				sec = (abs_frame - hour * 60 * 60 * 100 - minute * 60 * 100) / 100;
				msec = (abs_frame - hour * 60 * 60 * 100 - minute * 60 * 100 - sec * 100) * 10;
				fprintf(stderr, "KW? %d, %d:%d,%d.%d | %d, %d\n", abs_frame, hour, minute, sec, msec, kw_framecnt, kw_silence_cnt);*/
				fprintf(stderr, "KW?\n");
				*wvst = WAIT_PRE_SILENCE;
				fprintf(stderr, "WPRS3 %d\n", framecounter);
				framecounter = 0;
			}
			break;
	}

	return 0;
}
