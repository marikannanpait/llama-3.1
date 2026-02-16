#include "sampleutil.h"

short upsample(short* buffer_in, float* buffer_out, short* snd_out)
{
	//upsample from 16kHz to 48KHz expects 160 long framebuffer
	int i;
	int avg = 0;
	float incr1, incr2;
	for (i = 0; i < FRAME_SIZE / 3; i++)
	{
		if (i == 0) {
			incr2 = (buffer_in[i + 1] - buffer_in[i]) / 3.0;
			incr1 = incr2;
		}
		else if (i == FRAME_SIZE / 3 - 1) {
			incr1 = incr2;
		}
		else {
			incr1 = incr2;
			incr2 = (buffer_in[i + 1] - buffer_in[i]) / 3.0;
		}
		buffer_out[i * 3] = buffer_in[i] - incr1;
		buffer_out[i * 3 + 1] = buffer_in[i];
		buffer_out[i * 3 + 2] = buffer_in[i] + incr1;
		snd_out[i * 3] = (short)buffer_out[i * 3];
        snd_out[i * 3 + 1] = (short)buffer_out[i * 3 + 1];
		snd_out[i * 3 + 2] = (short)buffer_out[i * 3 + 2];
		avg += buffer_in[i];
	}
	return (short)(avg / FRAME_SIZE / 3);
}

short downsample(short* buffer_in, short* buffer_out)
{
	//downsample from 48kHz to 16KHz expects 480 long framebuffer
	int i;
	int avg = 0;
	for (i = 0; i < FRAME_SIZE / 3; i++)
	{
		buffer_out[i] = ((int)buffer_in[i * 3] + buffer_in[i * 3 + 1] + buffer_in[i * 3 + 2]) / 3.0;
		avg += buffer_out[i];
	}
	return (short)(avg / FRAME_SIZE / 3);
}
