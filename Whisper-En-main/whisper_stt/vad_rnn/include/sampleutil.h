#ifndef _LSOUNDTEST_SAMPLEUTIL_H
#define _LSOUNDTEST_SAMPLEUTIL_H

#define FRAME_SIZE 480
short upsample(short* buffer_in, float* buffer_out, short* snd_out);
short downsample(short* buffer_in, short* buffer_out);


#endif
