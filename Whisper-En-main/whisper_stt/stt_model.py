from whisper import whisper as whisper
from whisper.whisper.decoding import DecodingResult
from multiprompt_decoder import decode
import torch
import numpy as np
import time
import datetime
from profilestat import profile
import scipy.io.wavfile
import os
import fs
import random
import string

from transcriber import WhisperModel, TranscriptionOptions, get_compression_ratio
from faster_whisper.audio import decode_audio

from config import feature_config

import openai
openai.api_key = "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"

from transformers import WhisperForConditionalGeneration, AutoProcessor

from logutils import logger, logger_settings
log = logger.getLogger(logger_settings.loggerName)
torch.cuda.empty_cache()

# Example setup from original whisper
demo_args = {"audio": ["./wavs/86a405b1-590c-4851-9dea-34caff0fe474.wav"],
        "model": "tiny",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        #"output_dir": "./processed_txts/",
        "verbose": True,
        "task": "transcribe",
        "language": None,
        "temperature": 0,
        "best_of": 5,
        "beam_size": 5,
        "patience": None,
        "length_penalty": None,
        "suppress_tokens": "-1",
        "initial_prompt": None,
        "condition_on_previous_text": True,
        "fp16": True,
        "temperature_increment_on_fallback": 0.2,
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": 1.0,
        "no_speech_threshold": 0.6
        }


class AudioData(object):
    # TODO check language code
    def __init__(self, audio, language, prompt, prefix):
        self.audio = audio
        self.language = language
        self.prompt = prompt
        self.prefix = prefix


class WhisperSTT:
    """
    Original whisper model, this is passed to stt thread, where process method is called, to get transcript.
    """
    def __init__(self, args=demo_args):
        self.model_name: str = args.pop("model")
        self.device: str = args.pop("device")

        if self.model_name.endswith(".en") and args["language"] not in {"en", "English"}:
            log.warning(f"{self.model_name} is an English-only model but receipted '{args['language']}'; using English instead.")
            args["language"] = "en"

        self.model = whisper.load_model(self.model_name, device=self.device)

        self.decoding_args = args

        # warmup, the first run is very slow
        random_init = np.random.rand(2 * 16000 * 100)
        random_init2 = np.random.rand(2 * 16000 * 100)
        self.process([random_init, random_init2], {"prompt": ["hello", "hi hello"], "prefix": ["piff puff"]})

    #TODO new data format
    #@profile
    def process(self, d_audio, args):
        start = time.time()
        options = {}
        #options["task"] = "transcribe"
        #options["language"] = "en"
        #options["beam_size"] = 3
        #options["temperature"] = 0.0
        #options["best_of"] = 3
        options["without_timestamps"] = True
        options["sample_len"] = 50
        decoder_args = {**options, **args, **self.decoding_args}
        dec_options = whisper.DecodingOptions(**decoder_args)
        mels = []
        if "v3" in self.model_name:
            n_mels = 128
        else:
            n_mels = 80
        for ad in d_audio:
            audio = whisper.log_mel_spectrogram(torch.from_numpy(ad.astype(dtype=np.float32)), n_mels=n_mels)
            mels.append(whisper.pad_or_trim(audio, whisper.audio.N_FRAMES))
            mel = torch.cat(tuple([torch.unsqueeze(m, 0) for m in mels]), 0).to(self.device)
        result = decode(self.model, mel, dec_options)
        end = time.time()
        log.info("%d decoded in %s" % (len(d_audio), str(datetime.timedelta(seconds=end - start))))
        return result


class FastWhisperSTT(object):
    """
    Run model translated by https://github.com/guillaumekln/faster-whisper
    """
    origi_feat = 1
    torch_feat = 0

    def __init__(self, args=demo_args):
        self.model_name: str = args.pop("model")
        fast_model = args.pop("fast_modeldir")
        model_path = "whisper-small-ct2/"  # default

        if fast_model:
            model_path = fast_model
        else:
            if self.model_name == "tiny":
                model_path = "whisper-tiny-ct2/"
            if self.model_name == "small":
                model_path = "whisper-small-ct2/"
            elif self.model_name == "base":
                model_path = "whisper-base-ct2/"
            elif self.model_name == "medium":
                model_path = "whisper-medium-ct2/"
            elif self.model_name == "large":
                model_path = "whisper-large-v2-ct2/"

        if not os.path.isdir(model_path):
            log.error("Fast model %s for size %s not found! is it generated? Wrong dir?" % (model_path, self.model_name))

        self.device: str = args.pop("device")
        if "v3" in self.model_name:
            n_mels = 128
        else:
            n_mels = 80
        # Run on GPU with FP16
        self.model = WhisperModel(model_path, device=self.device, compute_type="float16", num_workers=5, feature=feature_config, feature_size=n_mels)
        if feature_config == "torch":
            self.feature_type = self.torch_feat
        else:
            self.feature_type = self.origi_feat

        # or run on GPU with INT8
        #self.model = WhisperModel(model_path, device="cuda", compute_type="int8_float16")
        # or run on CPU with INT8
        #self.model = WhisperModel(model_path, device="cpu", compute_type="int8")

        #
        # if self.model_name.endswith(".en") and args["language"] not in {"en", "English"}:
        #     log.warning(
        #         f"{self.model_name} is an English-only model but receipted '{args['language']}'; using English instead.")
        #     args["language"] = "en"
        #
        self.decoding_args = args

        self.reqcnt = 0
        self.reqtime = datetime.timedelta(0)
        self.reqstat = {n + 1: {"count": 0, "timesum": datetime.timedelta(0)} for n in range(50)}
        self.warmup = True

        # the first run is very slow
        random_init = np.random.rand(2 * 16000 * 5)
        random_init2 = np.random.rand(2 * 16000 * 3)
        self.process([
            AudioData(audio=random_init, language="en", prefix="Hi", prompt=""),
            AudioData(audio=random_init2, language="hu", prefix="Hello", prompt="")
        ], {})
        #     [
        #     AudioData(random_init, language="en", "prompt"="", "prefix"="Hi"),
        #     AudioData(random_init2, language="hu", "prompt"="", "prefix"="Hi")
        # ])
        #self.process([random_init], {"prompt": [""], "prefix": ["Hi"]})

    def get_feats(self, ad):
        feats = self.model.feature_extractor(ad)
        segment = self.model.get_segment(feats)
        print(segment, type(segment), segment.shape)
        inp = self.model.get_input(segment)
        return inp

    def get_features(self, d_audio):
        if self.feature_type == self.torch_feat:
            if len(d_audio) > 1:
                maxlen = max([len(d) for d in d_audio])
                np_audio = np.array([np.pad(d, (maxlen - len(d), 0), 'constant') for d in d_audio])
            else:
                np_audio = np.array(d_audio)
            #np_audio = np.array(d_audio, dtype=np.ndarray)
            #print([len(d) for d in d_audio])
            feats = self.model.feature_extractor(np_audio)
            segment = self.model.get_segment(feats)
            inps = self.model.get_input(segment.__array__())  # cpu
            # inps = self.model.get_input(segment)  # gpu  this mixes up the data in the batch
            return inps
        else:
            inps = []
            [inps.append(self.get_feats(ad)) for ad in d_audio]
        return inps

    #@profile
    def process(self, d_audio, args):
        """
        Asynchronous processing func
        args contain prompt and prefix
        """
        start = time.time()
        # prefix = args.get("prefix")
        # if prefix is not None and len(prefix) > 0:
        #     prefix = prefix[0]

        kwargs = {
            "beam_size": 5,
            "patience": 1.0,
            "length_penalty": 1.0,
        }

        inputs = self.get_features([d.audio for d in d_audio])

        prompt = [self.model.get_prompt(
            d.language,
            [],  # previous_tokens
            task="transcribe",
            without_timestamps=True,
            prefix=None,  # TODO make this controlled
        ) for d in d_audio]
        # print(prompt)
        # print([self.model.tokenizer.decode(p, skip_special_tokens=False).strip() for p in prompt])
        results = self.model.model.generate(
            inputs,
            prompt,
            max_length=self.model.max_length,
            return_scores=True,
            return_no_speech_prob=True,
            asynchronous=True,
            **kwargs,
        )

        texts = []
        comp_ratios = []
        tokens = []
        avg_log_probs = []
        no_speech_probs = []
        for i, async_result in enumerate(results):

            result = async_result.result()
            log.debug(result)
            toks = result.sequences_ids[0]
            tokens.append(toks)

            # Recover the average log prob from the returned score.
            seq_len = len(toks)
            cum_log_prob = result.scores[0] * (seq_len ** kwargs["length_penalty"])
            avg_log_prob = cum_log_prob / (seq_len + 1)
            avg_log_probs.append(avg_log_prob)

            text = self.model.decode_text_tokens(toks).strip()
            texts.append(text)
            compression_ratio = get_compression_ratio(text)
            comp_ratios.append(compression_ratio)
            no_speech_prob = result.no_speech_prob
            no_speech_probs.append(no_speech_prob)

        end = time.time()
        [log.info("TXT: %s, avg_logprob: %02f, comp_ratio: %02f, no_speech_prob: %02f" % (
            texts[n],
            avg_log_probs[n],
            comp_ratios[n],
            no_speech_probs[n])) for n in range(len(texts))]
        log.info("%d decoded in %s" % (len(d_audio), str(datetime.timedelta(seconds=end - start))))
        if self.warmup:
            self.warmup = False
        else:
            self.reqcnt += len(d_audio)
            self.reqtime += datetime.timedelta(seconds=end - start)
            self.reqstat[len(d_audio)]["count"] += 1
            self.reqstat[len(d_audio)]["timesum"] += datetime.timedelta(seconds=end - start)
            log.info("Reqcnt: %d, Avg: %s" % (self.reqcnt, self.reqtime / self.reqcnt))
            log.info(str([(k, v["count"], str(v["timesum"] / v["count"] / k)) for k, v in self.reqstat.items() if v["count"] != 0]))

        # none of them can be empty -> result will be empty
        fields = (texts, [d.language for d in d_audio], tokens, avg_log_probs, no_speech_probs, comp_ratios)
        return [
            DecodingResult(
                audio_features=[],
                language=lang,
                tokens=tks,
                text=txt,
                avg_logprob=avg_lp,
                no_speech_prob=no_sp_p,
                temperature=0,
                compression_ratio=cr,
            )
            for txt, lang, tks, avg_lp, no_sp_p, cr in zip(*fields)
            ]


class APIWhisper(object):
    """
    Whisper API stt task. process runs the api request
    """
    def __init__(self, logprob_threshold, comp_ratio_threshold, no_speech_th):
        """
        It requires the thresholds, because the API returns segments and process has to decide what to throw away.
        """
        self.logprob_th = logprob_threshold
        self.comp_ratio_th = comp_ratio_threshold
        self.no_speech_th = no_speech_th
        self.dir = fs.open_fs('mem://')
        self.tempfile = ''.join(random.choices(string.ascii_uppercase, k=15)) + ".wav"

    def process(self, d_audio, args):
        """
        Writes audio data to a memory mapped file the passes it to the API, waits for the reply and passes it back.
        The reply consists of "sections". Known bugs, sometimes the exact same text is returned twice,
        compression _ratio is the calculated for the joined text, not section by section.
        Response sometimes comes after a long time +20s. TODO?
        """
        start = time.time()
        with self.dir.open(self.tempfile, 'wb') as audio_f:
            scipy.io.wavfile.write(audio_f, 16000, d_audio[0])
        end = time.time()
        log.debug("Temp file written in: %s" % str(datetime.timedelta(seconds=end - start)))
        start = time.time()
        with self.dir.open(self.tempfile, "rb") as audio_f:
            ts = openai.Audio.transcribe("whisper-1", audio_f, response_format="verbose_json", language="en")  # temperature=0.8)
        end = time.time()
        decode_time = datetime.timedelta(seconds=end - start)
        log.info("Transcript %s" % str(ts))
        log.info("%d decoded in %s" % (len(d_audio), str(decode_time)))
        if decode_time > datetime.timedelta(seconds=2):
            log.warning("SLOW DECODING!")

        texts = []
        avg_logprobs = []
        no_speech_probs = []
        comp_ratios = []
        temperatures = []
        tokens = []
        for i, sg in enumerate(ts["segments"]):
            # whisper api does not calculate this for the sequence, but the joint text
            comp_r = get_compression_ratio(sg["text"])
            if self.logprob_th < sg["avg_logprob"] and \
                    sg["no_speech_prob"] < self.no_speech_th and \
                    comp_r < self.comp_ratio_th:
                if i > 0 and sg["text"] == ts["segments"][i-1]["text"]:
                    # the two segments might be identical - bug in api?
                    log.warning("Duplicate segment skipped.")
                    continue
                texts.append(sg["text"])
                avg_logprobs.append(sg["avg_logprob"])
                no_speech_probs.append(sg["no_speech_prob"])
                comp_ratios.append(comp_r)
                temperatures.append(sg["temperature"])
                tokens.append(sg["tokens"])

        return [
            DecodingResult(
                audio_features=[], # unused
                language=ts["language"],
                tokens=[t for t in tokens],
                text="".join([t for t in texts]),
                avg_logprob=sum(avg_logprobs) / len(avg_logprobs) if avg_logprobs else -100,
                no_speech_prob=sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else 100,
                temperature=0,  # unused
                compression_ratio=sum(comp_ratios) / len(comp_ratios) if comp_ratios else 100,
            )

        ]
