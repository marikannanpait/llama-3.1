import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, Wav2Vec2Processor, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer
from typing import List, Optional, Union


from utils import StoppableThread

import os
from logging import DEBUG, INFO
from threading import Thread, Condition
from queue import Queue, Empty, Full

from dataclasses import dataclass
from typing import Optional, Tuple
from transformers.file_utils import ModelOutput
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from profilestat import profile

import time
import datetime
from config import (INTENT_MODELBASEDIR,
                    INTENT_MODELTYPE,
                    INTENT_CHKPT,
                    INTENT_MODEL_MODE,
                    INTENT_ONNX_MODEL,
                    INTENT_ONNX_DTYPE)

from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2PreTrainedModel,
    Wav2Vec2Model
)

import numpy as np
import onnxruntime

from logutils import logger, logger_settings
log = logger.getLogger(logger_settings.loggerName)

import cProfile


def profileit(name):
    def inner(func):
        def wrapper(*args, **kwargs):
            prof = cProfile.Profile()
            retval = prof.runcall(func, *args, **kwargs)
            # Note use of name from outer scope
            prof.dump_stats(name)
            return retval
        return wrapper
    return inner


@dataclass
class SpeechClassifierOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None


# test other feature generators
class TorchFeatureExtractor(Wav2Vec2FeatureExtractor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @staticmethod
    def zero_mean_unit_var_norm(
        input_values: List[np.ndarray], attention_mask: List[np.ndarray], padding_value: float = 0.0
    ) -> List[np.ndarray]:
        """
        Every array in the list is normalized to have zero mean and unit variance
        """
        #normed_input_values = [(x - x.mean()) / np.sqrt(x.var() + 1e-7) for x in input_values]
        inp = torch.Tensor(input_values)
        normed_input_values = torch.div(inp - torch.mean(inp), torch.sqrt(torch.var(inp, unbiased=False) + 1e-7))
        return normed_input_values


class TorchWav2Vec2Processor(Wav2Vec2Processor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        feature_extractor = TorchFeatureExtractor.from_pretrained(pretrained_model_name_or_path, **kwargs)
        tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)

        return cls(feature_extractor=feature_extractor, tokenizer=tokenizer)


class Wav2Vec2ClassificationHead(nn.Module):
    """Head for wav2vec classification task."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class Wav2Vec2ForSpeechClassification(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.pooling_mode = config.pooling_mode
        self.config = config

        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = Wav2Vec2ClassificationHead(config)

        self.init_weights()

    def freeze_feature_extractor(self):
        self.wav2vec2.feature_extractor._freeze_parameters()

    def merged_strategy(
            self,
            hidden_states,
            mode="mean"
    ):
        if mode == "mean":
            outputs = torch.mean(hidden_states, dim=1)
        elif mode == "sum":
            outputs = torch.sum(hidden_states, dim=1)
        elif mode == "max":
            outputs = torch.max(hidden_states, dim=1)[0]
        else:
            raise Exception(
                "The pooling method hasn't been defined! Your pooling mode must be one of these ['mean', 'sum', 'max']")

        return outputs

    def forward(
            self,
            input_values,
            attention_mask=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            labels=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.wav2vec2(
            input_values,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        hidden_states = self.merged_strategy(hidden_states, mode=self.pooling_mode)
        logits = self.classifier(hidden_states)

        loss = None
        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SpeechClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class IntentBase(object):
    def __init__(self, basedir=INTENT_MODELBASEDIR, modeltype=INTENT_MODELTYPE, checkpoint=INTENT_CHKPT):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name_or_path = os.path.join(basedir, modeltype, checkpoint)
        self.config = AutoConfig.from_pretrained(self.model_name_or_path)
        self.processor = Wav2Vec2Processor.from_pretrained(os.path.join(basedir, modeltype))
        #self.processor = TorchWav2Vec2Processor.from_pretrained(os.path.join(basedir, modeltype))
        self.sampling_rate = self.processor.feature_extractor.sampling_rate

    def intent_decode(self, scores):
        return {"Intent": {self.config.id2label[i]: f"{round(score, 3):.3f}" for i, score in enumerate(scores)}}

    def get_features(self, speech):
        features = self.processor(speech, sampling_rate=self.sampling_rate, return_tensors="pt", padding=True)
        return features

    def predict_raw(self, speech):
        pass


class IntentGuess(IntentBase):
    def __init__(self, model_mode=INTENT_MODEL_MODE, *args, **kwargs):
        super().__init__(*args, **kwargs)

        #model_name_or_path = "./wav2vec2-xlsr-english-intent-recognition_9/_checkpoint-300_85"
        #processor = Wav2Vec2Processor.from_pretrained("./wav2vec2-distil-english-intent-recognition")

        self.model_mode = model_mode
        log.debug("Loading model %s" % self.model_name_or_path)
        log.debug("Sampling rate %d" % self.sampling_rate)

        self.quantize_model = False  # not supported by T4
        if not self.quantize_model:
            self.model = Wav2Vec2ForSpeechClassification.from_pretrained(self.model_name_or_path)
        else:
            self.model = Wav2Vec2ForSpeechClassification.from_pretrained(self.model_name_or_path)
            self.model = torch.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        self.model.eval()
        self.model.to(self.device)
        # warmup
        random_init = np.random.rand(2 * 16000)
        random_init2 = np.random.rand(2 * 16000 * 100)
        scores = self.predict_raw(random_init)

    #@profile
    def predict_raw(self, speech):
        """
        Predict intent on audio data.
        """
        features = self.processor(speech, sampling_rate=self.sampling_rate, return_tensors="pt", padding=True)
        input_values = features.input_values.to(self.device)
        attention_mask = features.attention_mask.to(self.device)
        with torch.no_grad():
            logits = self.model(input_values, attention_mask=attention_mask).logits
        if self.model_mode == "multi":
            scores = torch.sigmoid(logits).detach().cpu().numpy()
        else:
            scores = F.softmax(logits, dim=1).detach().cpu().numpy()#[0]
        return scores


class IntentGuessONNX(IntentBase):
    def __init__(self, onnx_model_name=INTENT_ONNX_MODEL, dtype=INTENT_ONNX_DTYPE, *args, **kwargs):
        super().__init__(*args, **kwargs)
        so = onnxruntime.SessionOptions()
        so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        # so.enable_profiling = True
        self.ort_session = onnxruntime.InferenceSession(os.path.join(INTENT_MODELBASEDIR, onnx_model_name),
                                                        so, providers=[
            ('CUDAExecutionProvider', {"cudnn_conv_algo_search": "DEFAULT"}),
            'CPUExecutionProvider'])  # load onnx model
        log.debug("Loading model %s" % onnx_model_name)
        if dtype == "fp16":
            self.dtype = np.float16
        else:
            self.dtype = np.float32
        # warmup
        random_init = np.random.rand(2 * 16000)
        random_init2 = np.random.rand(2 * 16000 * 10)
        random_init = [np.random.rand(5 * 16000) for n in range(5)]
        scores = self.predict_raw(random_init)

    #@profile
    def predict_raw(self, speech):
        features = self.processor(speech,
                                  sampling_rate=self.sampling_rate,
                                  return_tensors="np", padding=True)
        input_values = features.input_values
        io_binding = self.ort_session.io_binding()
        io_binding.bind_cpu_input("audio", input_values)
        io_binding.bind_output("intent")
        self.ort_session.run_with_iobinding(io_binding)
        ort_outs = io_binding.copy_outputs_to_cpu()[0]
        scores = torch.sigmoid(torch.Tensor(ort_outs)).numpy()
        return scores


class IntentThread(StoppableThread):
    def __init__(self, intent_model, input_queue):
        super().__init__()
        self.input_queue = input_queue
        self.timesum = datetime.timedelta(0)
        self.reqcnt = 0
        self.req_avg_cnt = 0
        self.respavg = datetime.timedelta(0)
        self.initavg = True
        self.start_time = time.time()
        self.reqavg = 0
        self.max_reqavg = 0
        self.model = intent_model

        self.reqcnt = 0
        self.reqtime = datetime.timedelta(0)
        self.reqstat = {n + 1: {"count": 0, "timesum": datetime.timedelta(0)} for n in range(50)}
        self.warmup = True

    def getall(self, max_num=5, greedy=True):
        """
        Get data from input queue. Setting greedy returns all data, otherwise only 1 is returned.
        :param greedy: bool, return all or 1
        :max num: limit batch load
        :return: list of data
        """
        cnt = 0
        retval = []
        if not greedy:
            retval.append(self.input_queue.get())
            return retval
        else:
            while True:
                try:
                    retval.append(self.input_queue.get(False))
                    cnt += 1
                    if cnt >= max_num:
                        return retval
                except Empty:
                    if len(retval) > 0:
                        return retval
                    else:
                        retval.append(self.input_queue.get())
                        return retval

    def run(self):
        while True:
            items = self.getall()
            start = time.time()
            speech = [d[0] for d in items]
            # speech = speech * 5  # profiling test
            scores = self.model.predict_raw(speech)
            reqtime = datetime.timedelta(seconds=time.time() - start)
            if len(scores) > 1:
                log.info("Queue fill %d" % len(scores))
            # if log.level == DEBUG:
            #     self.reqcnt += len(scores)
            #
            #     if self.initavg:
            #         self.initavg = False
            #         self.respavg = reqtime
            #     self.respavg = (self.respavg * 9.0 + reqtime) / 10.0
            #     self.timesum += reqtime
            #     runtime_s = int(time.time() - self.start_time)
            #     if runtime_s > 5:
            #         self.reqavg = self.req_avg_cnt / runtime_s
            #         self.max_reqavg = max(self.reqavg, self.max_reqavg)
            #         self.req_avg_cnt = 0
            #         self.start_time = time.time()
            #     else:
            #         self.req_avg_cnt += len(scores)
            #
            #     log.info("INT: %s, %s, %d, %s, %0.3f, %0.3f" %
            #               (str(reqtime), str(self.respavg), self.reqcnt, runtime_s, self.reqavg, self.max_reqavg))
            if self.warmup:
                self.warmup = False
            else:
                self.reqcnt += len(speech)
                self.reqtime += reqtime
                self.reqstat[len(speech)]["count"] += 1
                self.reqstat[len(speech)]["timesum"] += reqtime
                log.info("INT STAT Reqcnt: %d, Avg: %s" % (self.reqcnt, self.reqtime / self.reqcnt))
                log.info(str([(k, v["count"], str(v["timesum"] / v["count"] / k)) for k, v in self.reqstat.items() if
                              v["count"] != 0]))
            decoded_scores = [self.model.intent_decode(scores[n]) for n in range(len(items))]

            dc = [{lb: float(sc) for lb, sc in decoded_scores[n]["Intent"].items() if float(sc) > 0.5} for n in range(len(items))]
            log.info("INT %s, %s" % (str([(items[n][2], str(dc[n])) for n in range(len(items))]), reqtime))
            [items[n][1].put(dc[n]) for n in range(len(items))]
