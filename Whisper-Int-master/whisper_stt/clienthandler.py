# import sys
import struct
import numpy as np
from vad_rnn import VadRNN
from utils import StoppableThread, shift5, strippunct
import select
import scipy.io.wavfile
import soundfile as sf
# from threading import Thread, Condition
from queue import Queue, Empty
from logging import DEBUG, INFO
from config import audioconfig, MAXFRAMES, COMMAND_INTERJECT, UTTERANCE_END, BYTELEN, VAD_DIR, VADFRAMES, \
    broken_threshold_config, stophalu, multilang_hallucinations, re_brackets, turbo_halu_stopwords, NON_ALPHA_LANG, \
    ALPHANUM_LANG, \
    intent_types, intent_longwait, intent_shortwait, \
    vad_config, \
    unwanted_chars, halu_at_end
import time
import socket
import re
import datetime
import torch
import json
from stt_model import APIWhisper, AudioData
from profilestat import profile
import string

from logutils import logger, logger_settings

log = logger.getLogger(logger_settings.loggerName)

SR = audioconfig["sampling_rate"]
FRAMELEN_MS = audioconfig["framelen_ms"]

FRAMEDATALEN = audioconfig["framedatalen"]


class QueueItem(object):
    def __init__(self, socket_id, return_queue, audio, language="en", prompt="", prefix=""):
        self.audio_data = AudioData(audio=audio, language=language, prompt=prompt, prefix=prefix)
        self.socket_id = socket_id
        self.return_queue = return_queue


class Utterance(object):
    """
    Utterance lifecycle state machine functionality.
    """
    UT_IDLE = 0
    UT_WAITINTENT = 1
    UT_WAITTEXT = 2
    UT_COUNTDOWN = 3
    UT_READY = 4
    UT_WAIT = 5

    # this is used as a hacky placeholder to fill in when intent comes later than text
    DUMMY_TEXT = "$#&"

    statedbg = ["idle", "w_intent", "w_text", "cntdown", "ready", "wait"]

    def __init__(self, sock_no, timeout_s=3, short_timeout_s=1.5):
        """
        init
        :param sock_no: socket port no, to display in debug messages
        :param timeout_s: time to wait after "broken" statement
        """
        self.state = self.UT_IDLE
        self.havetext = False
        self.haveintent = False
        self.intent = []
        self.text = []
        self.score = []
        self.timeout_s = timeout_s
        self.statement_timeout_s = short_timeout_s  # this is set dynamically later on, this is a max value
        self.broken = ("", {}, {})
        self.utterance = ""
        self.sock_no = sock_no
        self.windowcheck = False
        self.stitched_text = ("", {}, {})
        self.intentbuff = []
        self.scorebuff = []

    def _update(self):
        """
        State machine core.
        """
        initial = (self.statedbg[self.state], self.haveintent, self.havetext)
        if self.state == self.UT_IDLE or self.state == self.UT_WAIT:
            if self.havetext:
                self.havetext = False
                self.state = self.UT_WAITTEXT
                if self.haveintent:
                    self.haveintent = False
                    self.state = self.UT_READY
            elif self.haveintent:
                self.haveintent = False
                self.state = self.UT_WAITINTENT
        elif self.state == self.UT_WAITTEXT:
            if self.haveintent:
                self.haveintent = False
                self.state = self.UT_READY
        elif self.state == self.UT_WAITINTENT:
            if self.havetext:
                self.havetext = False
                self.state = self.UT_READY
        elif self.state == self.UT_COUNTDOWN:
            if self.havetext:
                self.havetext = False
                self.state = self.UT_WAITTEXT
                if self.haveintent:
                    self.haveintent = False
                    self.state = self.UT_READY
            elif self.haveintent:
                self.haveintent = False
                self.state = self.UT_WAITINTENT
        elif self.state == self.UT_READY:
            if self.havetext:
                self.havetext = False
                self.state = self.UT_WAITTEXT
                if self.haveintent:
                    self.haveintent = False
                    self.state = self.UT_READY
            elif self.haveintent:
                self.haveintent = False
                self.state = self.UT_WAITINTENT
        log.info("%d UPDATE STATE from %s to %s" % (
            self.sock_no, str(initial), str((self.statedbg[self.state], self.haveintent, self.havetext))))

    def _readyhelper(self, final_state):
        initial = (self.statedbg[self.state], self.haveintent, self.havetext)
        #if len(self.text) > 0 and len(self.intent) > 0:
        if self.text and self.intent:
            log.warning("%d Intent and text set at same time...using last %s, %s" % (
                self.sock_no, str(self.text), str(self.intent)))
            self.havetext = True
            self.haveintent = True
            self.text = [self.text[-1]]
            self.intent = [self.intent[-1]]
            self.score = [self.score[-1]]
            self._update()
        elif self.text:
            self.havetext = True
            self._update()
        elif self.intent:
            self.haveintent = True
            self._update()
        else:
            self.state = final_state
        log.info("%d HELPER UPDATE STATE from %s to %s" % (
            self.sock_no, str(initial), str((self.statedbg[self.state], self.haveintent, self.havetext))))

    def is_ready(self, speaking):
        self.intentbuff = self.intent.copy()
        self.scorebuff = self.score.copy()
        retval = False
        if self.state == self.UT_READY:
            log.debug("%d IS_READY %s %s" % (self.sock_no, str(self.intent), str(self.text)))
            #if speaking or (self.intent and ("question" not in self.intent[0])):
            if speaking or (self.intent and (any([int_t in intent_longwait["types"] + intent_shortwait["types"] for int_t in self.intent[0]]))):
                if speaking:
                    log.info("%d Still speaking!!!" % self.sock_no)
                self.broken = (self.text.pop(0) if self.text else '',
                               self.intent.pop(0) if self.intent else {},
                               self.score.pop(0) if self.score else {})
                self._readyhelper(self.UT_COUNTDOWN)
                self.windowcheck = True
                retval = False
                if any([int_t in intent_shortwait["types"] for int_t in self.broken[1]]):
                    wordcnt = self.broken[0].count(" ")
                    self.statement_timeout_s = min(float(intent_shortwait["time_s"]), 0.5 + wordcnt * 0.1)
            else:
                if self.intent:
                    self.intent.pop(0)
                if self.text:
                    self.utterance = self.text.pop(0)
                else:
                    self.utterance = self.broken[0]
                self._readyhelper(self.UT_IDLE)
                retval = True
        elif self.state == self.UT_COUNTDOWN:
            if speaking:
                # log.info("Still speaking!!! (after timeout, time reset)")
                self.readytime = time.time()
            elif any([int_t in intent_longwait["types"] for int_t in self.broken[1]]) and time.time() - self.readytime > self.timeout_s or \
                    any([int_t in intent_longwait["types"] for int_t in self.stitched_text[1]]) and time.time() - self.readytime > self.timeout_s or \
                    any([int_t in intent_shortwait["types"] for int_t in self.broken[1]]) and time.time() - self.readytime > self.statement_timeout_s or \
                    any([int_t in intent_shortwait["types"] for int_t in self.stitched_text[1]]) and time.time() - self.readytime > self.statement_timeout_s:
                log.info(
                    "%s text TIMEOUT %d text %s intent %s broken %s stitch %s window %s state %s timeout_s (%d %0.2f)" %
                    (str(self.broken[1]), self.sock_no, str(self.text), str(self.intent), str(self.broken),
                     str(self.stitched_text), str(self.windowcheck), self.statedbg[self.state], self.timeout_s,
                     self.statement_timeout_s))
                log.info("Buff %s intentbuff, %s scorebuff." % (self.intentbuff, self.scorebuff))
                if self.broken[0]:
                    text = self.broken[0]
                    retval = True
                elif self.stitched_text:
                    text = self.stitched_text[0]
                    self.broken = (self.stitched_text[0], self.stitched_text[1], self.stitched_text[2])
                    self.stitched_text = ("", {}, {})
                    retval = True
                else:
                    text = ""
                    retval = False
                self.utterance = text
                self._readyhelper(self.UT_IDLE)
        return retval

    def discard_text(self):
        if len(self.intent) > len(self.text):
            self.intent.pop(0)
        if len(self.score) > len(self.text):
            self.score.pop(0)
        if self.state == self.UT_WAITINTENT:
            self.state = self.UT_IDLE
        log.info("DISCARD TEXT %d text %s intent %s broken %s stitch %s window %s state %s" %
                 (self.sock_no, str(self.text), str(self.intent), str(self.broken), str(self.stitched_text),
                  str(self.windowcheck), self.statedbg[self.state]))
        if self.broken[0] and self.broken[0] != self.DUMMY_TEXT:
            self.text = [self.broken[0]]
            self.intent = [self.broken[1]]
            self.score = [self.broken[2]]
            self._readyhelper(self.UT_IDLE)
        elif self.stitched_text[0]:
            self.utterance = self.stitched_text[0]
            self.broken = (self.stitched_text[0], self.stitched_text[1], self.stitched_text[2])
            self.stitched_text = ("", {}, {})
            log.info("DISCARD TEXT KEEP STITCHED %d text %s intent %s broken %s stitch %s window %s state %s" %
                     (self.sock_no, str(self.text), str(self.intent), str(self.broken), str(self.stitched_text),
                      str(self.windowcheck), self.statedbg[self.state]))
            if "broken" in self.broken[1]:  # we received a hiccup, that was thrown away, so continue countdown
                self._readyhelper(self.UT_COUNTDOWN)
            else:
                self._readyhelper(self.UT_READY)

    def set_text(self, text, score):
        self.readytime = time.time()
        self.text.append(text)
        self.score.append(score)
        self.havetext = True
        self._update()
        log.debug("SET TEXT %d text %s intent %s broken %s stitch %s window %s state %s" %
                  (self.sock_no, str(self.text), str(self.intent), str(self.broken), str(self.stitched_text),
                   str(self.windowcheck), self.statedbg[self.state]))

    def set_intent(self, intent):
        self.intent.append(intent)
        self.haveintent = True
        self._update()
        log.debug("SET INTENT %d text %s intent %s broken %s stitch %s window %s state %s" %
                  (self.sock_no, str(self.text), str(self.intent), str(self.broken), str(self.stitched_text),
                   str(self.windowcheck), self.statedbg[self.state]))


def check_gpumem():
    free, total = torch.cuda.mem_get_info()
    if free < total * 0.2:
        log.warn("Clearing CACHE!")
        torch.cuda.empty_cache()
    return free / 1024.0 / 1024.0 / 1024.0, total / 1024.0 / 1024.0 / 1024.0


class STTThread(StoppableThread):
    """
    Speech to text thread to feed stt model. Input is a queue with tuples of
     (audio data packets, reply-to queue, prompt text, prefix text). Prompt and prefix are possibly from previous
     results to enhance the current one.
    Output is a queue with model outputs (DecodingOutput from whisper).
    """

    def __init__(self, input_queue, stt, skip_prompt=True, skip_prefix=True, decoding_args={}, max_batch=5):
        """
        init
        :param input_queue: Queue, common que where clients put audio data from incoming sockets
        :param stt: speech to text model
        :param skip_prompt: bool use the prompt or not
        :param skip_prefix: bool use the prefix or not
        """
        super().__init__()
        self.input_queue = input_queue
        self.timesum = datetime.timedelta(0)
        self.reqcnt = 0
        self.req_avg_cnt = 0
        self.respavg = datetime.timedelta(0)
        self.initavg = True
        self.start_time = time.time()
        self.reqavg = 0
        self.testprompt = ''
        self.stt = stt
        self.skip_prompt = skip_prompt
        self.skip_prefix = skip_prefix
        self.max_batch = max_batch

    def getall(self, max_num=5, greedy=True):
        """
        Get data from input queue. Setting greedy returns all data, otherwise only 1 is returned.
        :param greedy: bool, return all or 1
        :param max_num: int limits returned data to avoid too big batches
        :max_num: int limit maximum number of data fetched to limit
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
                    if retval:
                        return retval
                    else:
                        retval.append(self.input_queue.get())
                        return retval

    def run(self):
        """
        Read audio data from input queue, pass it on to stt model and pass it back to relevant dataqueue.
        """
        while True:
            items = self.getall(max_num=self.max_batch)
            log.info("Items pulled %s" % str([d.socket_id for d in items]))
            start = time.time()
            if len(items) > 1:
                log.info("STT Queue fill: %d" % len(items))
            log.debug("cnt %d length %d" % (len(items), len(items[0].audio_data.audio)))
            log.info("GPUMEM free %02f, total %02f" % (check_gpumem()))
            result = self.stt.process([d.audio_data for d in items], {})

            if log.level == DEBUG:
                self.reqcnt += len(items)
                reqtime = datetime.timedelta(seconds=time.time() - start)
                if self.initavg:
                    self.initavg = False
                    self.respavg = reqtime
                self.respavg = (self.respavg * 9.0 + reqtime) / 10.0
                self.timesum += reqtime
                runtime_s = int(time.time() - self.start_time)
                if runtime_s > 5:
                    self.reqavg = self.req_avg_cnt / runtime_s
                    self.req_avg_cnt = 0
                    self.start_time = time.time()
                else:
                    self.req_avg_cnt += 1

                log.debug("PROC: %s, %s, %d, %s, %s"
                          " %s" % (str(reqtime), self.respavg, self.reqcnt, runtime_s, self.reqavg,
                                   str([r.text for r in result])))
            [items[i].return_queue.put(res) for i, res in enumerate(result)]  # if i < len(items)]
            # if len(items) >= 3:
            #     self.stop()
            #     return


def _is_hallucination_detected(normalized_text, sc):
    """
    Check if the given text is a hallucination based on multilang_hallucinations configuration.

    :param normalized_text: Normalized text (punctuation removed, lowercase)
    :param sc: Score object containing avg_logprob
    :return: True if hallucination is detected, False otherwise
    """
    for mh in multilang_hallucinations:
        if sc.avg_logprob > mh["threshold"]:
            return False
        for utterance in mh["utterances"]:
            if len(normalized_text.replace(utterance, "").strip()) == 0:
                return True
    return False


class Clienthandler(StoppableThread):
    """
    For each connected socket, a client thread is started. These read data from the socket, process the data with vad,
    after a certain amount of silence pass it on to the stt queue, read the reply and pass it back to the socket.
    """

    def __init__(self, stt_queue, intent_queue, sock, address, logprob_threshold, no_speech_th, comp_ratio_th, overlap,
                 window_s, dump_wavs):
        """
        init
        :param stt_queue: common stt queue for audio split by silence
        :param sock: communication socket
        :param address: client data for debug
        :param logprob_threshold: results below this are rejected
        :param no_speech_th: results above this are rejected
        :param comp_ratio_th: results below this are rejected
        :param overlap: buffer overlap in frames, this is used whe a processed chunk is phased out from the buffer
        :param window_s: when audio is longer than this it is processed, even when vad is True to avoid long processing times
        :param window_s: save processed audio for debug "<sockname>_<approx time>.wav
        """
        super().__init__()
        self.stt_queue = stt_queue
        self.intent_queue = intent_queue
        self.stt_dataqueue = Queue()
        self.intent_dataqueue = Queue()
        self.sock = sock
        self.sock.setblocking(True)
        self.address = address
        self.frontbuffer = np.empty(MAXFRAMES, dtype=np.float32)
        self.vadbuffer = np.zeros(VADFRAMES, dtype=bool)
        self.audio_queue = Queue()
        self.vad_queue = Queue()
        self.audio_out_queue = Queue()
        self.vad = VadRNN(audio_in_queue=self.audio_queue, vad_queue=self.vad_queue,
                          audio_out_queue=self.audio_out_queue, vad_dir=VAD_DIR)
        self.logprob_th = logprob_threshold

        self.no_speech_th = no_speech_th  # 0.6
        self.comp_ratio_threshold = comp_ratio_th  # 1.6
        self.overlap = overlap  # 2  #8 frames
        self.window_limit_frames = int(window_s * 1000 / audioconfig["framelen_ms"])

        self.utterance = Utterance(sock_no=self.address[1],
                                   timeout_s=intent_longwait["time_s"],
                                   short_timeout_s=intent_shortwait["time_s"])

        self.have_audio_data = False
        self.audio_buflen = FRAMEDATALEN * BYTELEN
        self.audio_chunks = [None] * self.audio_buflen
        self.audio_idx = 0
        self.audio_bytes_recd = 0
        self.vadfilterlength = 1

        self.dump_wavs = dump_wavs

        self.business = 0
        self.utterance_delta = datetime.timedelta(0)
        self.last_incoming = time.time()
        self.utterance_delta_limit = datetime.timedelta(seconds=30)
        self.params = {
            "disconnect_after_final": True,
            "allow_params": True,
            "send_early_text": False,
            "language": "en",
            "log_info": "",
            "id": str(self.address[1])
        }

    def set_params(self, params):
        for k, v in params.items():
            if k in self.params:
                if k == "log_info":
                    if len(v) > 0:
                        self.params['id'] = "".join([str(self.address[1]), " | ", str(v)])
                    else:
                        self.params['id'] = str(self.address[1])
                else:
                    self.params[k] = v
            else:
                log.warning("Non-default parameter setting %s" % (k))
                # TODO do anything else? Reply somehow?

    def howbusy_old(self):
        delta = datetime.timedelta(seconds=time.time() - self.last_incoming)
        if delta > self.utterance_delta_limit:
            delta = self.utterance_delta_limit
        self.utterance_delta = (self.utterance_delta * 9 + delta) / 10
        self.last_incoming = time.time()
        try:
            self.business = 1 / self.utterance_delta.total_seconds()
        except ZeroDivisionError:  # is this even possible?
            self.business = 100

    def howbusy(self):
        self.business = (self.business * 9 + sum(self.vadbuffer) / len(self.vadbuffer)) / 10

    def get_output(self, queried_queue, wait=False):
        """
        Read data from queue. Set wait for blocking mode.
        """
        messages = []
        #while len(messages) == 0:
        while not messages:
            messages = [queried_queue.get(wait) for _ in range(queried_queue.qsize())]
                #messages.append(queried_queue.get(wait))
            if not wait:
                return messages
        return messages

    def full_recv(self, datalen):
        """
        Receive all data from the socket.
        :param datalen: length of data to be received
        :return: bytes * datalen
        """
        chunks = [None] * datalen
        idx = 0
        bytes_recd = 0
        while bytes_recd < datalen:
            try:
                chunk = self.sock.recv(min(datalen - bytes_recd, datalen))
            except BlockingIOError:
                # this happens when socket is set to nonblocking mode, read gets ahead of sending from client
                time.sleep(0.00001)
                continue
            if chunk == b'':
                # time.sleep(0.001)
                # continue
                raise socket.error
            elif chunk == UTTERANCE_END:
                raise EOFError
            chunks[idx] = chunk
            idx += 1
            bytes_recd = bytes_recd + len(chunk)
        return b''.join(chunks[:idx])

    def state_report(self, msg):
        # signal status change to client
        encoded_text = json.dumps({"status": msg}).encode()
        status_data = b''.join([str(len(encoded_text)).ljust(8).encode(), encoded_text])
        return self._send_encoded(status_data)

    def send_stt(self, json_msg):
        encoded_text = json.dumps(json_msg).encode()
        data = b''.join([str(len(encoded_text)).ljust(8).encode(), encoded_text])
        return self._send_encoded(data)

    def _send_encoded(self, bin_data):
        try:
            self.sock.sendall(bytearray(bin_data))
        except ConnectionResetError:
            log.info("Client Disconnected (reset by peer) %s:%s" % (
                str(self.address[0]), str(self.address[1])))
            self.vad.stop()
            self.sock.close()
            return False
        return True

    def cleantext(self, txt):
        retval = re.sub(unwanted_chars, '', txt)
        if self.params["language"] in halu_at_end:
            for re_x in halu_at_end[self.params["language"]]:
                cl_txt = re.match(re_x, retval)
                if cl_txt:
                    retval = cl_txt.group("payload")
                    return retval
        return retval

    def partial_recv(self, buffer_fraction=4):
        """
        Receive some data from the socket. Fill up the buffer with a fixed amount of data, but do it in multiple
        turns to avoid blocking the socket writer part.
        :return: N/A
        """
        try:
            chunk = self.sock.recv(min(self.audio_buflen - self.audio_bytes_recd,
                                       int(self.audio_buflen / buffer_fraction)))
            if self.params.get("allow_params"):
                if COMMAND_INTERJECT in chunk:
                    self.params["allow_params"] = False
                    command_idx = chunk.index(COMMAND_INTERJECT)

                    datalen = len(chunk) - len(COMMAND_INTERJECT) - command_idx
                    numberlen = 4  # TODO has to be the same on both sides
                    if datalen < numberlen:
                        log.error("Datalen not received after command!")
                        # TODO what to do?
                        raise socket.error
                    # print("UFF", chunk[len(COMMAND_INTERJECT) + command_idx:
                    #                    len(COMMAND_INTERJECT) + command_idx + numberlen])
                    textlen = int(chunk[len(COMMAND_INTERJECT) + command_idx:
                                        len(COMMAND_INTERJECT) + command_idx + numberlen].decode().strip())
                    datalen -= numberlen
                    if datalen < textlen:
                        log.warning("Command data cut in the middle...")
                        resp_data = self.full_recv(textlen - datalen)
                        chunk = b''.join([chunk, resp_data])
                    try:
                        command = json.loads(
                            chunk[len(COMMAND_INTERJECT) + command_idx + numberlen:
                                  len(COMMAND_INTERJECT) + command_idx + numberlen + textlen].decode())
                        # print(command)
                        log.info("Command received from %s:%s, command: %s" %
                                 (str(self.address[0]), str(self.address[1]), str(command)))
                        self.set_params(command)
                    except Exception as e:
                        log.error(e)
                        log.error("Badly formatted command received. Ignored.")
                    datalen -= textlen
                    if command_idx > 0:
                        chunk = b''.join([chunk[:command_idx], chunk[-datalen:]])
                    else:
                        chunk = chunk[-datalen:]
                    if chunk == b'' or datalen == 0:
                        return
        except BlockingIOError:
            # this happens when socket is set to nonblocking mode, read gets ahead of sending from client
            return
        if chunk == b'':
            raise socket.error
        elif chunk == UTTERANCE_END:
            raise EOFError
        self.audio_chunks[self.audio_idx] = chunk
        self.audio_idx += 1
        self.audio_bytes_recd = self.audio_bytes_recd + len(chunk)

    #@profile
    def run(self):
        log.info("Connection from " + self.address[0] + ":" + str(self.address[1]))
        framecnt = 0
        firstframe = 0
        framecnt_proc = 0
        speaking = False
        havespeech = False
        VADALEN = 10
        vadarray = [False] * VADALEN
        prompt = []
        prefix = []
        sockets = [self.sock]
        i = 0
        re_endpunct = re.compile(r"\W+$")  # punctuation at end of alphanumeric
        re_punct = re.compile(r"\W+")  # punctuation

        while not self.stopped():
            start = time.time()
            read_sockets, write_sockets, error_sockets = select.select(sockets, sockets, sockets, 0)

            if self.sock in read_sockets:
                try:
                    if not self.have_audio_data:
                        self.partial_recv()
                        if self.audio_bytes_recd >= self.audio_buflen:
                            fdata = b''.join(self.audio_chunks[:self.audio_idx])
                            self.have_audio_data = True
                            self.audio_chunks = [None] * self.audio_buflen
                            self.audio_idx = 0
                            self.audio_bytes_recd = 0
                except socket.error:
                    log.info("Client Disconnected %s:%s" % (str(self.address[0]), str(self.address[1])))
                    self.vad.stop()
                    self.sock.close()
                    return
            if self.sock in error_sockets:
                log.error("%d %s" % (self.address[1], "socketerrorrrrrrrrr"))

            if self.sock in write_sockets:
                scores = self.get_output(self.stt_dataqueue, wait=False)
                intents = self.get_output(self.intent_dataqueue, wait=False)
                #if len(scores) > 0:
                if scores:
                    # TODO there is never more than 1
                    text = ""
                    score = {}
                    for sc in scores:
                        #sc.text = re.sub('[^a-zA-Z0-9?!\. ,\'"-]', '', sc.text)
                        # BLANK_AUDIO] is output by retrained model TODO why?
                        normalized_text = sc.text.translate(str.maketrans('', '', string.punctuation)).strip().lower()

                        if self.logprob_th < sc.avg_logprob and \
                                sc.no_speech_prob < self.no_speech_th and \
                                sc.compression_ratio < self.comp_ratio_threshold and \
                                not any(wrd in sc.text for wrd in turbo_halu_stopwords) and \
                                not _is_hallucination_detected(normalized_text, sc):
                            # last_score = scores[0]
                            text = " ".join([text, sc.text])
                            log.info("%s Partial text: %s" % (self.params['id'], text))
                            score = {"avg_logprob": round(sc.avg_logprob, 3),
                                     "speech_prob": round(1 - sc.no_speech_prob, 3),
                                     "comp_ratio": round(sc.compression_ratio, 3)}
                        else:
                            log.info("Discarded IMPROBABLE TEXT: %s %s %s" % (
                                self.params['id'], sc.text, self.utterance.statedbg[self.utterance.state]))
                            log.info("PARAMS %s log prob %.02f, no_speech %.02f, comp ratio %.02f" %
                                     (self.params['id'], sc.avg_logprob, sc.no_speech_prob,
                                      scores[0].compression_ratio))
                            if self.utterance.state == self.utterance.UT_WAIT:  # text is faster than intent (fast api can do that)
                                text = self.utterance.DUMMY_TEXT
                                log.info(
                                    "TO BE DISCARDED TEXT %s text %s intent %s broken %s stitch %s window %s state %s" %
                                    (self.params['id'], str(self.utterance.text), str(self.utterance.intent),
                                     str(self.utterance.broken), str(self.utterance.stitched_text),
                                     str(self.utterance.windowcheck), self.utterance.statedbg[self.utterance.state]))
                                #if len(self.utterance.broken[0]) > 0:
                                if self.utterance.broken[0]:
                                    self.utterance.set_text(self.utterance.broken[0], self.utterance.broken[2])
                                    self.utterance.set_intent(self.utterance.broken[1])
                                    self.utterance.broken = ("", {}, {})
                            else:
                                self.utterance.discard_text()
                                # throw out improbable text TODO make this dependent on reason
                            log.debug("%s Setting buf firstframe %d framecnt_proc %d" % (
                                self.params['id'], firstframe, framecnt_proc))
                            firstframe = max(0, framecnt_proc - self.overlap)
                            prompt = ""
                            prefix = ""
                    #if len(text) > 0:
                    if text:
                        self.utterance.set_text(self.cleantext(text).strip(), score)
                #if len(intents) > 0:
                if intents:
                    self.utterance.set_intent(intents[0])
                previous_utterance_state = self.utterance.state
                if self.utterance.is_ready(havespeech):
                    log.debug("READY %s %s %s %s" % (
                        self.params['id'], str(self.utterance.text), str(self.utterance.intent),
                        self.utterance.statedbg[self.utterance.state]))
                    # this can happen when bad text came faster than intent... (fast backend)
                    if self.utterance.utterance == self.utterance.DUMMY_TEXT:
                        self.utterance.discard_text()
                    else:
                        proc_time = datetime.timedelta(seconds=time.time() - proc_start)
                        punct_match = re_punct.match(self.utterance.utterance)
                        # in a latin char language and contains any letter, or not only punctuation
                        if (self.params["language"] in ALPHANUM_LANG and not re.search('[a-zA-Z0-9]', self.utterance.utterance)) or\
                                punct_match and punct_match.span()[1] - punct_match.span()[0] == len(self.utterance.utterance):
                            log.info("NOT SENDING NON ALPHANUMERIC: %s %s %s" % (
                                self.params['id'], self.utterance.utterance, str(proc_time)))
                        else:
                            #if len(self.utterance.stitched_text[0]) > 0:
                            if self.utterance.stitched_text[0]:
                                log.info("Stitching %s %s" % (self.params['id'], self.utterance.stitched_text))
                                fulltext = self.utterance.stitched_text[0] + " " + self.utterance.utterance
                                self.utterance.stitched_text = ("", {}, {})
                            else:
                                # find index of first alphanumeric avoid starting with "."
                                try:
                                    startidx = self.utterance.utterance.find(
                                        next(filter(str.isalnum, self.utterance.utterance)))
                                except Exception as e:
                                    log.warning(f"Find first alpha fail {self.params['id']}, {self.utterance.utterance}, {e}")
                                    startidx = 0
                                fulltext = self.utterance.utterance[startidx:]
                            # TODO different rules for prompt/prefix from text
                            prompt = self.utterance.utterance
                            prefix = self.utterance.utterance
                            responsedata = {"text": fulltext.strip(),
                                            "intent": self.utterance.intentbuff[0] if self.utterance.intentbuff else self.utterance.broken[1],
                                            "score": self.utterance.scorebuff[0] if self.utterance.scorebuff else self.utterance.broken[2]
                                            }
                            log.debug("UFF %s : %s, %s" % (self.params['id'], self.utterance.broken, responsedata))
                            log.debug("%s %s %s %s %s" % ("broken" in responsedata["intent"],
                                                          responsedata["text"].count(' ') < broken_threshold_config[
                                                              "syllables"],
                                                          responsedata["score"].get("avg_logprob",
                                                                                    broken_threshold_config[
                                                                                        "avg_logprob_th"]) >
                                                          broken_threshold_config["avg_logprob_th"],
                                                          responsedata["score"].get("speech_prob",
                                                                                    broken_threshold_config[
                                                                                        "speech_th"]) >
                                                          broken_threshold_config["speech_th"],
                                                          responsedata["score"].get("comp_ratio",
                                                                                    broken_threshold_config[
                                                                                        "comp_ratio_th"]) <
                                                          broken_threshold_config["comp_ratio_th"]))
                            # this was a timeout, using stricter criteria
                            if (("broken" in responsedata["intent"] and responsedata["text"].count(' ') <
                                 broken_threshold_config["syllables"]) or
                                strippunct(responsedata["text"]).lower() in stophalu) and \
                                    (responsedata["score"].get("avg_logprob",
                                                               broken_threshold_config["avg_logprob_th"]) <
                                     broken_threshold_config["avg_logprob_th"] or
                                     responsedata["score"].get("speech_prob", broken_threshold_config["speech_th"]) <
                                     broken_threshold_config["speech_th"] or
                                     responsedata["score"].get("comp_ratio", broken_threshold_config["comp_ratio_th"]) >
                                     broken_threshold_config["comp_ratio_th"]):

                                log.info("Discarded BROKEN TEXT: %s %s %s" % (self.params['id'],
                                                                              responsedata,
                                                                              self.utterance.statedbg[
                                                                                  self.utterance.state]))
                                self.utterance.broken = ("", {}, {})
                                self.utterance.discard_text()
                            else:
                                log.info("TEXT: %s %s %s" % (self.params['id'], str(proc_time), fulltext))
                                # encoded_text = json.dumps(responsedata).encode()
                                # score_data = b''.join([str(len(encoded_text)).ljust(8).encode(), encoded_text])
                                if not self.send_stt(responsedata):
                                    return
                                # we don't need these anymore
                                self.utterance.broken = ("", {}, {})
                                self.utterance.stitched_text = ("", {}, {})

                        firstframe = max(0, framecnt_proc - self.overlap)
                        log.debug("%s Setting buf firstframe %d framecnt_proc %d" % (
                            self.params['id'], firstframe, framecnt_proc))
                elif self.utterance.windowcheck:
                    self.utterance.windowcheck = False
                    # if it is getting close to force process limit TODO to config
                    if framecnt - firstframe > 0.8 * self.window_limit_frames:
                        proc_time = datetime.timedelta(seconds=time.time() - proc_start)
                        log.info("NOT READY but almost %s: %s %s" % (
                            self.params['id'], self.utterance.broken[0], str(proc_time)))
                        # prompt = last_score.text
                        prefix = self.utterance.broken[0]
                        clean_utterance = self.utterance.broken[0]
                        if "broken" in self.utterance.broken[1]:
                            clean_utterance = re_endpunct.sub("", self.utterance.broken[0])
                            # self.utterance.stitched_text = (" ".join([self.utterance.stitched_text[0], clean_utterance]),
                            #                                 self.utterance.broken[1],
                            #                                 self.utterance.broken[2])
                            # self.utterance.broken = ("", {}, {})
                            prev_state = self.utterance.state
                            self.utterance.state = self.utterance.UT_COUNTDOWN
                            log.info("%s setting state from %s to %s" % (self.params['id'],
                                                                         self.utterance.statedbg[prev_state],
                                                                         self.utterance.statedbg[self.utterance.state]))
                        # else:
                        self.utterance.stitched_text = (" ".join([self.utterance.stitched_text[0], clean_utterance]),
                                                        self.utterance.broken[1],
                                                        self.utterance.broken[2])
                        self.utterance.broken = ("", {}, {})

                        log.info("Stitched text %s %s" % (self.params['id'], self.utterance.stitched_text))
                        firstframe = max(0, framecnt_proc - self.overlap)
                        log.debug("%s Setting buf firstframe %d framecnt_proc %d" % (
                            self.params['id'], firstframe, framecnt_proc))
                if self.utterance.state == self.utterance.UT_COUNTDOWN and \
                        previous_utterance_state != self.utterance.UT_COUNTDOWN:
                    self.state_report("havetext")
                    if self.params.get("send_early_text"):
                        log.debug(self.utterance.text)
                        log.debug(self.utterance.broken)
                        log.debug(self.utterance.stitched_text)
                        resp_src = self.utterance.broken if len(self.utterance.broken[0]) > len(self.utterance.stitched_text[0])\
                            else self.utterance.stitched_text
                        responsedata = {"text": resp_src[0].strip(),
                                        "intent": resp_src[1],
                                        "score": resp_src[2],
                                        "early": True
                                        }
                        if not self.send_stt(responsedata):
                            return
            if self.have_audio_data:
                self.have_audio_data = False
                start = time.time()
                self.vad.audio_in_queue.put(fdata)

                vad_queue_time = datetime.timedelta(seconds=time.time() - start)

                formatstr = '%ih' % FRAMEDATALEN
                frame = struct.unpack(formatstr, fdata)
                npframe = np.fromiter(frame, dtype=np.float32, count=len(frame))
                rms = np.sqrt(np.mean(npframe ** 2))
                framedata = torch.torch.FloatTensor(npframe)
                framedata /= (1 << 15)  # 32768.0

                try:
                    self.frontbuffer[(framecnt) * len(framedata): (framecnt + 1) * len(framedata)] = framedata
                except ValueError as e:
                    log.error(e)
                    log.error(
                        "%s framecnt: %d, len(framedata): %d, %d %d %d" % (self.params['id'], framecnt, len(framedata),
                                                                           len(self.frontbuffer),
                                                                           (framecnt) * len(framedata),
                                                                           (framecnt + 1) * len(framedata)))

                if (framecnt + 1) * FRAMEDATALEN >= len(self.frontbuffer):
                    self.frontbuffer = shift5(self.frontbuffer, -len(framedata), 0)
                    self.vadbuffer = shift5(self.vadbuffer, -1, 0)
                    firstframe = max(0, firstframe - 1)
                else:
                    framecnt += 1

                log.debug("%s framecnt %d firstframe %d %s, %d %s" % (
                    self.params['id'], framecnt, firstframe, round(framecnt / 4, 2), self.overlap,
                    self.utterance.statedbg[self.utterance.state]))

                restart = time.time()
                vadval = self.vad.get_output(wait=5)
                vad_val_time = datetime.timedelta(seconds=time.time() - restart)
                # havespeech = any([v[0] > 0.5 for v in vadval])
                vadarray = shift5(vadarray, -1, False)
                vadarray[-1] = sum([int(v[0] > vad_config["threshold"]) for v in vadval]) >= vad_config["votecount"]
                # havespeech = sum([int(v[0] > 0.5) for v in vadval]) >= 2
                havespeech = any(vadarray[-self.vadfilterlength:]) and rms > vad_config["rms_threshold"]
                self.vadbuffer[framecnt - 1] = havespeech
                self.howbusy()
                # log.debug("vadbuffer %s" % str(self.vadbuffer))
                passed_time = datetime.timedelta(seconds=time.time() - start)

                # start = time.time()
                # TODO this can get inaccurate, maybe runs multiple times on same frame? late audio is offset to later ts
                ts = FRAMELEN_MS * (i + 1)
                # if passed_time.microseconds > 100000:
                #     print("%d %s %s %s %s" % (self.sock.fileno(), str(ts), "VADTIME", passed_time, vad_val_time))
                #     print("%s %s %s %s %s" % (vad_times[0], vad_times[1], vad_times[2], vad_times[3], vad_times[4]))
                log.debug("%s time %s %s" % (self.params['id'], str(ts), str(vadarray)))
                log.debug("%s time %s %s" % (self.params['id'], str(ts), str(havespeech)))
                log.debug("%s VAD %s %s %s %s" % (self.params['id'], str(vadval), passed_time, vad_queue_time, vad_val_time))
                log.debug("%s rms %.3f" % (self.params['id'], rms))

                i += 1

                # timeout to force processing
                force_processing = speaking and (
                        framecnt - firstframe >= self.window_limit_frames
                ) and not (
                        self.utterance.state in [self.utterance.UT_WAITTEXT,
                                                 self.utterance.UT_WAITINTENT,
                                                 self.utterance.UT_WAIT]
                ) and (
                                           sum(self.vadbuffer[firstframe: framecnt]) / (
                                           framecnt - firstframe) > 0.75)  # TODO config

                if not speaking and havespeech:
                    speaking = True
                    self.state_report("havespeech")

                # passed_time = datetime.timedelta(seconds=time.time() - start)
                # print("RAN", passed_time)

                if force_processing:
                    log.info("%s Force processing, %d > %d" % (self.params['id'], framecnt - firstframe,
                                                               self.window_limit_frames))
                    log.debug("%s %02f" % (str(self.vadbuffer[firstframe: framecnt]),
                                           sum(self.vadbuffer[firstframe: framecnt]) / framecnt - firstframe))

                if not havespeech or force_processing:
                    if speaking and not (self.utterance.state in [self.utterance.UT_WAIT,
                                                                  self.utterance.UT_WAITINTENT,
                                                                  self.utterance.UT_WAITTEXT]):
                        proc_start = time.time()
                        if sum(self.vadbuffer[firstframe: framecnt]) / (framecnt - firstframe) < 0.75:  # TODO config
                            # data is silence heavy
                            log.debug(self.vadbuffer[firstframe: framecnt])
                            fi, = np.where(self.vadbuffer[firstframe: framecnt] == True)
                            if len(fi) > 0:
                            # print(fi)
                            # if fi:
                                firstframe = max(firstframe, fi[0] + firstframe - 6)  # 1.5 secs lead
                                log.debug(
                                    "%s removing frontal silence firstframe set to %d" % (self.params['id'], firstframe))

                        log.debug("%s proc start" % self.params['id'])
                        log.debug("%s PREFIX %s" % (self.params['id'], prefix))
                        log.debug("%s STATS %s %s" % (self.params['id'], str(vadval), str(
                            [havespeech, speaking, force_processing, self.utterance.statedbg[self.utterance.state],
                             firstframe, framecnt])))
                        if self.dump_wavs:
                            # scipy.io.wavfile.write(str(self.params['id']) + "_" + str(ts) + '_temp.wav', 16000,
                            #                        self.frontbuffer[
                            #                        firstframe * len(framedata): framecnt * len(framedata)])
                            sf.write(str(self.params['id']) + "_" + str(ts) + '_temp.wav',
                                     self.frontbuffer[firstframe * len(framedata): framecnt * len(framedata)],
                                     16000, 'PCM_16'
                            )
                        self.stt_queue.put(QueueItem(
                             audio=self.frontbuffer[firstframe * len(framedata): framecnt * len(framedata)],
                             return_queue=self.stt_dataqueue,
                             prompt=prompt,
                             prefix=prefix,
                             language=self.params["language"],
                             socket_id=self.params['id']))
                        self.intent_queue.put(
                            (self.frontbuffer[firstframe * len(framedata): framecnt * len(framedata)],
                             self.intent_dataqueue,
                             self.params['id']))
                        prev_state = self.utterance.state

                        self.utterance.state = self.utterance.UT_WAIT
                        self.state_report("processing")

                        log.info("%s Processing new audio set state from %s to %s framecount %d %s" % (
                            self.params['id'], self.utterance.statedbg[prev_state],
                            self.utterance.statedbg[self.utterance.state], framecnt - firstframe, str(ts)))
                        # print([(lang,lq.qsize()) for lang, lq in self.stt_queue.items()])
                        if self.stt_queue.qsize() >= 2:
                            self.vadfilterlength = 3
                        else:
                            self.vadfilterlength = 2

                        framecnt_proc = framecnt
                        speaking = False
            else:
                time.sleep(0.00001)


class APIClienthandler(Clienthandler):
    """
    Clienthandler for Whisper API. Does not use local stt model, starts a dummy stt thread for making api calls.
    This way it is compatible with inherited class.
    """

    def __init__(self, queryqueue, intent_queue, sock, address, logprob_threshold, no_speech_th, comp_ratio_th, overlap,
                 window_s, dump_wavs):
        """
        init
        see base class +
        Own stt thread is spawned to make API calls.
        """
        super().__init__(queryqueue, intent_queue, sock, address, logprob_threshold, no_speech_th, comp_ratio_th,
                         overlap, window_s, dump_wavs)
        self.stt_queue = Queue()
        self.api_processor = APIWhisper(logprob_threshold=logprob_threshold, comp_ratio_threshold=comp_ratio_th,
                                        no_speech_th=no_speech_th)
        self.stt_gen = STTThread(self.stt_queue, self.api_processor, skip_prompt=True, skip_prefix=True,
                                 decoding_args={}, max_batch=1)
        self.stt_gen.daemon = True
        self.stt_gen.start()