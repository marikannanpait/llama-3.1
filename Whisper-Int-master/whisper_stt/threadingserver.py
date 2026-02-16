import logutils.exception_log
import torch
from stt_model import WhisperSTT, FastWhisperSTT, APIWhisper

import time
# import datetime
import socket
from queue import Queue, Empty
from whisper.whisper import available_models
from whisper.whisper.tokenizer import LANGUAGES, TO_LANGUAGE_CODE
import argparse
from config import audioconfig, threshold_config, clienthandler_config, MAXFRAMES, UTTERANCE_END, BYTELEN, VAD_DIR
from intent import IntentGuess, IntentThread, IntentGuessONNX


import logutils.logger_settings as ls
from logutils import logger
from profilestat import profile

from clienthandler import Clienthandler, STTThread, APIClienthandler


def get_opts():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        choices=sorted(LANGUAGES.keys())
        + sorted([k.title() for k in TO_LANGUAGE_CODE.keys()]),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tiny",
        #choices=available_models(),
    )
    parser.add_argument(
        "--task",
        type=str,
        default="transcribe",
        choices=["transcribe", "translate"],
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="device to use for PyTorch inference",
    )
    parser.add_argument(
        "--beam_size",
        "-b",
        type=int,
        default=5,
        help="Beam search size."
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=0,
        help="Temperature for greedy search",
    )
    # parser.add_argument(
    #     "--logprob_threshold",
    #     type=float,
    #     default=-1.0,
    #     help="Below this no text is returned.",
    # )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Logging level is debug.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8888,
        help="Port number of websocker server",
    )
    parser.add_argument(
        "--max_batch",
        type=int,
        default=5,
        help="Maximum number of batches to process",
    )
    parser.add_argument(
        "--api_limit",
        type=int,
        default=10,
        help="If the number of 'busy' clients is higher than this an API client is created.",
    )
    parser.add_argument(
        "--busy_th",
        type=float,
        default=0.6,
        help="Request / s, clients busier than this are considered 'busy'. Determines API client creation.",
    )
    parser.add_argument(
        "--whisper_backend",
        type=str,
        default="basic",
        choices=["basic", "fast", "api", "mixed"],
    )
    parser.add_argument(
        "--fast_modeldir",
        type=str,
        default="",
    )
    parser.add_argument(
        "--intent_backend",
        type=str,
        default="basic",
        choices=["basic", "fast"],
    )
    parser.add_argument(
        "--use_prompt",
        action="store_true",
        help="use previous text as prompt",
    )
    parser.add_argument(
        "--skip_prefix",
        action="store_true",
        help="use previous text as prefix",
    )
    parser.add_argument(
        "--dump_wavs",
        action="store_true",
        help="write audio chunks to disk for debugging",
    )
    opts = parser.parse_args()

    if opts.beam_size <= 0:
        opts.beam_size = None

    if opts.temperature < 0:
        opts.temperature = 0

    return opts.__dict__


if __name__ == '__main__':
    # import multiprocessing as mp
    # mp.set_start_method('spawn')

    args = get_opts()
    strargs = str(args)
    l_level = args.pop("debug")

    port = args.pop("port")
    no_prompt = args.pop("use_prompt")
    no_prompt = not no_prompt
    no_prefix = args.pop("skip_prefix")

    #logprob_threshold = args.pop("logprob_threshold")
    dump_wavs = args.pop("dump_wavs")
    max_batch = args.pop("max_batch")
    whisper_backend = args.pop("whisper_backend")
    intent_backend = args.pop("intent_backend")

    api_limit = args.pop("api_limit")
    business_api_th = args.pop("busy_th")

    # Server Socket
    HOST = socket.gethostname()

    VERSION = 1.3

    logfileName = "whisper_" + str(time.strftime('%Y-%m-%d')) + "_" + str(port) + ".log"
    log = logger.configureLogger(ls.loggerName, fileName=logfileName, consoleLogging=False, rotationCompressed=False)
    log.info("Starting program %s, model: %s" % (VERSION, str(args["model"])))
    log.info("Called with: %s" % strargs)
    if l_level:
        log.setLevel('DEBUG')
    else:
        log.setLevel('INFO')

    SR = audioconfig["sampling_rate"]
    FRAMELEN_MS = audioconfig["framelen_ms"]

    FRAMEDATALEN = audioconfig["framedatalen"]

    queryqueue = Queue()
    #queryqueue = {k: Queue() for k in LANG_CODES}
    if whisper_backend == "fast":
        STTmod = FastWhisperSTT(args)
        # max_batch = 4
    elif whisper_backend == "api":
        # STTmod = APIWhisper(logprob_threshold=threshold_config["avg_logprob_th"],
        #                     comp_ratio_threshold=threshold_config["comp_ratio_th"],
        #                     no_speech_th=threshold_config["no_speech_th"])
        # max_batch = 1
        pass
    else:  # "basic", "mixed"
        fast_model = args.pop("fast_modeldir")  # unused
        STTmod = WhisperSTT(args)

    if whisper_backend != "api":
        stt_gen = STTThread(queryqueue, STTmod, no_prompt, no_prefix, decoding_args=args, max_batch=max_batch)
        stt_gen.daemon = True
        stt_gen.start()

    intentqueue = Queue()
    if intent_backend == "fast":
        intent_model = IntentGuessONNX()
    else:
        intent_model = IntentGuess()
    intent_gen = IntentThread(intent_model, intentqueue)
    intent_gen.daemon = True
    intent_gen.start()

    clientlist = []

    try:
        with socket.socket() as server_socket:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind(('0.0.0.0', port))
            print("Server listening on port %s..." % str(port))
            log.debug("Server listening on port %s..." % str(port))
            server_socket.listen()
            while True:
                start_api = False
                client, address = server_socket.accept()
                business = [c.business for c in clientlist if type(c) == Clienthandler]  # exclude API clients
                busy_clients = sum([1 for b in business if b > business_api_th])
                if busy_clients > api_limit:
                    log.info("Number of busy clients %d is over limit (%d), starting API client." % (busy_clients, api_limit))
                    start_api = True
                if whisper_backend == "api" or start_api:
                    client_thr = APIClienthandler(queryqueue, intentqueue, client, address,
                                                  logprob_threshold=threshold_config["avg_logprob_th"],
                                                  comp_ratio_th=threshold_config["comp_ratio_th"],
                                                  no_speech_th=threshold_config["no_speech_th"],
                                                  overlap=clienthandler_config["overlap"],
                                                  window_s=clienthandler_config["window_s"],
                                                  dump_wavs=dump_wavs)
                else:
                    client_thr = Clienthandler(queryqueue, intentqueue, client, address,
                                               logprob_threshold=threshold_config["avg_logprob_th"],
                                               comp_ratio_th=threshold_config["comp_ratio_th"],
                                               no_speech_th=threshold_config["no_speech_th"],
                                               overlap=clienthandler_config["overlap"],
                                               window_s=clienthandler_config["window_s"],
                                               dump_wavs=dump_wavs)
                client_thr.daemon = True
                client_thr.start()
                clientlist.append(client_thr)
                clientlist = [t for t in clientlist if t.is_alive()]
                log.info("clients: %d" % len(clientlist))
                log.info("business: %s" % str([(c.address[1], round(c.business, 2), type(c) == Clienthandler) for c in clientlist]))
    except (KeyboardInterrupt, SystemExit):
        log.debug("QUITTING")