import re
import string

# for test client
WHISPER_SERVER = "35.242.213.41"
WHISPER_PORT = 8888

NON_ALPHA_LANG = ["ja", "ar", "hi", "th"]  # These languages contain valid, fully non alphanumeric sentences. Used for filtering.
ALPHA_LANG = {
    "en": "english",
    "de": "german",
    "es": "spanish",
    "fr": "french",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "sv": "swedish",
    "it": "italian",
    "fi": "finnish",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "hr": "croatian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "bn": "bengali",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "sq": "albanian",
    "gl": "galician",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "nn": "nynorsk",
    "mt": "maltese",
    "lb": "luxembourgish",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "jw": "javanese",
}
ALPHANUM_LANG = [lc for lc, _ in ALPHA_LANG.items()]

audioconfig = {
    "sampling_rate": 16000,
    "framelen_ms": 250,
    "framedatalen": 0
}
audioconfig["framedatalen"] = int(audioconfig["sampling_rate"] * audioconfig["framelen_ms"] / 1000)

threshold_config = {
    "comp_ratio_th": 1.6,
    "no_speech_th": 0.6,
    "avg_logprob_th": -1
}

broken_threshold_config = {
    "syllables": 4,
    "comp_ratio_th": 1.6,
    "speech_th": 0.5,
    "avg_logprob_th": -0.6
}

turbo_halu_stopwords = ["BLANK_AUDIO", "Sous-titrage"]

# compare with text.translate(str.maketrans('', '', string.punctuation)).strip().lower()
# removed punctuation, front/end whitespace, lowercase
multilang_hallucinations = [
    {
        "threshold": -1,
        "utterances": list(set([text.translate(str.maketrans('', '', string.punctuation)).strip().lower() for text in
            [
                "Undertekster av Ai-Media",
                "terima kasih"
            ]]))
    },
    {
        "threshold": -0.7,
        "utterances": list(set([text.translate(str.maketrans('', '', string.punctuation)).strip().lower() for text in
            [
                "okay",
                "blood",
                "thank you",
                "thank you big size up",
                "subscribe",
                "merci",
                "merci d'avoir regardé cette vidéo",
                "c'est parti",
                "gracias",
                "¡gracias",
                "¡gracias por ver el video",
                "namaste",
                "grazie",
                "köszönöm",
                "köszönöm a köszönöm",
                "köszönöm szépen",
                "köszönöm, hogy megnézted",
                "vielen dank",
                "e aí",
                "obrigado",
                "شكرا",
                "شكراً لكم",
                "झाल",
                "اشتركوا في القناة",
                "شكرا للمشاهدة",
                "ترجمة نانسي قنقر ترجمة نانسي قنقر",
                "موسيقى",
                "المترجم للقناة",
                "altyazı mk",
                "i̇zlediğiniz için teşekkür ederim",
                "abone ol",
                "ありがとうございました。",
                "ありがとうございました",
                "ご視聴ありがとうございました",
                "それではまた。",
                "продолжение следует",
                "субтитры сделал dimatorzok",
                "субтитры создавал dimatorzok андрю скоков амлет",
                "субтитры делал dimatorzok",
                "редактор субтитров асемкин благодарю",
                "спасибо",
                "hãy subscribe cho kênh la la school để không bỏ lỡ những video hấp dẫn",
                "hẹn gặp lại các bạn trong những video tiếp theo",
                "cảm ơn các bạn đã theo dõi và hẹn gặp lại",
                "תודה רבה",
                "תודה",
                "कर दो कर द",
                "कर दो",
                "कर द",
                "dank u wel",
                "ευχαριστώ",
                "ειιιιιι",
                "ειιι",
                "nu uitați să vă abonați",
                "să vă mulțumim pentru vizionare",
                "mulțumit pentru vizionare",
                "dziękuję",
                "koniec",
                "teşekkürler",
                "תודה",
                "Σας ευχαριστώ",
                "Υπότιτλοι authorwave",
                "Cả",
                "¡suscríbete al canal"
            ]]))
    },
    {
        "threshold": -0.3,
        "utterances": list(set([text.translate(str.maketrans('', '', string.punctuation)).strip().lower() for text in
            [
                "you",
                "clears throat",
                "Y ya está.",
                "terima kasih",
                "terima kasih kerana menonton",
                "i̇zlediğiniz için teşekkür ederim"
            ]]))
    }
]

unwanted_chars = '[\[\]()\{\}\<\>|:$@&#\\/]'  # to be used in a re.sub

halu_at_end = {
    "hi": [re.compile(r'(?P<payload>.*?)ÿ+'),
           re.compile(r'(?P<payload>.*?)VOICEOVER'),
           re.compile(r'(?P<payload>.*?)।+')
           ]
}

re_brackets = re.compile(r'.*[\[\]()\{\}\<\>]')

# commonly encountered hallucinations, for these stricter thresholds apply
stophalu = ["you", "hmm", "hm", "thank you", "Bye-bye."]

clienthandler_config = {
    "overlap": 2,
    "window_s": 10
}

feature_config = "torch"  # "origi" for serial numpy processing "torch" for tensors in pytorch

VAD_DIR = "./vad_rnn"

MAXFRAMES = int(20 * 1000 / audioconfig["framelen_ms"] * audioconfig["framedatalen"])
VADFRAMES = int(MAXFRAMES / audioconfig["framedatalen"])

BYTELEN = 2

COMMAND_INTERJECT = b'EEAAFF00EEAAFF'

# old end bytepattern
UTTERANCE_END = b'DDEEAADD00DDEEAADD'

# intent related
INTENT_MODELBASEDIR = "./intent_model/"

INTENT_MODELTYPE = "wav2vec2-xlsr-english-intent-recognition_multi"
INTENT_CHKPT = "_checkpoint-1150_10"
INTENT_MODEL_MODE = "multi"

INTENT_ONNX_MODEL = "intent_mixedp_noattention.onnx"
INTENT_ONNX_DTYPE = "fp32"  # "fp16" or "fp32" for non quantized

intent_types = ["acknowledgement", "broken", "empathy", "greeting",
                "imperative", "ok_is_that_right_correct", "question",
                "statement", "thanks"]

intent_longwait = {"types": ["broken"], "time_s": 3.0}
intent_shortwait = {
    "types": ["acknowledgement", "empathy", "greeting",
              "imperative", "ok_is_that_right_correct",
              "statement", "thanks"],
    "time_s": 1.5
}

vad_config = {
    "threshold": 0.5,  # if higher register as speech on a 50ms frame
    "votecount": 2,      # >= of this out of five registers a 250ms frame as speech
    "rms_threshold": 350.0      # only register speech, when vad is true and frame rms is larger
}
