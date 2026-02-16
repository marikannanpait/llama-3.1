import os
import csv
import re
import random
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download


def get_files(path, ext):
    """
    Get all files in a directory.
    :param path:
    :return:
    """
    for file in os.listdir(path):
        if os.path.isfile(os.path.join(path, file)):
            if file.endswith(ext):
                yield path, file


def get_tokenizer(model_path, full_dl=False):
    # downloads files for the tokenizer only to save disk space
    # TODO setup authentication for Llama
    if full_dl:
        return AutoTokenizer.from_pretrained(model_path)
    model_dir = os.path.split(model_path)[-1]
    if not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)
        for fnm in ["tokenizer.json", "tokenizer_config.json", "config.json"]:
            hf_hub_download(
                repo_id=model_path,
                filename=fnm,
                local_dir=model_dir
            )
    return AutoTokenizer.from_pretrained(model_dir)


def sample2instruct(data, tokenizer):
    return {"instruction": tokenizer.apply_chat_template(conversation=data[:-1],
                                                         add_generation_prompt=True,
                                                         tokenize=False),
            "output": data[-1]["content"]}
