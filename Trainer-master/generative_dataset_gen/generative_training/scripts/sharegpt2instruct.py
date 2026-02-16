import json
import argparse
import os
from fastchat.conversation import Conversation, get_conv_template
from s2i_utils import sample2instruct, get_tokenizer


def get_files(path, ext=".jsonl"):
    """
    Get all files in a directory.
    :param path:
    :return:
    """
    for file in os.listdir(path):
        if os.path.isfile(os.path.join(path, file)):
            if file.endswith(ext):
                yield path, file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", type=str)
    parser.add_argument("--outdir", type=str)
    parser.add_argument("--filetype", type=str, default="jsonl", choices=["json", "jsonl"])
    parser.add_argument("--openai", action="store_true")
    parser.add_argument("--tokenizer", type=str, default="")  # default will be llama 2 chat template

    args = parser.parse_args()
    if len(args.tokenizer) > 0:
        tokenizer = get_tokenizer(args.tokenizer)

    ext = "." + args.filetype
    for path, df in get_files(args.datadir, ext):
        print(df)

        instruct_ds = []
        with open(os.path.join(path, df), "r", encoding="utf-8") as jsonfile:
            if args.filetype == "json":
                data = json.load(jsonfile)
            elif args.filetype == "jsonl":
                data = [json.loads(line) for line in jsonfile.readlines()]
        for cnv in data:
            if args.openai or len(args.tokenizer) > 0:
                suffix = "openai"
                openai_cnv = []
                for turn in cnv["conversations"]:
                    if turn["from"] == "system":
                        openai_cnv.append({"role": "system", "content": turn["value"]})
                    elif turn["from"] == "human":
                        openai_cnv.append({"role": "user", "content": turn["value"]})
                    elif turn["from"] == "gpt":
                        openai_cnv.append({"role": "assistant", "content": turn["value"]})
            if args.openai:
                instruct_ds.append({"conversations": openai_cnv})
            elif len(args.tokenizer) > 0:
                instruct_ds.append(sample2instruct(openai_cnv, tokenizer))
            else:
                suffix = "llama2"
                conv = get_conv_template("llama-2")
                #print(cnv)
                for turn in cnv["conversations"]:
                    if turn["from"] == "system":
                        conv.set_system_message(turn["value"])
                    elif turn["from"] == "human":
                        conv.append_message(conv.roles[0], turn["value"])
                    elif turn["from"] == "gpt":
                        conv.append_message(conv.roles[1], turn["value"])
                output = conv.messages[-1][1]
                conv.messages[-1] = (conv.roles[1], "")
                #print(conv.get_prompt())
                instruct_ds.append({"instruction": conv.get_prompt(), "output": output})

        os.makedirs(args.outdir, exist_ok=True)
        with open(os.path.join(args.outdir, df.replace(ext, "_" + suffix + ".json")), "w", encoding="utf-8") as jsonfile:
            json.dump(instruct_ds, jsonfile, indent=4)
        os.makedirs(os.path.join(args.outdir, "jsonl"), exist_ok=True)
        with open(os.path.join(args.outdir, "jsonl", df.replace(ext, "_" + suffix + ".jsonl")), "w", encoding="utf-8") as jsonfile:
            for d in instruct_ds:
                jsonfile.write(json.dumps(d) + "\n")

