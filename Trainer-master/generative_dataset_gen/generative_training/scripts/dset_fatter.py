import json
import argparse
import os
import mmh3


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
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--filetype", type=str, default="json", choices=["json", "jsonl"])
    parser.add_argument("--outdir", type=str)
    parser.add_argument("--dedupe_limit", type=int, default=2)

    args = parser.parse_args()

    old_len = 0
    new_len = 0
    all_convs = {}
    dupe_count = 0
    for path, df in get_files(args.datadir, ext=args.filetype):
        if len(args.filter) > 0:
            if args.filter[0] == "|":  # negative filter starts with "|"
                if args.filter[1:] in df:
                    continue
            else:
                if args.filter not in df:
                    continue
        print(df)
        with open(os.path.join(path, df), "r", encoding="utf-8") as jsonfile:
            if args.filetype == "jsonl":
                lines = [json.loads(line) for line in jsonfile.readlines()]
            elif args.filetype == "json":
                lines = json.load(jsonfile)
        newlines = []
        old_len += len(lines)
        for conv in lines:
            nc = {"conversations": []}
            for i, turns in enumerate(conv["conversations"]):
                if turns['from'] == "gpt" and i > 1:  # do not append single gpt utterance TODO throw out samples starting with gpt?
                    newconv = conv["conversations"][: i + 1]
                    syshash = mmh3.hash(newconv[0]["value"], signed=False, seed=42)
                    do_append = True
                    if syshash in all_convs:
                        for oldconv in all_convs[syshash]:
                            if oldconv == newconv[1:]:
                                do_append = False
                                dupe_count += 1
                    else:
                        all_convs[syshash] = []
                    if do_append:
                        all_convs[syshash].append(newconv[1:])
                    if len(newconv) <= args.dedupe_limit + 1:
                        do_append = True
                    if do_append:
                        newlines.append({"conversations": newconv})
        new_len += len(newlines)
        os.makedirs(os.path.join(args.outdir, "jsonl"), exist_ok=True)
        with open(os.path.join(args.outdir, "jsonl", df.replace("." + args.filetype, "_fat.jsonl")), "w", encoding="utf-8") as jsonfile:
            for _, nl in enumerate(newlines):
                jsonfile.write(json.dumps(nl) + "\n")
        with open(os.path.join(args.outdir, df.replace("." + args.filetype, "_fat.json")), "w", encoding="utf-8") as jsonfile:
            json.dump(newlines, jsonfile, indent=4)
        print("Sample count from %d increased to %d, duplicates %d" % (old_len, new_len, dupe_count))

