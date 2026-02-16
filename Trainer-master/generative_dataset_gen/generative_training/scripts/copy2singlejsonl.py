import os
import json
import argparse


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", type=str)
    parser.add_argument("--outfile", type=str)

    args = parser.parse_args()

    f_ext = ".jsonl"
    with open(args.outfile, "w", encoding="utf-8") as outf:
        for pth, fname in get_files(args.datadir, f_ext):
            with open(os.path.join(pth, fname), "r", encoding="utf-8") as df:
                data = df.readlines()
            outf.writelines(data)
