import os
import argparse
import subprocess
import io


def execute(cmd, wd="."):
    popen = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1, cwd=wd)
    for stdout_line in io.TextIOWrapper(popen.stdout, encoding='utf-8', errors='replace'):
        #logging.debug(" ".join(["stdout:", str(stdout_line)]))
        yield stdout_line
    popen.stdout.close()
    return_code = popen.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, cmd)


def get_files(path, ext):
    """
    Get all files in a directory.
    :param path:
    :return:
    """
    for file in os.listdir(path):
        if os.path.isfile(os.path.join(path, file)):
            if ext in file:
                yield path, file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", type=str)
    parser.add_argument("--mode", type=str)
    parser.add_argument("--outdir", type=str, default="./")

    args = parser.parse_args()

    if args.mode == "l2j":
        scriptname = "./lj.sh"
        fromext = ".jsonl"
        toext = ".json"
    elif args.mode == "j2l":
        scriptname = "./jl.sh"
        fromext = ".json"
        toext = ".jsonl"

    with open("conversion.txt", "w", encoding="utf-8") as cr:
        for pth, fname in get_files(args.datadir, fromext):
            cmd = [scriptname, os.path.join(pth, fname)]
            print(fname)
            with open(os.path.join(args.outdir, fname.replace(fromext, toext)), "w", encoding="utf-8") as outf:
                for line in execute(cmd):
                    outf.write(line)
            cr.write(fname.replace(fromext, toext))
