import os
import argparse
import json
import csv
import re
import random
import mmh3
import subprocess
import io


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


def execute(cmd, wd="."):
    popen = subprocess.Popen(cmd, stderr=subprocess.PIPE, cwd=wd)
    for stdout_line in io.TextIOWrapper(popen.stderr, encoding='utf-8', errors='replace'):
        #logging.debug(" ".join(["stdout:", str(stdout_line)]))
        yield stdout_line
    popen.stderr.close()
    return_code = popen.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, cmd)


def writefiles(f_name, cnv, mode="both"):
    pth, fname = os.path.split(f_name)
    f, ext = os.path.splitext(fname)
    if mode in ["both", "jsonl"]:
        with open(f_name.replace(ext, "_sharegpt.jsonl"), "w", encoding="utf-8") as outf:
            outf.write(json.dumps(cnv) + "\n")
    if mode in ["both", "json"]:
        with open(f_name.replace(ext, "_sharegpt.json"), "w", encoding="utf-8") as outf:
            json.dump(cnv, outf, indent=4)
    if mode in ["both", "pcs"]:
        fn_sp = f.split("_")
        lines = []
        #print(cnv)
        for turn in cnv[0]["conversations"]:
            if turn["from"] == "system":
                syshsh = mmh3.hash(json.dumps(turn["value"]).strip(), seed=42, signed=False)
                lines.append("TM: " + turn["value"] + "\n")
            elif turn["from"] == "human":
                lines.append("D: " + turn["value"] + "\n")
            elif turn["from"] == "gpt":
                lines.append("P: " + turn["value"] + "\n")
        fn_sp = [fn_sp[0], str(syshsh)] + fn_sp[1:]
        with open(os.path.join(args.outdir, "_".join(fn_sp) + ".txt"), "w", encoding="utf-8") as jsonfile:
            jsonfile.writelines(lines)


re_learner = re.compile("(?P<payload>^(([0-9]+:)?[0-9]{2}:[0-9]{2})?\s+Learner\s+).*")
re_patient = re.compile("(?P<payload>^(([0-9]+:)?[0-9]{2}:[0-9]{2})?\s+Patient\s+).*")
patient_concept_string_tm = "TM:"
patient_concept_string_pc = "PC:"
nurse_string = "D:"
patient_string = "P:"


def process_pcs(lines, filecount, all_count):
    # assume that file is like
    # PC: or TM: sys
    # sys
    # ...
    # D: bla
    # P: bla
    # etc
    filecount += 1
    convcount = 0
    in_tm = False
    for line in lines:
        if '"role": "user"' in line:
            raise ValueError("Possibly mixed up file formats...")
        if line.startswith(patient_concept_string_tm) or line.startswith(patient_concept_string_pc):
            in_tm = True
            conv.append({"from": "system", "value": line.replace("TM:", "").replace("PC:", "").strip()})
        elif line.startswith(nurse_string):
            in_tm = False
            convcount += 1
            conv.append({"from": "human", "value": line.replace("D:", "").strip()})
        elif line.startswith(patient_string):
            in_tm = False
            convcount += 1
            conv.append({"from": "gpt", "value": line.replace("P:", "").strip()})
        elif in_tm:
            conv[-1]["value"] += "\n" + line.strip()
        elif len(line.strip()) > 0:
            print("STARTSWITH", line)
    if conv[-1]["from"] == "human":  # throw out ending with human
        endpoint = -1
        convcount -= 1
    else:
        endpoint = len(conv)
    if len(conv[0]["value"]) < 10:
        raise ValueError("Empty PC.")
    print(filecount, convcount)
    if convcount == 0:
        raise ValueError("Empty conversation.")
    all_count += int(convcount / 2)
    conversation = [{"conversations": conv[:endpoint]}]
    writefiles(os.path.join(args.outdir, fname), conversation, args.outmode)
    return all_count, filecount


def process_pcs_txt(lines, filecount, all_count):

    # assume that file is like
    # S0044.7        Victoria O'Connor        Fatigue        28 Nov 3:31pm        Duration: 19m 28s
    # ...
    # sys
    # ...
    # 00:30        Learner "optional bla"
    # 00:32        Learner "bla"
    # 11:01:13        Patient
    # Learner piff
    # etc

    def cleanline(text, re_exp):
        if re_exp:
            retval = text.replace(re_exp.group("payload"), "").strip()
        else:
            retval = text.strip()
        if retval[0] == '"':
            retval = retval[1:]
        if retval[-1] == '"':
            retval = retval[:-1]
        return retval

    double_query = False
    silence_chance = 0.10  # percent chance of interjecting <|silence|> if there are two Learner inputs

    filecount += 1
    convcount = 0
    in_tm = False
    firstline = True
    for line in lines:
        is_learner = re_learner.match(line)
        is_patient = re_patient.match(line)
        if firstline:
            firstline = False
            in_tm = True
            conv.append({"from": "system", "value": ""})  # TODO use scenario description?
        elif is_learner:
            in_tm = False
            if double_query:
                if random.random() <= silence_chance:
                    conv.append({"from": "gpt", "value": "<|silence|>"})
                else:
                    conv[-1]["value"] += " " + cleanline(line, is_learner)
                    continue
            convcount += 1
            conv.append({"from": "human", "value": cleanline(line, is_learner)})
            double_query = True
        elif is_patient:
            in_tm = False
            double_query = False
            convcount += 1
            conv.append({"from": "gpt", "value": cleanline(line, is_patient)})
        elif in_tm:
            double_query = False
            if len(line.strip()) > 0:
                conv[-1]["value"] += "\n" + line.strip()
        elif len(line.strip()) > 0:
            # this is unexpected
            print("STARTSWITH", line)
            raise ValueError("STARTSWITH %s" % str(line))
    #print(conv[0]["value"])
    conv[0]["value"] = cleanline(conv[0]["value"], False)  # remove "" from text beginning and end
    if len(conv[0]["value"]) < 10:
        raise ValueError("Empty PC.")
    #print(conv[0]["value"])
    if conv[-1]["from"] == "human":  # throw out ending with human
        endpoint = -1
        convcount -= 1
    else:
        endpoint = len(conv)
    print(filecount, convcount)
    if convcount == 0:
        raise ValueError("Empty conversation.")
    all_count += int(convcount / 2)
    conversation = [{"conversations": conv[:endpoint]}]
    writefiles(os.path.join(args.outdir, fname), conversation, args.outmode)
    return all_count, filecount


def process_pcs_json(jdata, filecount, all_count):
    # expected
    # similar to sharegpt, but
    # [
    # {"role": "system", "content": "bla"},
    # {"role": "user", "content": "bla"},
    # {"role": "assistant", "content": "bla"}
    # ]
    filecount += 1
    turns = []
    convcount = 0
    for turn in jdata:
        if turn["role"] == "system":
            turns.append({"from": "system", "value": turn["content"].replace("\n\n", "\n").strip()})
        elif turn["role"] == "user":
            turns.append({"from": "human", "value": turn["content"].strip()})
        elif turn["role"] == "assistant":
            all_count += 1
            convcount += 1
            turns.append({"from": "gpt", "value": turn["content"].strip()})
    if len(turns[0]["value"]) < 10:
        raise ValueError("Empty PC.")
    conversation = [{"conversations": turns}]
    print(filecount, convcount)
    if convcount == 0:
        raise ValueError("Empty conversation.")
    writefiles(os.path.join(args.outdir, fname), conversation, args.outmode)
    return all_count, filecount


def clean4json(d_lines):
    cleanlines = []
    for line in d_lines:
        if line.count('"') > 4:
            linesplit = line.strip().split('"')
            cll = ""
            for i, chunk in enumerate(linesplit[:-2]):
                if i < 3:
                    cll += chunk + '"'
                else:
                    cll += chunk + '\\"'
            cll += linesplit[-2] + '"'
            cleanlines.append(cll + "\n")
        else:
            cleanlines.append(line)
    return "\n".join(cleanlines)


re_pcs_type_tm = re.compile("(?P<payload>TM:).*")
re_pcs_type_pc = re.compile("(?P<payload>PC:).*")
re_pcs_session = re.compile("(?P<payload>^S[0-9]{4}(\.[0-9]+)?\s+).*")
re_dash = re.compile("-+")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", type=str)
    parser.add_argument("--mode", type=str, default="pcs", choices=["fareez", "pcs", "aci", "MPT",
                                                                    "pcs_txt", "pcs_json",
                                                                    "drive", "pcs_mix"])
    parser.add_argument("--outdir", type=str)
    parser.add_argument("--outmode", type=str, default="both", choices=["json", "jsonl", "both", "pcs"])

    args = parser.parse_args()
    filecount = 0
    convcount = 0
    all_count = 0
    os.makedirs(args.outdir, exist_ok=True)
    if args.mode in ["fareez", "pcs", "pcs_txt"]:

        f_ext = ".txt"
        for pth, fname in get_files(args.datadir, f_ext):
            conv = []
            print(fname)
            with open(os.path.join(pth, fname), "r", encoding="utf-8") as inf:
                lines = inf.readlines()
                lines = [l for l in lines if l != "\n"]
            # print(re_pcs_session.match(lines[0].strip()))
            # #print(lines[0].strip()[0])
            # print(repr(lines[0]))
            if re_pcs_type_tm.match(lines[0].strip()) or re_pcs_type_pc.match(lines[0].strip()):
                all_count, filecount = process_pcs(lines, all_count=all_count, filecount=filecount)
            elif re_pcs_session.match(lines[0].strip()):
                all_count, filecount = process_pcs_txt(lines, all_count=all_count, filecount=filecount)

    if args.mode == "pcs_json":
        f_ext = ".json"
        for pth, fname in get_files(args.datadir, f_ext):
            print(fname)
            with open(os.path.join(pth, fname), "r", encoding="utf-8") as inf:
                data = json.load(inf)
            all_count, filecount = process_pcs_json(data, all_count=all_count, filecount=filecount)

    if args.mode == "drive":
        f_ext = ".docx"
        for pth, fname in get_files(args.datadir, f_ext):
            print("Converting", fname)
            newfname = fname.replace(" ", "-").replace("'", "").replace("(", "-").replace(")", "-")
            if not newfname.startswith("pcs-session_"):
                newfname = "pcs-session_" + newfname
            os.rename(os.path.join(pth, fname), os.path.join(pth, newfname))
            cmd = ['docx2txt', os.path.join(pth, newfname)]
            for line in execute(cmd):
                pass
    if args.mode in ["drive", "pcs_mix"]:
        f_ext = ".txt"
        for pth, fname in get_files(args.datadir, f_ext):
            conv = []
            print(fname)
            with open(os.path.join(pth, fname), "r", encoding="utf-8") as inf:
                dirtylines = inf.readlines()
            lines = []
            for line in dirtylines:
                if len(line) == 0:
                    continue
                if line == "```":
                    continue
                if re_dash.match(line):
                    continue
                if '"silence"' in line:
                    line = line.replace('"silence"', '"<|silence|>"')
                if '**' in line:
                    line = line.replace('**', '*')
                if "*." in line:
                    line = line.replace("*.", "*")
                if ".*" in line:
                    line = line.replace(".*", "*")
                lines.append(line)
            idx = 0
            processed = False
            for line in lines:
                if re_pcs_type_tm.match(lines[idx].strip()) or re_pcs_type_pc.match(lines[idx].strip()):
                    try:
                        all_count, filecount = process_pcs(lines[idx:], all_count=all_count, filecount=filecount)
                        processed = True
                        break
                    except ValueError:
                        print("INVALID TXT", fname)
                elif re_pcs_session.match(lines[idx].strip()):
                    try:
                        all_count, filecount = process_pcs_txt(lines[idx:], all_count=all_count, filecount=filecount)
                        processed = True
                        break
                    except ValueError:
                        print("INVALID TXT", fname)
                elif lines[idx].startswith("["):
                    data_str = clean4json(lines[idx:])
                    #data_str = "\n".join(lines[idx:])
                    try:
                        data = json.loads(data_str[:data_str.rfind("]") + 1])
                        all_count, filecount = process_pcs_json(data, all_count=all_count, filecount=filecount)
                        processed = True
                        break
                    except json.decoder.JSONDecodeError:
                        print(data_str[:data_str.rfind("]") + 1])
                        print("INVALID JSON", fname)
                        break
                idx += 1
            if not processed:
                print("UNRECOGNIZED file", fname)

    if args.mode == "aci":
        f_ext = ".txt"
        for pth, fname in get_files(args.datadir, f_ext):
            conv = []
            print(fname)
            with open(os.path.join(pth, fname), "r", encoding="utf-8") as inf:
                lines = inf.readlines()
            filecount += 1
            convcount = 0
            for line in lines:
                if line.startswith("[TM]"):
                    conv.append({"from": "system", "value": line.replace("[TM]", "").strip()})
                elif line.startswith("[Doctor]"):
                    convcount += 1
                    conv.append({"from": "human", "value": line.replace("[Doctor]", "").strip()})
                elif line.startswith("[Patient]"):
                    convcount += 1
                    conv.append({"from": "gpt", "value": line.replace("[Patient]", "").strip()})
                elif len(line.strip()) > 0:
                    print("STARTSWITH", line)
                    continue
            if conv[-1]["from"] == "human":  # throw out ending with human
                endpoint = -1
                convcount -= 1
            else:
                endpoint = len(conv)
            print(filecount, convcount)
            all_count += int(convcount / 2)
            conversation = {"conversations": conv[:endpoint]}
            writefiles(os.path.join(args.outdir, fname), conversation, args.outmode)
    elif args.mode == "MPT":
        f_ext = ".csv"
        for pth, fname in get_files(args.datadir, f_ext):
            conversation = []
            print(fname)
            with open(os.path.join(pth, fname), encoding='utf-8') as csvfile:
                csvreader = csv.reader(csvfile, delimiter=',')
                n = 0
                for row in csvreader:
                    n += 1
                    conv = []
                    system = row[2]
                    conv.append({"from": "system", "value": system.strip()})
                    dialog = row[3].split("\n")
                    for i, utt in enumerate(dialog):
                        utt = utt.strip()
                        if utt.startswith("Doctor:"):
                            convcount += 1
                            conv.append({"from": "human", "value": utt.replace("Doctor:", "").strip()})
                        elif utt.startswith("Patient:"):
                            if i == 0:
                                print("STARTSWITH PATIENT", n)
                                break
                            convcount += 1
                            conv.append({"from": "gpt", "value": utt.replace("Patient:", "").strip()})
                        else:
                            print("FROM", utt, n)
                            conv = []
                            break
                    if len(conv) > 0:
                        if conv[-1]["from"] == "human":  # throw out ending with human
                            endpoint = -1
                            convcount -= 1
                        else:
                            endpoint = len(conv)
                        print(n, convcount)
                        all_count += int(convcount / 2)

                        conversation.append({"conversations": conv[:endpoint]})
            writefiles(os.path.join(args.outdir, fname), conversation, args.outmode)

    print("Files: %d, conversation turns: %d" % (filecount, all_count))