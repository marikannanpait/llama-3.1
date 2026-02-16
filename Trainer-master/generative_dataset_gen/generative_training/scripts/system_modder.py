import json
import argparse
import os
import pandas as pd
import mmh3
import random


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


def get_bundled(bf):
    with open(bf, "r", encoding="utf-8") as jsonfile:
        bundled_data = json.load(jsonfile)

    bundled_p = {}
    fields = ["id", "alternative_id", "name", "scenario", "case_synopsis", "history_of_presenting_illness", "speech_style"]
    for pdata in bundled_data:
        try:
            bundled_p[pdata["id"]] = {k: pdata[k] for k in fields}
        except KeyError:
            pass
    return bundled_p


def get_system_message(p_id):
    try:
        patient = bundled_patients[p_id]
    except KeyError:
        have_p = False
        for k, d in bundled_patients.items():
            if d.get("alternative_id") == p_id:
                patient = bundled_patients[k]
                have_p = True
        if not have_p:
            print("patient id %s not found..." % patient_id)
            return None
    system_message = "\n".join(["Name: " + patient.get("name"),
                                "Scenario: " + patient.get("scenario"),
                                "Background: " + patient.get("history_of_presenting_illness")
                                ])
    return system_message


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datadir", type=str)
    parser.add_argument("--datatype", type=str, default="PCS", choices=["PCS", "good-session", "sharegpt"])
    parser.add_argument("--file_extension", type=str, default="json", choices=["json", "jsonl"])
    parser.add_argument("--outputtype", type=str, default="sharegpt")
    parser.add_argument("--sysmode", type=str, default="patient",
                        choices=["patient", "hopi", "system", "E_1", "E_2", "E_3", "E_MIX"])
    parser.add_argument("--rephrase", type=bool, default=False)
    parser.add_argument("--rephrasefile", type=str, default="")
    parser.add_argument("--sysfile", type=str, default="")
    parser.add_argument("--outdir", type=str, default=".")

    args = parser.parse_args()

    if args.sysmode == "patient":
        bundled_patients = get_bundled("longiron/bundled_patients.json")

    if args.outputtype != "sharegpt":
        raise "Unsupported output type %s" % args.outputtype

    all_count = 0
    i = 0
    for path, df in get_files(args.datadir, args.file_extension):
        i += 1
        # if i >= 6:
        #     break
        print(df)
        new_len = 0
        # if fname_ext in df:
        #     continue
        newlines = []
        with open(os.path.join(path, df), "r", encoding="utf-8") as jsonfile:
            if args.file_extension == "jsonl":
                lines = jsonfile.readlines()
                data = [json.loads(line) for line in lines]
            elif args.file_extension == "json":
                data = json.load(jsonfile)
                if isinstance(data, dict):
                    data = [data]
        if args.datatype == "PCS":
            patient_id = df[:df.index("_")]
            if args.sysmode == "patient":
                system_message = get_system_message(patient_id)
                if system_message is None:
                    continue
            for conv in data:
                if args.sysmode == "system":
                    system_message = conv.get("system")
                elif args.sysmode == "hopi":
                    system_message = conv.get("context")[0][1]['history_of_presenting_illness']
                nc = [{"from": "system", "value": system_message}]
                for i, turns in enumerate(conv["history"]):
                    if i == len(conv["history"]) - 1:
                        reply = conv["response"]
                    else:
                        reply = turns[1]

                    nc.append({"from": "human", "value": turns[0]})
                    nc.append({"from": "gpt", "value": reply})
                newlines.append({"conversations": nc})
        elif args.datatype == "good-session":
            for n, session in enumerate(data):
                patient_id = session.get("patient_id")
                system_message = get_system_message(patient_id)
                if system_message is None:
                    continue
                nc = [{"from": "system", "value": system_message}]
                roles = ("user", "assistant")
                new_roles = ("human", "gpt")
                rolecnt = 1
                for i, turns in enumerate(session.get("conversation")):
                    rolecnt += 1
                    if turns["role"] != roles[rolecnt % 2]:
                        if turns["role"] == roles[0]:
                            # double "user"
                            nc[-1]["value"] = " ".join([nc[-1]["value"].strip(), turns["content"].strip()])
                            rolecnt += 1  # toggle rolecount
                            continue
                        # double assistant
                        print("Bad conversation sequence %d %s" % (i, str(session.get("conversation")[0])))
                        print(turns)
                        break
                    nc.append({"from": new_roles[rolecnt % 2], "value": turns["content"]})
                newlines.append({"conversations": nc})
        elif args.datatype == "sharegpt":
            if args.sysmode not in ["E_1", "E_2", "E_3", "E_MIX"]:
                raise ValueError("Unsupported sysmode for datatype sharegpt.")
            sysdf = pd.read_csv(args.sysfile, sep="\t", encoding="utf-8")
            sysdata = sysdf.set_index('id').T.to_dict()
            if args.rephrase:
                rephrasedf = pd.read_csv(args.rephrasefile, sep="\t", encoding="utf-8")
                rephrasedata = rephrasedf.set_index('id').T.to_dict()
            #print(sysdata)
            if args.sysmode == "E_1":
                colname = "E/1"
            elif args.sysmode == "E_2":
                colname = "E/2"
            elif args.sysmode == "E_3":
                colname = "E/3"
            elif args.sysmode == "E_MIX":
                colname = random.choice(["E/1", "E/2", "E/3"])
            for conv in data:
                #print(conv)
                syshash = mmh3.hash(conv["conversations"][0]["value"].strip(), signed=False, seed=42)
                if args.rephrase:
                    alternatives = [rep for k, rep in rephrasedata.items() if rep.get("original_id") == syshash]
                    alternatives.append(sysdata.get(syshash))
                    new_system = alternatives[random.randrange(len(alternatives))]
                else:
                    new_system = sysdata.get(syshash)
                if new_system is not None:
                    conv["conversations"][0]["value"] = new_system.get(colname)
                    newlines.append(conv)
                else:
                    print("cannot find sys. Keeping original..")
                    newlines.append(conv)  # keep original
        else:
            raise ValueError("Unsupported data type %s" % args.datatype)

        new_len += len(newlines)
        all_count += len(newlines)
        fname_ext = "_" + args.sysmode
        os.makedirs(os.path.join(args.outdir, args.sysmode), exist_ok=True)
        # with open(os.path.join(args.outdir, args.sysmode, df.replace(".json", fname_ext + ".jsonl")), "w", encoding="utf-8") as jsonfile:
        #     for i, nl in enumerate(newlines):
        #         jsonfile.write(json.dumps(nl) + "\n")
        with open(os.path.join(args.outdir, args.sysmode, df.replace(".json", fname_ext + ".json")), "w", encoding="utf-8") as jsonfile:
            json.dump(newlines, jsonfile, indent=4)
        print("Sample count %d" % (new_len))
    print("All samples %d" % (all_count))

