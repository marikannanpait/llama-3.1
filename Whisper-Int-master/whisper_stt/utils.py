import os
from glob import glob
import subprocess
from threading import Thread, Event
import numpy as np
import io
import string
import re


#LANG_CODES = ["en", "fr", "es", "de", "pt", "it", "ja", "ar", "hi", "tr", "hu", "pl", "tl", "id", "th"]

re_strippunct = re.compile('[%s]' % re.escape(string.punctuation))


def strippunct(phrase):
    return re_strippunct.sub('', phrase)


def get_files(path, ext=""):
    """
    Get all files in a directory.
    :param ext:
    :param path:
    :return:
    """
    for file in os.listdir(path):
        if os.path.isfile(os.path.join(path, file)):
            if file.endswith(ext):
                yield path, file


def execute(cmd, wd=".", use_stderr=False):
    """
    Execute shell process, yield output as a generator.
    :param cmd: shell command as array
    :param wd: working directory
    :param use_stderr: pipe stderr ?
    :return: yields lines
    """
    # print(" ".join(cmd))
    if use_stderr:
        popen = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1, cwd=wd)
        #outstream = popen.stderr
        outstream = popen.stdout
    else:
        popen = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1, cwd=wd)
        outstream = popen.stdout
    for stdout_line in io.TextIOWrapper(outstream, encoding='utf-8', errors='replace'):
        #log.debug(" ".join(["stdout:", str(stdout_line)]))
        yield stdout_line
    outstream.close()
    return_code = popen.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, cmd)


class StoppableThread(Thread):
    """
    Thread can be stopped by calling its stop() method.
    """
    def __init__(self):
        super().__init__()
        self._stop_event = Event()

    def stop(self):
        self._stop_event.set()

    def stopped(self):
        return self._stop_event.is_set()


def shift5(arr, num, fill_value=np.nan):
    """
    Quick method to shift numpy array.
    :param arr: array to be shifted
    :param num: int, negative shifts left, positive shifts right
    :param fill_value: fill value for elements that are shifted out
    :return: shifted array
    """
    result = np.empty_like(arr)
    if num > 0:
        result[:num] = fill_value
        result[num:] = arr[:-num]
    elif num < 0:
        result[num:] = fill_value
        result[:num] = arr[-num:]
    else:
        result[:] = arr
    return result
