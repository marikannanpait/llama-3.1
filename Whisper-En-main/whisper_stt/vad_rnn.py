import subprocess
import io
import os
import signal
import sys
from config import audioconfig
import time
import random
from utils import StoppableThread
from queue import Empty
from profilestat import profile


class VadProc:
    """
    This class runs the VAD process (or any other depending on cmd...).
    stdin, stdout and stderr is made accessible
    Note: stdout should be set to '/dev/null' when unused, to avoid processor load!
    """
    def __init__(self, cmd, wd="."):
        """
        init
        :param cmd: shell command to run
        :param wd: working directory
        """
        self.popen = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
                                      bufsize=0, cwd=wd)
        self.std_out = self.popen.stdout
        self.std_err = self.popen.stderr
        self.std_in = self.popen.stdin

    def stop(self):
        """
        Terminate the process.
        :return: N/A
        """
        os.kill(self.popen.pid, signal.SIGTERM)
        self.popen.wait()


class VadRNNFeed(StoppableThread):
    """
    Feeds the VAD process with audio data.
    """
    def __init__(self, input_queue, vad_proc):
        """
        init
        :param input_queue: Queue containing the audio bytes, this gets written to the stdin of the process.
        :param vad_proc: VAD process
        """
        super().__init__()
        self.input_queue = input_queue
        self.vad_proc = vad_proc

    def run(self):
        while not self.stopped():
            try:
                audio_data = self.input_queue.get(timeout=5)
            except (EOFError, Empty):
                return
            self.vad_proc.std_in.write(audio_data)


class VadRNNConsume(StoppableThread):
    """
    Consumes data from the VAD process and puts it to output queues. Can be configured to read from the "stdout"
    or "stderr" of the process. VAD writes audio to stdout (set this to '/dev/null' when unused when initing VAD process)
    """
    def __init__(self, output_queue, vad_proc, mode):
        """
        init
        :param output_queue: Queue, data is put on this queue from stdout or stderr of VAD proc
        :param vad_proc: VAD process
        :param mode: "stdout" or "stderr" the thread reads from the corresponding output of VAD process
        """
        super().__init__()
        self.output_queue = output_queue
        self.vad_proc = vad_proc
        self.mode = mode
        if mode == "stderr":
            self.instream = vad_proc.std_err
        elif mode == "stdout":
            self.instream = vad_proc.std_out
    #@profile
    def run(self):
        while not self.stopped():
            line = self.instream.readline()
            if self.mode == "stderr":
                # VAD process writes values to its stderr
                try:
                    self.output_queue.put([float(x) for x in line.decode().strip().split(" ")])
                except ValueError:
                    # some empty data was returned
                    return
            else:
                self.output_queue.put(line)


class VadRNN:
    """
    Wrapper class for vad functionality.
    """
    def __init__(self,  audio_in_queue, vad_queue, audio_out_queue, vad_dir: str = "/home/viktork/vad_rnn", vad_tsh: float = 0.5):
        self.audio_in_queue = audio_in_queue
        self.vad_queue = vad_queue
        cmd = ["./vad_rnn", "-v", str(vad_tsh), "-s", "-o", "/dev/null"]
        self.vad_process = VadProc(cmd, wd=vad_dir)
        self.vad_feeder = VadRNNFeed(self.audio_in_queue, self.vad_process)
        self.vad_stderr = VadRNNConsume(vad_queue, self.vad_process, "stderr")
        self.vad_stdout = VadRNNConsume(audio_out_queue, self.vad_process, "stdout")

        self.vad_feeder.daemon = True
        self.vad_feeder.start()

        self.vad_stderr.daemon = True
        self.vad_stderr.start()

        self.vad_stdout.daemon = True
        self.vad_stdout.start()

    #@profile
    def get_output(self, wait=-1):
        """
        Get data from self.vad_queue. Get all that is available or get only 1.
        # TODO -1 is the same as 1 0 returns nothing, no timeout
        :param wait: int, -1 or 1 get exactly 1 data, 0 returns 0, others return the number set.
        :return:
        """
        messages = []
        while len(messages) < wait or wait < 0:
            if wait <= 0:
                messages.append(self.vad_queue.get(False))
                return messages
            else:
                try:
                    messages.append(self.vad_queue.get(timeout=5))
                except Empty:
                    return messages
        return messages

    def stop(self):
        self.vad_feeder.stop()
        self.vad_stderr.stop()
        self.vad_stdout.stop()
        self.vad_process.stop()


# TESTING
if __name__ == '__main__':
    from queue import Queue

    class Peeker(object):
        """
        Used for reading from input stream, such as stdin.
        Used for testing. sox can | data and vad can be run on the incoming stream.
        """
        def __init__(self, fileobj):
            self.fileobj = fileobj
            self.buf = io.BytesIO()

        def read(self, size=None):
            if size is None:
                return self.buf.read() + self.fileobj.read()
            contents = self.buf.read(size)
            while len(contents) < size:
                data = self.fileobj.read(size - len(contents))
                if not data:
                    break
                contents += data
            return contents


    instream = Peeker(sys.stdin.buffer)

    sr = audioconfig["sampling_rate"]
    framelen_ms = audioconfig["framelen_ms"]

    framedatalen = audioconfig["framedatalen"]
    rt_sleep = 1
    sleepmin = 0.2
    sleepmax = 0.3
    BYTELEN = 2
    i = 0

    audio_inqueue = Queue()
    audio_outqueue = Queue()
    vadqueue = Queue()

    vad = VadRNN(audio_in_queue=audio_inqueue, vad_queue=vadqueue)

    cmd = ["./vad_rnn", "-v", "0.5", "-s", "-o", "/dev/null"]
    vad_process = VadProc(cmd, wd="/home/viktork/vad_rnn")
    vad_feeder = VadRNNFeed(audio_inqueue, vad_process)
    vad_stderr = VadRNNConsume(vadqueue, vad_process, "stderr")
    vad_stdout = VadRNNConsume(audio_outqueue, vad_process, "stdout")

    vad_feeder.daemon = True
    vad_feeder.start()

    vad_stderr.daemon = True
    vad_stderr.start()

    vad_stdout.daemon = True
    vad_stdout.start()

    while True:
        try:
            vadval = vad.get_output()
            if len(vadval) > 0:
                print(vadval)

            time.sleep(random.uniform(sleepmin / rt_sleep, sleepmax / rt_sleep))

            ts = framelen_ms * (i + 1)
            print(ts)
            fdata = instream.read(framedatalen * BYTELEN)
            vad.audio_in_queue.put(fdata)
            i += 1
            if len(fdata) == 0:
                print("Input ended")
                break
        except KeyboardInterrupt:
            break

    vad.stop()
