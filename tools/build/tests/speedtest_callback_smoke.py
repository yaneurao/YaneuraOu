"""Ensure speedtest waits before replacing an active search's callbacks."""

import queue
import subprocess
import sys
import threading


def main(binary):
    process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    output = queue.Queue()

    def collect():
        for line in process.stdout:
            output.put(line.rstrip())
        output.put(None)

    threading.Thread(target=collect, daemon=True).start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = output.get(timeout=20)
            if line is None:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines}")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    try:
        send("isready")
        read_until("readyok")
        send("position startpos")
        send("go depth 1")
        read_until("UserWorker::start_searching")
        send("speedtest 1 16 1")
        lines = read_until("UserEngine::isready")
        if not any(line.startswith("bestmove ") for line in lines):
            raise RuntimeError(f"speedtest suppressed the previous bestmove: {lines}")
    finally:
        if process.poll() is None:
            # speedtest has many positions; its initialization is all this test needs.
            process.kill()
        process.wait()
    print("speedtest preserved the previous search's bestmove")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python speedtest_callback_smoke.py USER_ENGINE")
    main(sys.argv[1])
