"""Exercise YaneuraOuMateEngine: python mate_engine_smoke.py ENGINE."""

import subprocess
import sys
import threading


def main(engine_path):
    process = subprocess.Popen(
        [engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    watchdog = threading.Timer(45, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines[-8:]}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    try:
        send("usi")
        read_until("usiok")
        for option in ("NumaPolicy value none", "Threads value 1", "USI_Hash value 8"):
            send("setoption name " + option)
        send("isready")
        read_until("readyok")
        problems = (
            ("3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1", "checkmate 9f5b 4a5b S*4b"),
            ("7nl/7k1/6p2/6S1p/9/9/9/9/9 b GS2r2b3g2s3n3l16p 1", "checkmate S*2c 2b1c 2c1b+ 1c1b G*2c"),
        )
        for index, (sfen, expected) in enumerate(problems):
            if index:
                send("setoption name Threads value 2")
                send("isready")
                read_until("readyok")
            send("position sfen " + sfen)
            send("go mate 5000")
            actual = read_until("checkmate ")[-1]
            if actual != expected:
                raise RuntimeError(f"expected {expected!r}, got {actual!r}")
        send("position sfen " + problems[0][0])
        send("go mate 5000")
        send("stop")
        read_until("checkmate ")
        send("position sfen " + problems[0][0])
        send("go mate 5000")
        send("quit")
        read_until("checkmate ")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with {process.returncode}")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print("YaneuraOuMateEngine USI search, resize, stop and active-search quit passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python mate_engine_smoke.py ENGINE")
    main(sys.argv[1])
