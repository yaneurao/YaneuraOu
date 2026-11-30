"""Exercise USER_ENGINE's USI lifecycle: python user_engine_smoke.py ENGINE."""

import subprocess
import sys
import threading


def main(engine_path):
    process = subprocess.Popen(
        [engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    watchdog = threading.Timer(30, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    try:
        send("usi")
        read_until("usiok")
        send("setoption name NumaPolicy value none")
        send("setoption name Threads value 2")
        send("isready")
        read_until("readyok")
        for count in (2, 3):
            if count == 3:
                send("setoption name Threads value 3")
                send("isready")
                read_until("readyok")
            send("position startpos moves 7g7f")
            send("go infinite")
            send("stop")
            lines = read_until("bestmove ")
            workers = [line for line in lines if line.startswith("UserWorker::start_searching")]
            if len(workers) != count or any(" w - 2" not in line for line in workers):
                raise RuntimeError(f"wrong worker count or position: {workers}")
        send("quit")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with {process.returncode}")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print("USER_ENGINE USI resize, position, stop and repeat passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python user_engine_smoke.py ENGINE")
    main(sys.argv[1])
