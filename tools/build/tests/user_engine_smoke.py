"""Exercise USER_ENGINE's USI lifecycle: python user_engine_smoke.py ENGINE."""

import subprocess
import queue
import sys
import threading
import time


def main(engine_path):
    process = subprocess.Popen(
        [engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    watchdog = threading.Timer(30, process.kill)
    watchdog.start()
    output = queue.Queue()

    def collect_output():
        for line in process.stdout:
            output.put(line)
        output.put(None)

    threading.Thread(target=collect_output, daemon=True).start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = output.get(timeout=25)
            if line is None:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    def wait_without_bestmove(seconds):
        lines = []
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                line = output.get(timeout=remaining)
            except queue.Empty:
                break
            if line is None or line.startswith("bestmove "):
                raise RuntimeError("search ended before stop or ponderhit")
            lines.append(line.rstrip())
        return lines

    try:
        send("usi")
        read_until("usiok")
        send("qsearch_psv input.psv output.psv")
        lines = read_until("info string qsearch_psv failed")
        if "info string qsearch_psv is not supported by this engine." not in lines:
            raise RuntimeError(f"missing unsupported qsearch_psv message: {lines}")
        send("setoption name USI_Ponder value true")
        send("getoption USI_Ponder")
        if not read_until("Options[USI_Ponder]")[-1].endswith("= true"):
            raise RuntimeError("USI_Ponder option was not updated")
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
            lines = []
            if count == 2:
                lines = wait_without_bestmove(1.2)
            send("stop")
            lines += read_until("bestmove ")
            workers = [line for line in lines if line.startswith("UserWorker::start_searching")]
            if len(workers) != count or any(" w - 2" not in line for line in workers):
                raise RuntimeError(f"wrong worker count or position: {workers}")
        send("position startpos")
        send("go depth 1")
        read_until("bestmove ")
        send("go ponder depth 1")
        wait_without_bestmove(1.2)
        send("ponderhit")
        read_until("bestmove ")
        send("go ponder depth 1")
        send("ponderhit")
        read_until("bestmove ")
        send("go ponder depth 1")
        send("stop")
        read_until("bestmove ")
        send("setoption name Stochastic_Ponder value true")
        send("getoption Stochastic_Ponder")
        if not read_until("Options[Stochastic_Ponder]")[-1].endswith("= true"):
            raise RuntimeError("Stochastic_Ponder option was not updated")
        # このエンジンのisreadyは局面を維持するので、ponder用の手順も維持する。
        send("position startpos moves 7g7f 3c3d")
        send("isready")
        read_until("readyok")
        send("go ponder depth 1")
        for _ in range(3):
            lines = read_until("UserWorker::start_searching")
            if " w - 2" not in lines[-1]:
                raise RuntimeError(f"ponder lost position history after isready: {lines}")
        send("stop")
        read_until("bestmove ")
        # 同じponderをstop後に再開しても、さらに1手巻き戻さない。
        send("go ponder depth 1")
        for _ in range(3):
            lines = read_until("UserWorker::start_searching")
            if " w - 2" not in lines[-1]:
                raise RuntimeError(f"repeated ponder rewound twice: {lines}")
        send("stop")
        read_until("bestmove ")
        # isready後は以前の巻き戻しを終了し、現在の手順から判定する。
        send("isready")
        read_until("readyok")
        send("go ponder depth 1")
        for _ in range(3):
            lines = read_until("UserWorker::start_searching")
            if " b - 1" not in lines[-1]:
                raise RuntimeError(f"ponder retained rewind state after isready: {lines}")
        send("stop")
        read_until("bestmove ")
        # benchの内部でpositionが設定され、開始局面に手順がなくなる。
        send("position startpos moves 7g7f 3c3d")
        send("bench 16 1 1 current depth")
        read_until("Nodes/second")
        send("go ponder depth 1")
        lines = read_until("UserWorker::start_searching")
        if " b - 3" not in lines[-1]:
            raise RuntimeError(f"ponder used old history after bench: {lines}")
        send("stop")
        read_until("bestmove ")
        send("setoption name Threads value 3")
        send("position startpos moves 7g7f")
        send("go ponder depth 1")
        for _ in range(3):
            lines = read_until("UserWorker::start_searching")
            if any(line.startswith("bestmove ") for line in lines):
                raise RuntimeError(f"stochastic ponder ended early: {lines}")
        send("ponderhit")
        lines = read_until("UserWorker::start_searching")
        if any(line.startswith("bestmove ") for line in lines):
            raise RuntimeError(f"bestmove emitted during stochastic ponder switch: {lines}")
        send("stop")
        read_until("bestmove ")
        send("position startpos moves 7g7f")
        send("flip")
        send("go ponder depth 1")
        for _ in range(3):
            lines = read_until("UserWorker::start_searching")
            if " b - 2" not in lines[-1]:
                raise RuntimeError(f"ponder did not use the flipped position: {lines}")
        send("stop")
        read_until("bestmove ")
        send("go infinite")
        send("quit")
        read_until("bestmove ")
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with {process.returncode}")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print("USER_ENGINE finite, infinite, ponderhit, stochastic ponder, resize and active-search quit passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python user_engine_smoke.py ENGINE")
    main(sys.argv[1])
