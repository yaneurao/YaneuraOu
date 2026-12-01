"""Exercise FukauraOu's stop and restart: python fukaura_engine_smoke.py ENGINE MODEL.onnx [--pv-mate]."""

from pathlib import Path
import subprocess
import queue
import sys
import threading
import time


def main(engine_path, model_path, pv_mate=False):
    model = Path(model_path).resolve()
    process = subprocess.Popen(
        [engine_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    output = queue.Queue()

    def collect_output():
        for line in process.stdout:
            output.put(line)
        output.put(None)

    threading.Thread(target=collect_output, daemon=True).start()
    watchdog = threading.Timer(45, process.kill)
    watchdog.start()

    def send(command):
        process.stdin.write(command + "\n")
        process.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = output.get(timeout=40)
            if line is None:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines[-8:]}")
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    def wait_without_bestmove(seconds):
        lines = []
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return lines
            try:
                line = output.get(timeout=remaining)
            except queue.Empty:
                return lines
            if line is None:
                raise RuntimeError("engine exited while searching")
            if line.startswith("bestmove "):
                raise RuntimeError(f"bestmove arrived before stop: {line.rstrip()}")
            lines.append(line.rstrip())

    try:
        send("usi")
        read_until("usiok")
        for option in (
            "NumaPolicy value none", f"EvalDir value {model.parent}",
            f"DNN_Model value {model.name}", "BookFile value no_book",
            "UCT_Threads value 1", "DNN_Batch_Size value 1", "UCT_NodeLimit value 100000",
            f"PV_Mate_Search_Threads value {int(pv_mate)}",
            "PV_Mate_Search_Nodes value 10000", "LeafDfpnNodesLimit value 0",
        ):
            send("setoption name " + option)
        send("isready")
        read_until("readyok")
        for round_index, position in enumerate(("position startpos", "position startpos moves 7g7f")):
            if round_index:
                send("setoption name UCT_Threads value 2")
                send("isready")
                read_until("readyok")
            send(position)
            send("go infinite")
            lines = wait_without_bestmove(0.3)
            send("stop")
            lines += read_until("bestmove ")
            if not any(" nodes " in line for line in lines):
                raise RuntimeError(f"no search information: {lines[-5:]}")
            print(lines[-1])
        send("position startpos")
        send("go ponder btime 60000 wtime 60000")
        wait_without_bestmove(0.2)
        send("ponderhit")
        send("stop")
        print(read_until("bestmove ")[-1])
        for limit in ("nodes 100", "movetime 100"):
            send("position startpos")
            send("go " + limit)
            print(read_until("bestmove ")[-1])
        send("position startpos")
        send("go infinite")
        send("quit")
        print(read_until("bestmove ")[-1])
        if process.wait(timeout=5) != 0:
            raise RuntimeError(f"engine exited with {process.returncode}")
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print("FukauraOu USI stop, restart, ponderhit and active-search quit passed")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--pv-mate"):
        raise SystemExit("usage: python fukaura_engine_smoke.py ENGINE MODEL.onnx [--pv-mate]")
    main(sys.argv[1], sys.argv[2], len(sys.argv) == 4)
