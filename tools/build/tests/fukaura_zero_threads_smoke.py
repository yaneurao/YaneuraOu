"""Check FukauraOu initialization failures and recovery with an ONNX model."""

from pathlib import Path
import queue
import subprocess
import sys
import threading


def main(binary, model_path):
    model = Path(model_path).resolve()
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
            line = output.get(timeout=30)
            if line is None:
                raise RuntimeError(f"engine exited while waiting for {prefix}: {lines}")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    try:
        for option in (
            f"EvalDir value {model.parent}", f"DNN_Model value {model.name}.missing",
            "BookFile value no_book", "DNN_Batch_Size value 1", "UCT_NodeLimit value 10000",
            "PV_Mate_Search_Threads value 1", "PV_Mate_Search_Nodes value 100",
            "LeafDfpnNodesLimit value 0",
        ):
            send("setoption name " + option)

        for count, disabled in ((0, ""), (1, ""), (1, "1"), (1, "")):
            send(f"setoption name UCT_Threads value {count}")
            send(f"setoption name Disabled_GPU value {disabled}")
            if count == 1 and not disabled:
                send(f"setoption name DNN_Model value {model.name}")
            send("isready")
            lines = read_until("readyok")
            unavailable = count == 0 or bool(disabled)
            if unavailable and not any("total threads = 0" in line for line in lines):
                raise RuntimeError(f"missing zero-thread diagnostic: {lines}")
            send("position startpos")
            send("go nodes 4")
            lines = read_until("bestmove ")
            if (lines[-1] == "bestmove resign") != unavailable:
                raise RuntimeError(f"unexpected result for count={count}, disabled={disabled!r}: {lines}")
            if count == 0:
                for command, finish in (("go infinite", "stop"),
                                        ("go ponder depth 1", "ponderhit")):
                    send(command)
                    read_until("info string FukauraOu is not ready to search")
                    try:
                        early = output.get(timeout=0.2)
                    except queue.Empty:
                        early = None
                    if early is not None:
                        raise RuntimeError(f"unexpected output before {finish}: {early}")
                    send(finish)
                    if read_until("bestmove ")[-1] != "bestmove resign":
                        raise RuntimeError(f"unexpected result after {finish}")
                send("go ponder infinite")
                read_until("info string FukauraOu is not ready to search")
                send("ponderhit")
                try:
                    early = output.get(timeout=0.2)
                except queue.Empty:
                    early = None
                if early is not None:
                    raise RuntimeError(f"infinite ponder ended before stop: {early}")
                send("stop")
                if read_until("bestmove ")[-1] != "bestmove resign":
                    raise RuntimeError("unexpected result after infinite ponder stop")

        # 読み込み済みモデルがある状態でも、存在しないモデルでは古い設定を使わない。
        for exists in (False, True, False, True):
            send(f"setoption name DNN_Model value {model.name if exists else model.name + '.missing'}")
            send("isready")
            lines = read_until("readyok")
            if not exists and not any(line.startswith("info string Error! : ") and "file not found" in line
                                      for line in lines):
                raise RuntimeError(f"missing model diagnostic: {lines}")
            send("position startpos")
            send("go nodes 4")
            lines = read_until("bestmove ")
            if (lines[-1] == "bestmove resign") == exists:
                raise RuntimeError(f"unexpected result for model exists={exists}: {lines}")

        send("quit")
        if process.wait(timeout=10) != 0:
            raise RuntimeError("engine failed to exit")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    print("FukauraOu initialization failure handling and recovery passed")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python fukaura_zero_threads_smoke.py ENGINE MODEL.onnx")
    main(*sys.argv[1:])
