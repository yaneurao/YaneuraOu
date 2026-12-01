"""Verify that option files are applied after an active search finishes."""

from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading


def main(binary):
    with tempfile.TemporaryDirectory(prefix="yane-option-search-") as directory:
        root = Path(directory)
        engine = root / Path(binary).name
        shutil.copy2(binary, engine)
        process = subprocess.Popen([str(engine)], cwd=root, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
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
            (root / "engine_options.txt").write_text("HogeOption updated\n", encoding="utf-8")
            send("isready")
            lines = read_until("readyok")
            bestmove = next((i for i, line in enumerate(lines) if line.startswith("bestmove ")), -1)
            applied = next((i for i, line in enumerate(lines)
                            if "engine option override. name = HogeOption" in line), -1)
            if bestmove < 0 or applied < 0 or bestmove >= applied:
                raise RuntimeError(f"options were applied before search finished: {lines}")
            send("quit")
            if process.wait(timeout=10) != 0:
                raise RuntimeError("engine failed to exit")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    print("option files applied after search finished")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python option_file_search_smoke.py USER_ENGINE")
    main(sys.argv[1])
