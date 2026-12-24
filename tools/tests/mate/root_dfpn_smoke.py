"""USI regression for a normal NNUE/SFNN engine with RootDfpnTime."""

import subprocess
import sys
import threading
import time


def main(engine, eval_dir):
    process = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    watchdog = threading.Timer(45, process.kill)
    watchdog.start()

    def send(command):
        print(command, file=process.stdin, flush=True)

    def until(prefix):
        lines = []
        for line in process.stdout:
            lines.append(line.strip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f"engine exited before {prefix}: {lines[-5:]}")

    def search(position, go="movetime 500", stop=False):
        send("position " + position)
        send("go " + go)
        if stop:
            time.sleep(0.02)
            send("stop")
        return until("bestmove ")

    try:
        send("usi")
        assert any("name RootDfpnTime type spin default 0 " in x for x in until("usiok"))
        for option in ("BookFile value no_book", "EvalDir value " + eval_dir,
                       "USI_Hash value 32", "RootDfpnHash value 64", "RootDfpnTime value 100"):
            send("setoption name " + option)
        easy = "sfen 4k4/9/4P4/9/9/9/9/9/4K4 b G2r2b3g4s4n4l17p 1"
        hard = "sfen 8l/3P4g/3pp1gpn/9/2l4P1/4lk2P/6P+p+B/3L1+p3/7N+p b 2RBSP2g3s2n7p 1"
        for threads in (1, 4, 1):
            send(f"setoption name Threads value {threads}")
            send("isready")
            until("readyok")
            lines = search(hard)
            assert any(" seldepth " in x and " seldepth 0 " not in x and " nodes 0 " not in x for x in lines), lines
            search(hard, stop=True)
            lines = search(hard)
            assert any(" seldepth " in x and " seldepth 0 " not in x for x in lines), lines
            lines = search(easy)
            assert lines[-1] == "bestmove G*5b" and any(
                "score mate 1 " in x and " nodes 0 " in x and " pv G*5b" in x for x in lines), lines
            lines = search("startpos moves 7g7f", "nodes 1000")
            assert any(" nodes " in x and " nodes 0 " not in x for x in lines), lines
        send("quit")
        assert process.wait(timeout=5) == 0
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
        process.wait()
        watchdog.join()


if __name__ == "__main__":
    main(*sys.argv[1:])
