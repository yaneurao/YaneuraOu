"""Exercise TensorRT model-cache invalidation with tiny ONNX models.

Requires a built TensorRT engine, NVIDIA trtexec, numpy, and onnx. Example:
    py tools/tests/deep/tensorrt_model_cache_smoke.py --engine PATH --trtexec PATH
"""

import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_model(directory, bias, external=False):
    directory.mkdir(parents=True, exist_ok=True)
    inputs = [helper.make_tensor_value_info("input1", TensorProto.FLOAT, ["N", 62, 9, 9]),
              helper.make_tensor_value_info("input2", TensorProto.FLOAT, ["N", 119, 9, 9])]
    outputs = [helper.make_tensor_value_info("output_policy", TensorProto.FLOAT, ["N", 2187]),
               helper.make_tensor_value_info("output_value", TensorProto.FLOAT, ["N", 1])]
    initializers = [numpy_helper.from_array(np.linspace(-1, 1, 2187, dtype=np.float32).reshape(1, 2187), "weights"),
                    numpy_helper.from_array(np.array([bias], dtype=np.float32), "bias")]
    nodes = [helper.make_node("ReduceMean", ["input1"], ["a"], axes=[1, 2, 3], keepdims=0),
             helper.make_node("ReduceMean", ["input2"], ["b"], axes=[1, 2, 3], keepdims=0),
             helper.make_node("Add", ["a", "b"], ["m"]),
             helper.make_node("Unsqueeze", ["m"], ["u"], axes=[1]),
             helper.make_node("Mul", ["u", "weights"], ["output_policy"]),
             helper.make_node("Add", ["u", "bias"], ["z"]),
             helper.make_node("Sigmoid", ["z"], ["output_value"])]
    model = helper.make_model(helper.make_graph(nodes, "cachetest", inputs, outputs, initializers),
                              opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save_model(model, directory / "model.onnx", save_as_external_data=external,
                    all_tensors_to_one_file=True, location="weights.data", size_threshold=0)


class Engine:
    def __init__(self, executable, root):
        env = os.environ.copy()
        env["PATH"] = str(executable.parent) + os.pathsep + env["PATH"]
        self.proc = subprocess.Popen([str(executable)], cwd=root, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.lines = queue.Queue()
        def reader():
            for line in self.proc.stdout:
                self.lines.put(line.rstrip())
            self.lines.put(None)
        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()
        self.send("usi")
        self.until("usiok")
        for name, value in [("EvalDir", root), ("DNN_Model", "model.onnx"),
                            ("ModelArchitecture", "dlshogi-WCSC35"), ("UCT_Threads", 1),
                            ("DNN_Batch_Size", 8), ("DNN_CudaGraph", "false"),
                            ("PV_Mate_Search_Threads", 0), ("USI_OwnBook", "false")]:
            self.send(f"setoption name {name} value {value}")

    def send(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def until(self, prefix):
        result = []
        deadline = time.monotonic() + 300
        while True:
            line = self.lines.get(timeout=max(1, deadline - time.monotonic()))
            if line is None:
                raise RuntimeError(f"engine exited: {self.proc.poll()}\n" + "\n".join(result))
            result.append(line)
            if line.startswith(prefix):
                return result

    def ready(self):
        self.send("isready")
        return self.until("readyok")

    def search(self, newgame=True):
        if newgame:
            self.send("usinewgame")
        self.send("position startpos")
        self.send("go nodes 100")
        return self.until("bestmove")

    def close(self):
        if self.proc.poll() is None:
            self.send("quit")
            self.proc.wait(timeout=60)
        if self.proc.returncode != 0:
            raise RuntimeError(f"engine exit code {self.proc.returncode}")


def assert_event(lines, needle, expected):
    actual = sum(needle in line for line in lines)
    if actual != expected:
        raise AssertionError(f"{needle}: expected {expected}, got {actual}\n" + "\n".join(lines))


def check_value(trtexec, root, expected):
    np.zeros((1, 62, 9, 9), np.float32).tofile(root / "x1.bin")
    np.zeros((1, 119, 9, 9), np.float32).tofile(root / "x2.bin")
    plans = list(root.glob("*.profiles1.*.serialized"))
    assert len(plans) == 1, plans
    env = os.environ.copy()
    env["PATH"] = str(trtexec.parent) + os.pathsep + env["PATH"]
    subprocess.run([str(trtexec), f"--loadEngine={plans[0].name}",
                    "--shapes=input1:1x62x9x9,input2:1x119x9x9",
                    "--loadInputs=input1:x1.bin,input2:x2.bin",
                    "--warmUp=0", "--duration=0", "--iterations=1",
                    "--exportOutput=output.json"], env=env, cwd=root,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=120)
    with (root / "output.json").open(encoding="utf-8") as file:
        tensors = json.load(file)
    value = next(x for x in tensors if x["name"] == "output_value")["values"][0]
    assert abs(value - expected) < 0.001, value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--trtexec", type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fukaura-model-cache-") as temporary:
        root = Path(temporary)
        make_model(root / "a", -5)
        make_model(root / "b", 5)
        work = root / "normal"
        work.mkdir()
        shutil.copyfile(root / "a" / "model.onnx", work / "model.onnx")
        engine = Engine(args.engine, work)
        try:
            assert_event(engine.ready(), "build the model file", 1)
            engine.search()
            engine.send("setoption name Softmax_Temperature value 100")
            assert_event(engine.search(newgame=False), "Softmax temperature changed; clearing UCT tree and NN cache", 1)
            engine.send("setoption name Softmax_Temperature value 174")
            lines = engine.ready()
            assert_event(lines, "clearing UCT tree", 1)
            assert_event(lines, "build the model file", 0)
            engine.search()
            old = (work / "model.onnx").stat()
            shutil.copyfile(root / "b" / "model.onnx", work / "model.onnx")
            os.utime(work / "model.onnx", ns=(old.st_atime_ns, old.st_mtime_ns))
            assert (work / "model.onnx").stat().st_size == old.st_size
            lines = engine.ready()
            assert_event(lines, "Start loading the model file", 1)
            assert_event(lines, "build the model file", 1)
            assert_event(lines, "clearing UCT tree", 1)
            assert_event(engine.ready(), "Start loading the model file", 0)
            # Recreate groups in both directions and exercise their host-buffer lifetime.
            engine.send("setoption name UCT_Threads value 2")
            assert_event(engine.ready(), "build the model file", 1)
            engine.search()
            engine.send("setoption name UCT_Threads value 1")
            assert_event(engine.ready(), "build the model file", 0)
            engine.search()
        finally:
            engine.close()
        check_value(args.trtexec, work, 0.993307)
        engine = Engine(args.engine, work)
        try:
            assert_event(engine.ready(), "build the model file", 0)
        finally:
            engine.close()

        # A damaged plan with matching metadata must also be rebuilt.
        plans = list(work.glob("*.profiles1.*.serialized"))
        assert len(plans) == 1, plans
        plans[0].write_bytes(b"broken TensorRT plan")
        engine = Engine(args.engine, work)
        try:
            lines = engine.ready()
            assert_event(lines, "Failed to deserialize the model file", 1)
            assert_event(lines, "build the model file", 1)
        finally:
            engine.close()
        check_value(args.trtexec, work, 0.993307)

        # An old cache has no fingerprint and must not be trusted for a new model.
        metadata = list(work.glob("*.profiles1.*.modelhash"))
        assert len(metadata) == 1, metadata
        metadata[0].unlink()
        shutil.copyfile(root / "a" / "model.onnx", work / "model.onnx")
        engine = Engine(args.engine, work)
        try:
            assert_event(engine.ready(), "build the model file", 1)
        finally:
            engine.close()
        check_value(args.trtexec, work, 0.006693)

        make_model(root / "external-a", -5, external=True)
        make_model(root / "external-b", 5, external=True)
        assert (root / "external-a" / "model.onnx").read_bytes() == (root / "external-b" / "model.onnx").read_bytes()
        work = root / "external"
        shutil.copytree(root / "external-a", work)
        engine = Engine(args.engine, work)
        try:
            lines = engine.ready()
            assert_event(lines, "external data; TensorRT cache reuse is disabled", 1)
            assert_event(lines, "build the model file", 1)
            engine.search()
            shutil.copyfile(root / "external-b" / "weights.data", work / "weights.data")
            lines = engine.ready()
            assert_event(lines, "Start loading the model file", 1)
            assert_event(lines, "build the model file", 1)
            assert_event(lines, "clearing UCT tree", 1)
        finally:
            engine.close()
        check_value(args.trtexec, work, 0.993307)
    print("TensorRT model cache and external-data smoke tests passed")


if __name__ == "__main__":
    main()
