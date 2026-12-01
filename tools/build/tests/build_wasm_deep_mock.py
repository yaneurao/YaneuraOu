"""Build a temporary Wasm FukauraOu with a test-only inference backend."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(output):
    repo = Path(__file__).resolve().parents[3]
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yane-wasm-deep-mock-") as directory:
        root = Path(directory)
        shutil.copytree(repo / "source", root / "source")
        os.symlink(repo / "tools", root / "tools", target_is_directory=True)
        shutil.copyfile(repo / "tools/build/tests/wasm_deep_mock_nn.cpp",
                        root / "source/eval/deep/nn.cpp")

        # No actual Wasm inference backend is selected in this test. Provide its
        # display name and batch-size option only in the temporary source tree.
        config = root / "source/config.h"
        with config.open("a", encoding="utf-8") as stream:
            stream.write('\n#ifndef EVAL_TYPE_NAME\n#define EVAL_TYPE_NAME "MOCK"\n#endif\n')
        engine = root / "source/engine/dlshogi-engine/FukauraOuEngine.cpp"
        text = engine.read_text(encoding="utf-8-sig")
        old = '#elif defined(ONNXRUNTIME)\n    // CPU'
        if text.count(old) != 1:
            raise RuntimeError("could not locate the DNN batch-size option")
        engine.write_text(text.replace(old, '#elif 1\n    // CPU'), encoding="utf-8-sig")

        subprocess.run([
            "make", "-j2", "tournament", "COMPILER=em++", "TARGET_CPU=WASM",
            "YANEURAOU_EDITION=YANEURAOU_ENGINE_DEEP", f"OBJDIR={root / 'obj'}",
            f"TARGET={output}", "EM_EXPORT_NAME=YaneuraOu_DeepMock",
            "EM_INITIAL_MEMORY_SIZE=167772160",
        ], cwd=root / "source", check=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_wasm_deep_mock.py OUTPUT.js")
    main(sys.argv[1])
