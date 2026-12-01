"""Build and run the dual-engine smoke test with test-only evaluation data."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(onnx_root, compiler, policy_book=False):
    repo = Path(__file__).resolve().parents[3]
    onnx_root = Path(onnx_root).resolve()
    architecture = "SFNN_halfka2_1024_7_64_k3k3z"

    with tempfile.TemporaryDirectory(prefix="yane-dual-mock-") as directory:
        root = Path(directory)
        shutil.copytree(repo / "source", root / "source")
        os.symlink(repo / "tools", root / "tools", target_is_directory=True)
        # The public header must stand alone and leave the global Worker name free.
        subprocess.run([
            compiler, "-std=c++17", "-DYANEURAOU_ENGINE_DEEP", "-DONNXRUNTIME",
            "-DORT_CPU", "-I", str(root / "source"), "-x", "c++", "-fsyntax-only", "-",
        ], input='#include "engine/dlshogi-engine/FukauraOuEngine.h"\nclass Worker {};\n',
            text=True, check=True)
        # The replacement is confined to the temporary tree; production uses ONNX Runtime.
        shutil.copyfile(repo / "tools/build/tests/wasm_deep_mock_nn.cpp",
                        root / "source/eval/deep/nn.cpp")
        # Exercise the same registration path as SPSA-generated TUNE entries.
        # The smoke test destroys and recreates the standard engine, so a
        # duplicate registration would make its second option setup fail.
        search = root / "source/engine/yaneuraou-engine/yaneuraou-search.cpp"
        text = search.read_text(encoding="utf-8-sig")
        declaration = "%%TUNE_DECLARATION%%"
        options = "%%TUNE_OPTIONS%%"
        if text.count(declaration) != 1 or text.count(options) != 1:
            raise RuntimeError("could not locate search tuning markers")
        declaration_line = next(line for line in text.splitlines() if declaration in line)
        options_line = next(line for line in text.splitlines() if options in line)
        text = text.replace(declaration_line, declaration_line +
                            "\nint dual_engine_test_tune = 42;"
                            "\nint dual_engine_test_reduction_scale = 2872;"
                            "\nstd::atomic<int> dual_engine_test_reductions{0};", 1)
        text = text.replace(options_line, options_line + "\n        TUNE(SetRange(1, 100), "
                            "dual_engine_test_tune, SetDefaultRange);"
                            "\n        TUNE(SetRange(0, 5526), "
                            "dual_engine_test_reduction_scale, SetDefaultRange);", 1)
        reductions = "void initialize_reductions(std::array<int, MAX_MOVES>& reductions) {"
        if text.count(reductions) != 1:
            raise RuntimeError("could not locate reductions initialization")
        text = text.replace(reductions, reductions + "\n    ++dual_engine_test_reductions;", 1)
        reduction_expression = "reductions[i] = int(2872 / 128.0 * std::log(i))"
        if text.count(reduction_expression) != 1:
            raise RuntimeError("could not locate the reductions coefficient")
        text = text.replace(reduction_expression,
                            "reductions[i] = int(dual_engine_test_reduction_scale / 128.0 * std::log(i))", 1)
        search.write_text(text, encoding="utf-8-sig")
        smoke = root / "source/testcmd/dual_engine_smoke.cpp"
        text = smoke.read_text(encoding="utf-8-sig")
        text = text.replace("#include <chrono>", "#include <chrono>\n#include <cmath>", 1)
        first = "    auto alphaUsi = std::make_unique<USIEngine>(alphaBeta);"
        second = "    USIEngine alphaUsi(*alpha);"
        if text.count(first) != 1 or text.count(second) != 1:
            raise RuntimeError("could not locate standard engine setup")
        namespace = "using namespace YaneuraOu;"
        if text.count(namespace) != 1:
            raise RuntimeError("could not locate smoke test namespace")
        text = text.replace(namespace, namespace +
                            "\nnamespace YaneuraOu { extern int dual_engine_test_tune;"
                            " extern std::atomic<int> dual_engine_test_reductions; }", 1)
        text = text.replace(first, first + '\n    set_option(alphaBeta, "dual_engine_test_tune", "73");'
                            '\n    set_option(alphaBeta, "FV_SCALE", "24");'
                            '\n    if (dual_engine_test_tune != 73 || Eval::NNUE::FV_SCALE != 24)'
                            '\n        return 1;', 1)
        text = text.replace(second, second + '\n    if (int(alpha->get_options()["dual_engine_test_tune"]) != 42'
                            '\n        || dual_engine_test_tune != 42'
                            '\n        || int(alpha->get_options()["FV_SCALE"]) != Eval::NNUE::FV_SCALE)'
                            '\n        return false;', 1)
        resize_marker = "    // スレッド再生成ではStockfishと同様に探索マネージャーも初期化される。"
        if text.count(resize_marker) != 1:
            raise RuntimeError("could not locate thread resize test")
        resize_test = '''    // 調整した係数が次のisreadyで共有reductions表に反映される。
    for (int scale : {1800, 3300}) {
        set_option(alphaBeta, "dual_engine_test_reduction_scale", std::to_string(scale));
        alphaBeta.isready();
        const auto& reductions = alphaBeta.get_threads()->main_thread()->worker->reductions;
        if (reductions[64] != int(scale / 128.0 * std::log(64))) {
            std::cerr << "tuned reduction coefficient was not applied\\n";
            return 1;
        }
    }

    // 1スレッド探索中は、共有reductions表を再構築せずにメインWorkerを待つ。
    set_option(alphaBeta, "Threads", "1");
    alphaBeta.isready();
    const int reductionsBefore = dual_engine_test_reductions.load();
    Search::LimitsType resizeLimits;
    resizeLimits.infinite = 1;
    resizeLimits.startTime = now();
    alphaBeta.go(resizeLimits);
    const auto searchDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!alphaBeta.get_threads()->nodes_searched()
           && std::chrono::steady_clock::now() < searchDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!alphaBeta.get_threads()->nodes_searched()) {
        alphaBeta.stop();
        alphaBeta.wait_for_search_finished();
        return 1;
    }
    std::atomic_bool resizeStarted{false};
    std::thread resizeThread([&] {
        resizeStarted = true;
        alphaBeta.resize_threads();
    });
    while (!resizeStarted)
        std::this_thread::yield();
    const auto resizeDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (dual_engine_test_reductions == reductionsBefore
           && std::chrono::steady_clock::now() < resizeDeadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool rebuiltDuringSearch = dual_engine_test_reductions != reductionsBefore;
    alphaBeta.stop();
    resizeThread.join();
    if (rebuiltDuringSearch || alphaResults != 1) {
        std::cerr << "reductions rebuilt before main search finished\\n";
        return 1;
    }
    alphaResults = 0;
    set_option(alphaBeta, "Threads", "2");
    alphaBeta.isready();

'''
        text = text.replace(resize_marker, resize_test + resize_marker, 1)
        smoke.write_text(text, encoding="utf-8-sig")
        model = root / "model.onnx"
        model.touch()
        eval_dir, reload_dir = root / "eval", root / "reload-eval"
        for target, mode in ((eval_dir, "zero"), (reload_dir, "random-small")):
            target.mkdir()
            subprocess.run([
                sys.executable, str(repo / "tools/build/nnue_dummy_gen.py"),
                architecture, str(target / "nn.bin"), "--dummy-mode", mode,
            ], check=True)

        binary = root / "dual-engine-smoke"
        subprocess.run([
            "make", "-j2", "normal", f"COMPILER={compiler}", "TARGET_CPU=AVX2",
            f"YANEURAOU_EDITION=YANEURAOU_ENGINE_{architecture}",
            "DUAL_ENGINE=1", "DUAL_ENGINE_SMOKE=1", f"OBJDIR={root / 'obj'}",
            f"TARGET={binary}", f"EXTRA_CPPFLAGS=-I{onnx_root / 'include'}"
            + (" -DUSE_POLICY_BOOK" if policy_book else ""),
            f"EXTRA_LDFLAGS=-L{onnx_root / 'lib'}",
        ], cwd=root / "source", check=True)

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(onnx_root / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        reload_args = ["--pv-mate", "--reload-eval", str(reload_dir)]
        if hasattr(os, "sched_getaffinity"):
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus) >= 2:
                reload_args.extend(["--split-numa", f"{cpus[0]}:{cpus[1]}"])
        for extra in ([], reload_args):
            subprocess.run([str(binary), str(eval_dir), str(model), "--check-option-files", *extra],
                           env=env, check=True, timeout=120)

        # A failed load must report the file and stop before signaling readiness.
        for mode, expected in (("missing", "FileNotFound"), ("truncated", "FileReadError"),
                               ("invalid-header", "FileMismatch")):
            broken_dir = root / mode
            broken_dir.mkdir()
            if mode == "truncated":
                with (eval_dir / "nn.bin").open("rb") as source:
                    (broken_dir / "nn.bin").write_bytes(source.read(32))
            elif mode == "invalid-header":
                (broken_dir / "nn.bin").write_bytes(bytes(32))
            result = subprocess.run([str(binary), str(broken_dir), str(model)], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, timeout=120)
            if (result.returncode == 0 or "Error! : failed to read" not in result.stdout
                    or str(broken_dir / "nn.bin") not in result.stdout
                    or expected not in result.stdout or "readyok" in result.stdout
                    or "bestmove" in result.stdout):
                raise RuntimeError(f"{mode} network failure was not reported correctly "
                                   f"(exit {result.returncode}):\n{result.stdout}")
            print(f"{mode} network load failure reported correctly", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--policy-book"):
        raise SystemExit("usage: python dual_engine_mock_smoke.py ONNX_ROOT COMPILER [--policy-book]")
    main(sys.argv[1], sys.argv[2], len(sys.argv) == 4)
