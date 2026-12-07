// Usage: node wasm_thread_smoke.js path/to/yaneuraou.js
// MATERIAL版で初期化、探索、スレッド再生成を確認する。
const fs = require('fs');
const path = require('path');

const modulePath = path.resolve(process.argv[2]);
const wasmPath = modulePath.replace(/\.js$/, '.wasm');
const createEngine = require(modulePath);

(async () => {
  const engine = await createEngine({ wasmBinary: fs.readFileSync(wasmPath) });
  const timer = setTimeout(() => {
    console.error('Wasm thread smoke test timed out');
    process.exit(1);
  }, 30000);
  let phase = 0;
  engine.addMessageListener(line => {
    if (line === 'usiok' && phase === 0) {
      phase = 1;
      engine.postMessage('setoption name USI_Hash value 16');
      engine.postMessage('setoption name Threads value 1');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 1) {
      phase = 2;
      engine.postMessage('position startpos');
      engine.postMessage('go depth 4');
    } else if (line.startsWith('bestmove ') && phase === 2) {
      phase = 3;
      engine.postMessage('setoption name Threads value 2');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 3) {
      phase = 4;
      engine.postMessage('position startpos moves 7g7f');
      engine.postMessage('go depth 4');
    } else if (line.startsWith('bestmove ') && phase === 4) {
      clearTimeout(timer);
      engine.terminate();
      console.log('Wasm thread smoke test passed');
      process.exit(0);
    }
  });
  engine.postMessage('usi');
})().catch(error => {
  console.error(error);
  process.exit(1);
});
