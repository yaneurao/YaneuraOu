// Usage: node wasm_generic_user_smoke.js path/to/user-engine.js
const fs = require('fs');
const path = require('path');

const modulePath = path.resolve(process.argv[2]);
const createEngine = require(modulePath);

(async () => {
  const engine = await createEngine({ wasmBinary: fs.readFileSync(modulePath.replace(/\.js$/, '.wasm')) });
  let ticks = 0;
  const ticker = setInterval(() => ++ticks, 20);
  const timeout = setTimeout(() => {
    console.error('Wasm generic user engine test timed out');
    process.exit(1);
  }, 30000);
  let phase = 0;
  let workerLines = [];
  let stopSent = false;
  let ponderhitSent = false;
  engine.addMessageListener(line => {
    if (line.startsWith('UserWorker::start_searching'))
      workerLines.push(line);
    if (line === 'usiok' && phase === 0) {
      phase = 1;
      engine.postMessage('setoption name NumaPolicy value none');
      engine.postMessage('setoption name Threads value 2');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 1) {
      phase = 2;
      engine.postMessage('position startpos moves 7g7f');
      engine.postMessage('go infinite');
      setTimeout(() => {
        stopSent = true;
        engine.postMessage('stop');
      }, 1200);
    } else if (line.startsWith('bestmove ') && phase === 2) {
      if (!stopSent || workerLines.length !== 2 || workerLines.some(s => s.includes(' b - 1')))
        throw new Error('wrong workers or position: ' + workerLines.join(' | '));
      workerLines = [];
      phase = 3;
      engine.postMessage('setoption name Threads value 3');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 3) {
      phase = 4;
      engine.postMessage('position startpos moves 7g7f');
      engine.postMessage('go infinite');
      engine.postMessage('stop');
    } else if (line.startsWith('bestmove ') && phase === 4) {
      if (workerLines.length !== 3 || workerLines.some(s => s.includes(' b - 1')) || ticks < 10)
        throw new Error('wrong workers, position, or blocked event loop: ' + workerLines.join(' | '));
      workerLines = [];
      phase = 5;
      engine.postMessage('go ponder depth 1');
      setTimeout(() => {
        ponderhitSent = true;
        engine.postMessage('ponderhit');
      }, 1200);
    } else if (line.startsWith('bestmove ') && phase === 5) {
      if (!ponderhitSent || workerLines.length !== 3)
        throw new Error('ponder search ended early or used wrong workers');
      clearTimeout(timeout);
      clearInterval(ticker);
      engine.terminate();
      console.log('Wasm generic user engine test passed');
      process.exit(0);
    }
  });
  engine.postMessage('usi');
})().catch(error => {
  console.error(error);
  process.exit(1);
});
