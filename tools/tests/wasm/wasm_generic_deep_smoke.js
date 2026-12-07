// Usage: node wasm_generic_deep_smoke.js path/to/deep-mock.js
// The test-only model returns constant values; this checks thread lifecycle only.
const fs = require('fs');
const path = require('path');
const modulePath = path.resolve(process.argv[2]);
const createEngine = require(modulePath);

(async () => {
  const engine = await createEngine({ wasmBinary: fs.readFileSync(modulePath.replace(/\.js$/, '.wasm')) });
  engine.FS.writeFile('/model.onnx', new Uint8Array([0]));
  let phase = 0;
  let ticks = 0;
  let missingModelReported = false;
  let deviceQueries = 0;
  let queriesBeforeEnabled = 0;
  const ticker = setInterval(() => ++ticks, 5);
  const timeout = setTimeout(() => {
    console.error('Wasm generic deep engine test timed out, phase ' + phase);
    process.exit(1);
  }, 45000);
  engine.addMessageListener(line => {
    if (line === 'info string test mock device query') ++deviceQueries;
    if (line.startsWith('Error!') || line.startsWith('Error :'))
      throw new Error(line);
    if (phase === 6 && line.startsWith('info string Error! : ') && line.includes('file not found'))
      missingModelReported = true;
    if (line === 'usiok' && phase === 0) {
      phase = 1;
      for (const option of [
        'NumaPolicy value none', 'EvalDir value /', 'DNN_Model value model.onnx',
        'BookFile value no_book', 'UCT_Threads value 0', 'DNN_Batch_Size value 1',
        'UCT_NodeLimit value 10000', 'PV_Mate_Search_Threads value 0',
        'LeafDfpnNodesLimit value 0',
      ]) engine.postMessage('setoption name ' + option);
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 1) {
      if (deviceQueries !== 0) throw new Error('zero-thread initialization queried devices');
      phase = 2;
      engine.postMessage('position startpos');
      engine.postMessage('go infinite');
      setTimeout(() => engine.postMessage('stop'), 100);
    } else if (line.startsWith('bestmove ') && phase === 2) {
      if (line !== 'bestmove resign') throw new Error('zero-thread search did not return resign');
      phase = 10;
      engine.postMessage('setoption name UCT_Threads value 2');
      engine.postMessage('setoption name Max_GPU value 2');
      engine.postMessage('setoption name Disabled_GPU value 2,1,1');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 10) {
      if (deviceQueries !== 0) throw new Error('all-disabled initialization queried devices');
      phase = 11;
      engine.postMessage('go nodes 4');
    } else if (line.startsWith('bestmove ') && phase === 11) {
      if (line !== 'bestmove resign') throw new Error('all-disabled search did not return resign');
      phase = 12;
      engine.postMessage('setoption name Disabled_GPU value 1');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 12) {
      if (deviceQueries === 0) throw new Error('partially disabled initialization did not query devices');
      phase = 13;
      engine.postMessage('go nodes 4');
    } else if (line.startsWith('bestmove ') && phase === 13) {
      if (line !== 'bestmove resign') throw new Error('disabled detected device did not return resign');
      queriesBeforeEnabled = deviceQueries;
      phase = 3;
      engine.postMessage('setoption name Max_GPU value 1');
      engine.postMessage('setoption name Disabled_GPU value');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 3) {
      if (deviceQueries <= queriesBeforeEnabled) throw new Error('enabled initialization did not query devices');
      phase = 4;
      engine.postMessage('position startpos');
      engine.postMessage('go infinite');
      setTimeout(() => engine.postMessage('stop'), 100);
    } else if (line.startsWith('bestmove ') && phase === 4) {
      phase = 5;
      engine.postMessage('position startpos moves 7g7f');
      engine.postMessage('go infinite');
      setTimeout(() => engine.postMessage('stop'), 100);
    } else if (line.startsWith('bestmove ') && phase === 5) {
      phase = 6;
      engine.postMessage('setoption name DNN_Model value missing.onnx');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 6) {
      if (!missingModelReported) throw new Error('missing model diagnostic was not reported as USI info');
      phase = 7;
      engine.postMessage('go nodes 4');
    } else if (line.startsWith('bestmove ') && phase === 7) {
      if (line !== 'bestmove resign') throw new Error('missing model search did not return resign');
      phase = 8;
      engine.postMessage('setoption name DNN_Model value model.onnx');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 8) {
      phase = 9;
      engine.postMessage('position startpos');
      engine.postMessage('go nodes 4');
    } else if (line.startsWith('bestmove ') && phase === 9) {
      if (line === 'bestmove resign') throw new Error('model did not recover');
      if (ticks < 2) throw new Error('event loop did not run');
      clearTimeout(timeout);
      clearInterval(ticker);
      engine.terminate();
      console.log('Wasm generic deep mock search and stop passed');
      process.exit(0);
    }
  });
  engine.postMessage('usi');
})().catch(error => {
  console.error(error);
  process.exit(1);
});
