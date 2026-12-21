// Usage: node wasm_generic_mate_smoke.js path/to/mate-engine.js
const fs = require('fs');
const path = require('path');

const modulePath = path.resolve(process.argv[2]);
const createEngine = require(modulePath);
const problems = [
  // The two silver captures lead to symmetric mates.
  ['3sks3/9/4+P4/9/9/+B8/9/9/9 b S2rb4gs4n4l17p 1', ['checkmate 9f5b 4a5b S*4b', 'checkmate 9f5b 6a5b S*6b']],
  ['7nl/7k1/6p2/6S1p/9/9/9/9/9 b GS2r2b3g2s3n3l16p 1', ['checkmate S*2c 2b1c 2c1b+ 1c1b G*2c']],
];

(async () => {
  const engine = await createEngine({ wasmBinary: fs.readFileSync(modulePath.replace(/\.js$/, '.wasm')) });
  let ticks = 0;
  const ticker = setInterval(() => ++ticks, 1);
  const timeout = setTimeout(() => {
    console.error('Wasm generic mate engine test timed out, phase ' + phase);
    process.exit(1);
  }, 60000);
  let phase = 0;
  const search = index => {
    engine.postMessage('position sfen ' + problems[index][0]);
    engine.postMessage('go mate 5000');
  };
  engine.addMessageListener(line => {
    if (line === 'usiok' && phase === 0) {
      phase = 1;
      engine.postMessage('setoption name NumaPolicy value none');
      engine.postMessage('setoption name USI_Hash value 8');
      engine.postMessage('setoption name Threads value 1');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 1) {
      phase = 2;
      search(0);
    } else if (line.startsWith('checkmate ') && phase === 2) {
      if (!problems[0][1].includes(line)) throw new Error('unexpected mate result: ' + line);
      phase = 3;
      engine.postMessage('setoption name Threads value 2');
      engine.postMessage('isready');
    } else if (line === 'readyok' && phase === 3) {
      phase = 4;
      search(1);
    } else if (line.startsWith('checkmate ') && phase === 4) {
      if (!problems[1][1].includes(line)) throw new Error('unexpected mate result: ' + line);
      phase = 5;
      search(0);
      engine.postMessage('stop');
    } else if (line.startsWith('checkmate ') && phase === 5) {
      phase = 6;
      search(0);
    } else if (line.startsWith('checkmate ') && phase === 6) {
      if (!problems[0][1].includes(line) || ticks < 1)
        throw new Error('unexpected result or blocked event loop: ' + line);
      clearTimeout(timeout);
      clearInterval(ticker);
      engine.terminate();
      console.log('Wasm generic mate engine search, resize and stop passed');
      process.exit(0);
    }
  });
  engine.postMessage('usi');
})().catch(error => {
  console.error(error);
  process.exit(1);
});
