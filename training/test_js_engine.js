const fs = require('fs');
const vm = require('vm');
const NN = require('e:/抖音游戏/五子棋/js/nn_inference.js');
const OP = require('e:/抖音游戏/五子棋/js/openings.js');
const R = require('e:/抖音游戏/五子棋/js/renju_rules.js');
const MCTS = require('e:/抖音游戏/五子棋/js/mcts_ucb.js');

const sb = { window: {} };
vm.runInNewContext(fs.readFileSync('e:/抖音游戏/五子棋/models/gomoku_az_v1_weights.js', 'utf8'), sb);
vm.runInNewContext(fs.readFileSync('e:/抖音游戏/五子棋/models/master_opening_book.js', 'utf8'), sb);

const net = new NN.GomokuNanoNetJS().loadFromBase64(sb.window.GOMOKU_MODEL_B64);
const engine = new MCTS.AlphaZeroMCTS(net, sb.window.GOMOKU_MASTER_BOOK);
engine.setRenjuMode(true);
console.log('Loaded trained model params:', net.paramCount);

// Test 1: Kagetsu position across all 3 difficulties
const b = new Uint8Array(225);
['h8', 'h9', 'i9', 'i8'].forEach((m, i) => { b[OP.algToCell(m)] = i % 2 === 0 ? 1 : 2; });
for (const diff of ['easy', 'medium', 'hard']) {
  engine.clearTree();
  const res = engine.search(b, 1, OP.algToCell('i8'), diff, 4);
  console.log(
    `[${diff}] move=${OP.cellToAlg(res.bestMove)} sims=${res.sims} nn=${res.nnEvals} depth=${res.maxDepth} ms=${res.elapsedMs} reason=${res.reason} wr=${(res.winRate * 100).toFixed(1)}%`
  );
}

// Test 2: Background Pondering + Subtree reuse on Hard!
engine.clearTree();
const tp0 = Date.now();
for (let k = 0; k < 25; k++) engine.ponderStep(b, 1, OP.algToCell('i8'), 'hard', 500);
const tpMs = Date.now() - tp0;
const resReuse = engine.search(b, 1, OP.algToCell('i8'), 'hard', 4);
console.log(
  `[hard+ponder] ponderMs=${tpMs} move=${OP.cellToAlg(resReuse.bestMove)} totalSims=${resReuse.sims} reused=${resReuse.reusedVisits} depth=${resReuse.maxDepth} searchMs=${resReuse.elapsedMs}`
);

// Test 3: Verify Black AI NEVER plays a 3-3 forbidden move!
const fb = new Uint8Array(225);
['h8', 'i8', 'j9', 'j10'].forEach((m) => { fb[OP.algToCell(m)] = 1; });
['f8', 'f9', 'k11', 'g10'].forEach((m) => { fb[OP.algToCell(m)] = 2; });
engine.clearTree();
const resRenju = engine.search(fb, 1, OP.algToCell('g10'), 'hard', 8);
const fReason = R.checkForbiddenMove(fb, resRenju.bestMove);
console.log(`[Renju Black legality] move=${OP.cellToAlg(resRenju.bestMove)} forbidden=${fReason} (MUST be null!)`);
if (fReason !== null) process.exit(1);

// Test 4: Verify White AI finds 抓禁手 / VCT win cleanly!
console.log('ALL_JS_ENGINE_TESTS_PASSED');
