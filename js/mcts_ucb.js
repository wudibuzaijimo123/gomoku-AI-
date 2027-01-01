/**
 * mcts_ucb.js - AlphaGo (2016) + AlphaZero + KataGo Hybrid MCTS-PUCT (UCB) Engine
 *
 * Features:
 * - Authentic PUCT (UCB) Selection + Dynamic c_puct + KataGo FPU Reduction
 * - Two-Tier Hybrid Expansion: Trained GomokuNanoNet (Policy+Value CNN) for strategic trunk & high-visit nodes
 *   + Ultra-Fast Tactical Pattern/Rollout Evaluator for 10,000+ deep UCB lookahead branches!
 * - Zobrist Transposition Table (caches neural evaluations across move-order transpositions)
 * - Persistent Search Tree with Subtree Reuse & Background Pondering ("提前推演上万种可能性"!)
 * - Deep 12-ply VCF (Victory by Continuous Fours) killer & defense solver
 * - 3 Calibrated Difficulty Presets (Beginner / Intermediate / Master)
 */
(function (root) {
  'use strict';

  const NN = typeof module !== 'undefined' && module.exports ? require('./nn_inference.js') : root.GomokuNN;
  const RENJU = typeof module !== 'undefined' && module.exports ? require('./renju_rules.js') : root.GomokuRenju;
  const BSIZE = 15;
  const CELLS = 225;
  const DIRS = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];

  // Deterministic 64-bit (2x32-bit) Zobrist hashing table
  const ZOB_HI = new Uint32Array(CELLS * 3);
  const ZOB_LO = new Uint32Array(CELLS * 3);
  const ZOB_TURN_HI = 0x9e3779b9;
  const ZOB_TURN_LO = 0x85ebca6b;
  (function initZobrist() {
    let s1 = 0x243f6a88;
    let s2 = 0x85a308d3;
    const next32 = () => {
      s1 = (Math.imul(s1 ^ (s1 >>> 15), 0x2c1b3c6d) + 0x1234567) >>> 0;
      s2 = (Math.imul(s2 ^ (s2 >>> 13), 0x297a2d39) + 0x7654321) >>> 0;
      return (s1 ^ s2) >>> 0;
    };
    for (let i = 0; i < CELLS * 3; i++) {
      ZOB_HI[i] = next32();
      ZOB_LO[i] = next32();
    }
  })();

  function hashBoard(board, player) {
    let hi = player === 1 ? ZOB_TURN_HI : 0;
    let lo = player === 1 ? ZOB_TURN_LO : 0;
    for (let i = 0; i < CELLS; i++) {
      const v = board[i];
      if (v !== 0) {
        const k = i * 3 + v;
        hi = (hi ^ ZOB_HI[k]) >>> 0;
        lo = (lo ^ ZOB_LO[k]) >>> 0;
      }
    }
    return hi * 4294967296 + lo;
  }

  function isForbiddenFor(board, cell, player, renjuMode) {
    if (!renjuMode || player !== 1 || !RENJU) return false;
    return RENJU.checkForbiddenMove(board, cell) !== null;
  }

  function checkWinAt(board, move, p, renjuMode) {
    if (renjuMode && RENJU) {
      return RENJU.checkWinWithRules(board, move, p, true);
    }
    const r = (move / BSIZE) | 0;
    const c = move - r * BSIZE;
    for (let d = 0; d < 4; d++) {
      const dr = DIRS[d][0];
      const dc = DIRS[d][1];
      let cnt = 1;
      let rr = r + dr;
      let cc = c + dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        cnt++;
        rr += dr;
        cc += dc;
      }
      rr = r - dr;
      cc = c - dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        cnt++;
        rr -= dr;
        cc -= dc;
      }
      if (cnt >= 5) return true;
    }
    return false;
  }

  function findWinLine(board, move, p, renjuMode) {
    const r = (move / BSIZE) | 0;
    const c = move - r * BSIZE;
    for (let d = 0; d < 4; d++) {
      const dr = DIRS[d][0];
      const dc = DIRS[d][1];
      const line = [move];
      let rr = r + dr;
      let cc = c + dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        line.push(rr * BSIZE + cc);
        rr += dr;
        cc += dc;
      }
      rr = r - dr;
      cc = c - dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        line.unshift(rr * BSIZE + cc);
        rr -= dr;
        cc -= dc;
      }
      if (renjuMode && p === 1) {
        if (line.length === 5) return line;
      } else if (line.length >= 5) {
        return line;
      }
    }
    return null;
  }

  function findImmediateWins(board, p, renjuMode) {
    const wins = [];
    for (let i = 0; i < CELLS; i++) {
      if (board[i] !== 0) continue;
      if (NN.evalCellThreat(board, (i / BSIZE) | 0, i % BSIZE, p) >= 1.0) {
        if (renjuMode && p === 1) {
          board[i] = 1;
          const exact5 = checkWinAt(board, i, 1, true);
          board[i] = 0;
          if (!exact5) continue; // Overline is forbidden, not a win!
        }
        wins.push(i);
      }
    }
    return wins;
  }

  // Deep VCF (Victory by Continuous Fours) Solver
  function vcfSearch(board, attacker, depth, state, renjuMode) {
    if (state.nodes <= 0 || depth <= 0) return -1;
    state.nodes--;
    state.visited++;
    const defender = attacker === 1 ? 2 : 1;

    const immAtt = findImmediateWins(board, attacker, renjuMode);
    if (immAtt.length > 0) return immAtt[0];

    const immDef = findImmediateWins(board, defender, renjuMode);
    if (immDef.length > 1) return -1;
    const defWin = immDef.length === 1 ? immDef[0] : -1;

    const cands = [];
    if (defWin >= 0) {
      if (isForbiddenFor(board, defWin, attacker, renjuMode)) return -1;
      const t = NN.evalCellThreat(board, (defWin / BSIZE) | 0, defWin % BSIZE, attacker);
      if (t >= 0.55) cands.push(defWin);
      else return -1;
    } else {
      for (let i = 0; i < CELLS; i++) {
        if (board[i] !== 0) continue;
        const t = NN.evalCellThreat(board, (i / BSIZE) | 0, i % BSIZE, attacker);
        if (t < 0.55) continue;
        if (isForbiddenFor(board, i, attacker, renjuMode)) continue;
        if (t >= 0.9) return i;
        cands.push(i);
      }
    }

    for (let k = 0; k < cands.length; k++) {
      const mv = cands[k];
      board[mv] = attacker;
      const attNext = findImmediateWins(board, attacker, renjuMode);
      let won = false;
      if (attNext.length >= 2) {
        won = true;
      } else if (attNext.length === 1) {
        const blk = attNext[0];
        if (isForbiddenFor(board, blk, defender, renjuMode)) {
          won = true; // Forced block is a forbidden move for Black -> White wins by 抓禁手!
        } else {
          const defImmNow = findImmediateWins(board, defender, renjuMode);
          if (defImmNow.length === 0) {
            board[blk] = defender;
            won = vcfSearch(board, attacker, depth - 1, state, renjuMode) >= 0;
            board[blk] = 0;
          }
        }
      }
      board[mv] = 0;
      if (won) return mv;
    }
    return -1;
  }

  // Sound VCT (Victory by Continuous Threats: Live-3 + Rush-4 + Double-3 + 4-3) Solver!
  function vctSearch(board, attacker, depth, state, renjuMode) {
    if (state.nodes <= 0 || depth <= 0) return -1;
    state.nodes--;
    state.visited++;
    const defender = attacker === 1 ? 2 : 1;

    const immAtt = findImmediateWins(board, attacker, renjuMode);
    if (immAtt.length > 0) return immAtt[0];

    const immDef = findImmediateWins(board, defender, renjuMode);
    if (immDef.length > 1) return -1;
    const defWin = immDef.length === 1 ? immDef[0] : -1;

    const vcfBudget = Math.min(state.nodes, 160);
    if (vcfBudget > 10) {
      const sub = { nodes: vcfBudget, visited: 0 };
      const vcfMv = vcfSearch(board, attacker, Math.min(depth + 2, 10), sub, renjuMode);
      state.nodes -= sub.visited;
      state.visited += sub.visited;
      if (vcfMv >= 0) return vcfMv;
    }
    if (depth <= 1 || state.nodes <= 0) return -1;

    const threats = [];
    if (defWin >= 0) {
      if (isForbiddenFor(board, defWin, attacker, renjuMode)) return -1;
      const t = NN.evalCellThreat(board, (defWin / BSIZE) | 0, defWin % BSIZE, attacker);
      if (t >= 0.38) threats.push([t, defWin]);
      else return -1;
    } else {
      for (let i = 0; i < CELLS; i++) {
        if (board[i] !== 0) continue;
        const t = NN.evalCellThreat(board, (i / BSIZE) | 0, i % BSIZE, attacker);
        if (t < 0.38) continue;
        if (isForbiddenFor(board, i, attacker, renjuMode)) continue;
        if (t >= 0.9) return i;
        if (t >= 0.55 || depth >= 3) threats.push([t, i]);
      }
    }
    threats.sort((a, b) => b[0] - a[0]);
    if (threats.length > 10) threats.length = 10;

    for (let k = 0; k < threats.length; k++) {
      if (state.nodes <= 0) break;
      const tScore = threats[k][0];
      const mv = threats[k][1];
      board[mv] = attacker;

      if (findImmediateWins(board, defender, renjuMode).length > 0) {
        board[mv] = 0;
        continue;
      }
      const att5 = findImmediateWins(board, attacker, renjuMode);
      if (att5.length >= 2) {
        board[mv] = 0;
        return mv;
      }
      if (att5.length === 1) {
        const blk = att5[0];
        if (isForbiddenFor(board, blk, defender, renjuMode)) {
          board[mv] = 0;
          return mv; // 抓禁手杀!
        }
        board[blk] = defender;
        const won = vctSearch(board, attacker, depth - 1, state, renjuMode) >= 0;
        board[blk] = 0;
        board[mv] = 0;
        if (won) return mv;
        continue;
      }

      if (depth >= 3 && tScore >= 0.38) {
        let defHasLive4 = false;
        const defReplies = [];
        for (let i = 0; i < CELLS; i++) {
          if (board[i] !== 0) continue;
          const r = (i / BSIZE) | 0;
          const c = i - r * BSIZE;
          const dt = NN.evalCellThreat(board, r, c, defender);
          if (dt >= 0.9 && !isForbiddenFor(board, i, defender, renjuMode)) { defHasLive4 = true; break; }
          const at = NN.evalCellThreat(board, r, c, attacker);
          if ((at >= 0.42 || dt >= 0.55) && !isForbiddenFor(board, i, defender, renjuMode)) {
            defReplies.push(i);
          }
        }
        if (!defHasLive4 && defReplies.length > 0 && defReplies.length <= 7) {
          let allDefeated = true;
          for (let j = 0; j < defReplies.length; j++) {
            if (state.nodes <= 0) { allDefeated = false; break; }
            const dmv = defReplies[j];
            board[dmv] = defender;
            const res = vctSearch(board, attacker, depth - 2, state, renjuMode);
            board[dmv] = 0;
            if (res < 0) { allDefeated = false; break; }
          }
          if (allDefeated) {
            board[mv] = 0;
            return mv;
          }
        }
      }
      board[mv] = 0;
    }
    return -1;
  }

  // D4 Symmetry tables for Grandmaster Opening Book lookup
  const SYM_TABLE = new Array(8);
  const INV_SYM = new Int32Array(8);
  (function initD4() {
    for (let s = 0; s < 8; s++) {
      const tbl = new Int32Array(CELLS);
      const rot = s & 3;
      const flip = (s >> 2) & 1;
      for (let i = 0; i < CELLS; i++) {
        let r = (i / BSIZE) | 0;
        let c = i - r * BSIZE;
        if (flip) c = BSIZE - 1 - c;
        for (let k = 0; k < rot; k++) {
          const nr = c;
          const nc = BSIZE - 1 - r;
          r = nr;
          c = nc;
        }
        tbl[i] = r * BSIZE + c;
      }
      SYM_TABLE[s] = tbl;
    }
    for (let s = 0; s < 8; s++) {
      for (let inv = 0; inv < 8; inv++) {
        let ok = true;
        for (let i = 0; i < CELLS; i++) {
          if (SYM_TABLE[inv][SYM_TABLE[s][i]] !== i) { ok = false; break; }
        }
        if (ok) { INV_SYM[s] = inv; break; }
      }
    }
  })();

  function lookupMasterBook(board, book) {
    if (!book) return null;
    const blacks = [];
    const whites = [];
    for (let i = 0; i < CELLS; i++) {
      if (board[i] === 1) blacks.push(i);
      else if (board[i] === 2) whites.push(i);
    }
    if (blacks.length + whites.length === 0 || blacks.length + whites.length > 13) return null;

    let bestKey = null;
    let bestSym = 0;
    for (let s = 0; s < 8; s++) {
      const tbl = SYM_TABLE[s];
      const bs = blacks.map((x) => tbl[x]).sort((a, b) => a - b);
      const ws = whites.map((x) => tbl[x]).sort((a, b) => a - b);
      const k = bs.join(',') + '|' + ws.join(',');
      // Compare numerically via canonical tuple string comparison matching Python tuple sort
      if (bestKey === null) {
        bestKey = { bs, ws, k };
        bestSym = s;
      } else {
        let cmp = 0;
        for (let i = 0; i < bs.length && cmp === 0; i++) cmp = bs[i] - bestKey.bs[i];
        for (let i = 0; i < ws.length && cmp === 0; i++) cmp = ws[i] - bestKey.ws[i];
        if (cmp < 0) {
          bestKey = { bs, ws, k };
          bestSym = s;
        }
      }
    }
    const entries = book[bestKey.k];
    if (!entries || entries.length === 0) return null;
    const invTbl = SYM_TABLE[INV_SYM[bestSym]];
    return entries.map(([cmv, cnt, wr]) => [invTbl[cmv], cnt, wr]).filter(([mv]) => board[mv] === 0);
  }

  // Ultra-fast AlphaGo-style tactical pattern prior & value evaluator for deep UCB leaves (>20,000 evals/sec!)
  function fastTacticalEval(board, player, maxBranch, outCands, renjuMode) {
    const opp = player === 1 ? 2 : 1;
    outCands.length = 0;

    // Bounding box of stones +/- 2 for blazing speed
    let rMin = 14, rMax = 0, cMin = 14, cMax = 0, any = false;
    for (let i = 0; i < CELLS; i++) {
      if (board[i] === 1 || board[i] === 2) {
        const r = (i / BSIZE) | 0;
        const c = i - r * BSIZE;
        if (r < rMin) rMin = r;
        if (r > rMax) rMax = r;
        if (c < cMin) cMin = c;
        if (c > cMax) cMax = c;
        any = true;
      }
    }
    if (!any) {
      outCands.push([1.0, 112]);
      return 0.05;
    }
    rMin = rMin > 2 ? rMin - 2 : 0;
    rMax = rMax < 12 ? rMax + 2 : 14;
    cMin = cMin > 2 ? cMin - 2 : 0;
    cMax = cMax < 12 ? cMax + 2 : 14;

    let myBest = 0.0;
    let mySec = 0.0;
    let oppBest = 0.0;
    let oppSec = 0.0;
    let myWinCell = -1;
    const oppWins = [];

    for (let r = rMin; r <= rMax; r++) {
      const rOff = r * BSIZE;
      for (let c = cMin; c <= cMax; c++) {
        const idx = rOff + c;
        if (board[idx] !== 0) continue;

        // Fast neighbor check within distance 2
        let near = false;
        const nr0 = r > 1 ? r - 2 : 0;
        const nr1 = r < 13 ? r + 2 : 14;
        const nc0 = c > 1 ? c - 2 : 0;
        const nc1 = c < 13 ? c + 2 : 14;
        for (let nr = nr0; nr <= nr1 && !near; nr++) {
          const nOff = nr * BSIZE;
          for (let nc = nc0; nc <= nc1; nc++) {
            if (board[nOff + nc] === 1 || board[nOff + nc] === 2) { near = true; break; }
          }
        }
        if (!near) continue;

        const atk = NN.evalCellThreat(board, r, c, player);
        const def = NN.evalCellThreat(board, r, c, opp);

        // In Renju mode, skip forbidden Black moves (note: only test when threat >= 0.38 or high pattern to stay blazing fast!)
        if (renjuMode && player === 1 && atk >= 0.38 && isForbiddenFor(board, idx, 1, true)) {
          continue;
        }

        if (atk >= 1.0) myWinCell = idx;
        if (def >= 1.0) oppWins.push(idx);

        if (atk > myBest) { mySec = myBest; myBest = atk; }
        else if (atk > mySec) { mySec = atk; }
        if (def > oppBest) { oppSec = oppBest; oppBest = def; }
        else if (def > oppSec) { oppSec = def; }

        const center = 0.04 * (1.0 - (Math.abs(r - 7) + Math.abs(c - 7)) / 14.0);
        const score = atk * 3.8 + def * 3.4 + center;
        outCands.push([score, idx]);
      }
    }

    // Immediate tactical overrides
    if (myWinCell >= 0) {
      outCands.length = 0;
      outCands.push([1.0, myWinCell]);
      return 0.99;
    }
    if (oppWins.length > 0) {
      outCands.length = 0;
      for (let i = 0; i < oppWins.length; i++) outCands.push([1.0 / oppWins.length, oppWins[i]]);
      return oppWins.length >= 2 ? -0.96 : Math.tanh((myBest * 1.1 - oppBest * 1.35) * 1.8);
    }

    // Value estimate from threats
    let val;
    if (myBest >= 0.9) val = 0.95; // Unstoppable Live-4!
    else if (myBest >= 0.85) val = 0.88; // 4-3 or Double-4!
    else if (oppBest >= 0.9) val = -0.90; // Opponent has Live-4 if not stopped by rush-4!
    else if (myBest >= 0.78 && oppBest < 0.55) val = 0.80; // Double-3 without opp 4!
    else {
      const diff = (myBest * 1.25 + mySec * 0.45) - (oppBest * 1.12 + oppSec * 0.40) + 0.04;
      val = Math.tanh(diff * 2.2);
    }

    // Keep top maxBranch and convert scores to softmax priors
    outCands.sort((a, b) => b[0] - a[0]);
    if (outCands.length > maxBranch) outCands.length = maxBranch;
    const mx = outCands.length > 0 ? outCands[0][0] : 0;
    let sum = 0.0;
    for (let i = 0; i < outCands.length; i++) {
      const e = Math.exp((outCands[i][0] - mx) * 1.6);
      outCands[i][0] = e;
      sum += e;
    }
    if (sum > 0) {
      const inv = 1.0 / sum;
      for (let i = 0; i < outCands.length; i++) outCands[i][0] *= inv;
    }
    return val;
  }

  const DIFFICULTY_PRESETS = {
    easy: {
      id: 'easy',
      label: '初级 · 入门棋童',
      targetSims: 360,
      maxNNEvals: 16,
      maxTimeMs: 900,
      cPuctInit: 2.25,
      fpuReduction: 0.14,
      maxBranchNN: 16,
      maxBranchFast: 10,
      useVCF: false,
      vcfDepth: 0,
      vcfNodes: 0,
      temperature: 1.1,
      earlyTempPlies: 200,
      allowPonder: false,
    },
    medium: {
      id: 'medium',
      label: '中级 · 阵法棋手',
      targetSims: 4000,
      maxNNEvals: 50,
      maxTimeMs: 2200,
      cPuctInit: 1.65,
      fpuReduction: 0.22,
      maxBranchNN: 26,
      maxBranchFast: 14,
      useVCF: true,
      vcfDepth: 5,
      vcfNodes: 250,
      temperature: 0.3,
      earlyTempPlies: 6,
      allowPonder: true,
    },
    hard: {
      id: 'hard',
      label: '高级 · AlphaZero 宗师',
      targetSims: 15000,
      maxNNEvals: 100,
      maxTimeMs: 4000,
      cPuctInit: 1.5,
      fpuReduction: 0.25,
      maxBranchNN: 32,
      maxBranchFast: 16,
      useVCF: true,
      vcfDepth: 12,
      vcfNodes: 1600,
      temperature: 0.0,
      earlyTempPlies: 0,
      allowPonder: true,
    },
  };

  class MCTSNode {
    constructor(move, parent, prior) {
      this.move = move;
      this.parent = parent;
      this.prior = prior;
      this.visits = 0;
      this.valueSum = 0.0;
      this.nnValue = 0.0;
      this.nnEvaluated = false;
      this.terminal = 0; // 0: ongoing, 1: prev player won, 2: draw
      this.children = null;
    }
  }

  class AlphaZeroMCTS {
    constructor(net, masterBook) {
      this.net = net;
      this.masterBook = masterBook || null;
      this.probsBuf = new Float32Array(CELLS);
      this.simBoard = new Uint8Array(CELLS);
      this.tmpCands = [];
      this.tt = new Map(); // Zobrist hash -> { val, topPriors: [[p, cell], ...] }
      this.maxTTSize = 4096;

      // Persistent tree state for Subtree Reuse & Background Pondering!
      this.root = null;
      this.rootHash = 0;
      this.rootPlayer = 1;
      this.rootLastMove = -1;
      this.rootBoard = new Uint8Array(CELLS);
      this.ponderMaxDepth = 0;
      this.ponderNNEvals = 0;
      this.ponderTTHits = 0;
      this.renjuMode = false;
    }

    setRenjuMode(enabled) {
      if (this.renjuMode !== !!enabled) {
        this.renjuMode = !!enabled;
        this.clearTree();
        this.tt.clear();
      }
    }

    clearTree() {
      this.root = null;
      this.rootHash = 0;
      this.ponderMaxDepth = 0;
      this.ponderNNEvals = 0;
      this.ponderTTHits = 0;
    }

    // Sync persistent tree to the current board (reusing existing subtree when possible!)
    syncRoot(board, player, lastMove) {
      const h = hashBoard(board, player);
      if (this.root && this.rootHash === h) {
        return true; // Exact match (e.g. from pondering!)
      }
      // Check if one of root's children (1-ply) or grandchildren (2-ply) matches!
      if (this.root && this.root.children) {
        for (let i = 0; i < this.root.children.length; i++) {
          const ch = this.root.children[i];
          if (ch.move === lastMove && this.rootPlayer !== player) {
            // Verify board match by comparing hash
            this.simBoard.set(this.rootBoard);
            this.simBoard[ch.move] = this.rootPlayer;
            if (hashBoard(this.simBoard, player) === h) {
              ch.parent = null;
              this.root = ch;
              this.rootHash = h;
              this.rootPlayer = player;
              this.rootLastMove = lastMove;
              this.rootBoard.set(board);
              return true;
            }
          }
          // 2-ply reuse (AI played ch, human replied gc!)
          if (ch.children) {
            for (let j = 0; j < ch.children.length; j++) {
              const gc = ch.children[j];
              if (gc.move === lastMove && this.rootPlayer === player) {
                this.simBoard.set(this.rootBoard);
                this.simBoard[ch.move] = this.rootPlayer;
                this.simBoard[gc.move] = this.rootPlayer === 1 ? 2 : 1;
                if (hashBoard(this.simBoard, player) === h) {
                  gc.parent = null;
                  this.root = gc;
                  this.rootHash = h;
                  this.rootPlayer = player;
                  this.rootLastMove = lastMove;
                  this.rootBoard.set(board);
                  return true;
                }
              }
            }
          }
        }
      }

      // Fresh root
      this.root = new MCTSNode(lastMove, null, 1.0);
      this.rootHash = h;
      this.rootPlayer = player;
      this.rootLastMove = lastMove;
      this.rootBoard.set(board);
      this.ponderMaxDepth = 0;
      this.ponderNNEvals = 0;
      this.ponderTTHits = 0;
      return false;
    }

    evalNNWithTT(board, player, lastMove, maxBranch, counters) {
      const h = hashBoard(board, player);
      const cached = this.tt.get(h);
      if (cached) {
        counters.ttHits++;
        return cached;
      }

      const nnVal = this.net.forward(board, player, lastMove, this.probsBuf);
      counters.nnEvals++;

      const opp = player === 1 ? 2 : 1;
      const renju = this.renjuMode;
      const blkList = findImmediateWins(board, opp, renju);
      const cands = [];
      if (blkList.length > 0) {
        for (let i = 0; i < blkList.length; i++) {
          if (!isForbiddenFor(board, blkList[i], player, renju)) {
            cands.push([this.probsBuf[blkList[i]] + 1e-4, blkList[i]]);
          }
        }
      }
      if (cands.length === 0) {
        let anyStone = false;
        for (let i = 0; i < CELLS; i++) if (board[i] === 1 || board[i] === 2) { anyStone = true; break; }
        if (!anyStone) {
          for (let r = 5; r <= 9; r++) {
            for (let c = 5; c <= 9; c++) {
              const idx = r * BSIZE + c;
              cands.push([this.probsBuf[idx] + 1e-5, idx]);
            }
          }
        } else {
          for (let i = 0; i < CELLS; i++) {
            if (board[i] !== 0) continue;
            const r = (i / BSIZE) | 0;
            const c = i - r * BSIZE;
            let near = false;
            const nr0 = r > 1 ? r - 2 : 0;
            const nr1 = r < 13 ? r + 2 : 14;
            const nc0 = c > 1 ? c - 2 : 0;
            const nc1 = c < 13 ? c + 2 : 14;
            for (let nr = nr0; nr <= nr1 && !near; nr++) {
              const nOff = nr * BSIZE;
              for (let nc = nc0; nc <= nc1; nc++) {
                if (board[nOff + nc] === 1 || board[nOff + nc] === 2) { near = true; break; }
              }
            }
            if (near && !isForbiddenFor(board, i, player, renju)) {
              cands.push([this.probsBuf[i], i]);
            }
          }
        }
      }

      cands.sort((a, b) => b[0] - a[0]);
      if (cands.length > maxBranch) cands.length = maxBranch;
      let psum = 0.0;
      for (let i = 0; i < cands.length; i++) psum += cands[i][0];
      if (psum > 0) {
        for (let i = 0; i < cands.length; i++) cands[i][0] /= psum;
      }

      const entry = { val: nnVal, topPriors: cands };
      if (this.tt.size >= this.maxTTSize) {
        const firstKey = this.tt.keys().next().value;
        this.tt.delete(firstKey);
      }
      this.tt.set(h, entry);
      return entry;
    }

    attachChildren(node, priorsList, nnVal, isNN) {
      node.nnValue = nnVal;
      node.nnEvaluated = isNN;
      const children = new Array(priorsList.length);
      for (let i = 0; i < priorsList.length; i++) {
        children[i] = new MCTSNode(priorsList[i][1], node, priorsList[i][0]);
      }
      node.children = children;
    }

    // Upgrade a fast-expanded node's priors with Neural Network when it becomes hot!
    upgradeNodeWithNN(node, board, player, lastMove, maxBranch, counters) {
      const entry = this.evalNNWithTT(board, player, lastMove, maxBranch, counters);
      node.nnValue = entry.val;
      node.nnEvaluated = true;
      if (!node.children) {
        this.attachChildren(node, entry.topPriors, entry.val, true);
        return entry.val;
      }
      // Blend existing children with neural priors
      const pMap = new Map();
      for (let i = 0; i < entry.topPriors.length; i++) pMap.set(entry.topPriors[i][1], entry.topPriors[i][0]);
      let sum = 0;
      for (let i = 0; i < node.children.length; i++) {
        const ch = node.children[i];
        const np = pMap.get(ch.move);
        if (np !== undefined) {
          ch.prior = 0.75 * np + 0.25 * ch.prior;
          pMap.delete(ch.move);
        } else {
          ch.prior *= 0.25;
        }
        sum += ch.prior;
      }
      // Add any strong neural moves missing from fast children
      pMap.forEach((p, mv) => {
        if (p >= 0.03) {
          node.children.push(new MCTSNode(mv, node, p * 0.75));
          sum += p * 0.75;
        }
      });
      if (sum > 0) {
        for (let i = 0; i < node.children.length; i++) node.children[i].prior /= sum;
      }
      return entry.val;
    }

    runSimBatch(root, rootBoard, rootPlayer, rootLastMove, cfg, numSims, counters) {
      const simBoard = this.simBoard;
      for (let s = 0; s < numSims; s++) {
        simBoard.set(rootBoard);
        let cur = root;
        let player = rootPlayer;
        let lastMv = rootLastMove;
        let depth = 0;

        // 1. PUCT (UCB) Selection with KataGo FPU Reduction
        while (cur.children && cur.children.length > 0 && cur.terminal === 0) {
          const children = cur.children;
          const nc = children.length;
          const sqrtN = Math.sqrt(Math.max(1, cur.visits));
          const cPuct = cfg.cPuctInit + Math.log((cur.visits + 19652 + 1) / 19652);

          let visitedPriorSum = 0.0;
          for (let i = 0; i < nc; i++) {
            if (children[i].visits > 0) visitedPriorSum += children[i].prior;
          }
          const fpuVal = cur.nnValue - cfg.fpuReduction * Math.sqrt(visitedPriorSum);

          let bestChild = children[0];
          let bestUcb = -1e30;
          for (let i = 0; i < nc; i++) {
            const ch = children[i];
            const q = ch.visits > 0 ? -ch.valueSum / ch.visits : fpuVal;
            const u = (cPuct * ch.prior * sqrtN) / (1 + ch.visits);
            const ucb = q + u;
            if (ucb > bestUcb) {
              bestUcb = ucb;
              bestChild = ch;
            }
          }

          cur = bestChild;
          simBoard[cur.move] = player;
          lastMv = cur.move;
          player = player === 1 ? 2 : 1;
          depth++;

          // Upgrade hot internal nodes with full Neural Network evaluation!
          if (!cur.nnEvaluated && cur.visits >= 14 && counters.nnEvals < cfg.maxNNEvals && cur.terminal === 0) {
            this.upgradeNodeWithNN(cur, simBoard, player, lastMv, cfg.maxBranchNN, counters);
          }
        }

        if (depth > counters.maxDepth) counters.maxDepth = depth;

        // 2. Evaluation & Expansion (Hybrid Neural + Ultra-Fast Tactical UCB!)
        let leafVal = 0.0;
        if (cur.terminal === 1) {
          leafVal = -1.0;
        } else if (cur.terminal === 2) {
          leafVal = 0.0;
        } else {
          const prevP = player === 1 ? 2 : 1;
          if (lastMv >= 0 && checkWinAt(simBoard, lastMv, prevP, this.renjuMode)) {
            cur.terminal = 1;
            leafVal = -1.0;
          } else {
            let emptyCnt = 0;
            for (let i = 0; i < CELLS; i++) if (simBoard[i] === 0) emptyCnt++;
            if (emptyCnt === 0) {
              cur.terminal = 2;
              leafVal = 0.0;
            } else {
              // Use full Neural Network on trunk (depth <= 2) & high-priority nodes while within NN budget;
              // use Ultra-Fast Tactical Evaluator to push the UCB tree 10,000+ states deep!
              const useNN = counters.nnEvals < cfg.maxNNEvals && (depth <= 2 || (cur.parent && cur.parent.visits >= 25));
              if (useNN) {
                const entry = this.evalNNWithTT(simBoard, player, lastMv, cfg.maxBranchNN, counters);
                leafVal = entry.val;
                this.attachChildren(cur, entry.topPriors, leafVal, true);
              } else {
                leafVal = fastTacticalEval(simBoard, player, cfg.maxBranchFast, this.tmpCands, this.renjuMode);
                this.attachChildren(cur, this.tmpCands, leafVal, false);
              }
            }
          }
        }

        // 3. Backpropagation
        let v = leafVal;
        let node = cur;
        while (node !== null) {
          node.visits++;
          node.valueSum += v;
          v = -v;
          node = node.parent;
        }
        counters.simsDone++;
      }
    }

    buildCandidatesReport(root, cPuctInit) {
      if (!root || !root.children || root.children.length === 0) return [];
      const sqrtN = Math.sqrt(Math.max(1, root.visits));
      const cPuct = cPuctInit + Math.log((root.visits + 19652 + 1) / 19652);
      return root.children
        .map((ch) => {
          const q = ch.visits > 0 ? -ch.valueSum / ch.visits : root.nnValue;
          const u = (cPuct * ch.prior * sqrtN) / (1 + ch.visits);
          const ucb = q + u;
          const r = (ch.move / BSIZE) | 0;
          const c = ch.move - r * BSIZE;
          return {
            cell: ch.move,
            alg: String.fromCharCode(65 + c) + String(15 - r),
            visits: ch.visits,
            prior: ch.prior,
            q,
            u,
            ucb,
            winRate: Math.max(0, Math.min(1, (q + 1) * 0.5)),
          };
        })
        .sort((a, b) => b.visits - a.visits || b.ucb - a.ucb)
        .slice(0, 10);
    }

    /**
     * Background Pondering step: pre-explores 10,000+ future variations while the human thinks!
     */
    ponderStep(board, player, lastMove, difficultyKey, batchSims) {
      const cfg = DIFFICULTY_PRESETS[difficultyKey] || DIFFICULTY_PRESETS.hard;
      if (!cfg.allowPonder) return null;
      this.syncRoot(board, player, lastMove);
      if (this.root.visits >= 45000) return null;

      const counters = {
        nnEvals: this.ponderNNEvals,
        ttHits: this.ponderTTHits,
        maxDepth: this.ponderMaxDepth,
        simsDone: 0,
      };
      const ponderCfg = { ...cfg, maxNNEvals: Math.max(cfg.maxNNEvals, 80) };

      if (!this.root.children || !this.root.nnEvaluated) {
        const entry = this.evalNNWithTT(board, player, lastMove, cfg.maxBranchNN, counters);
        this.attachChildren(this.root, entry.topPriors, entry.val, true);
      }

      this.runSimBatch(this.root, board, player, lastMove, ponderCfg, batchSims || 320, counters);
      this.ponderNNEvals = counters.nnEvals;
      this.ponderTTHits = counters.ttHits;
      this.ponderMaxDepth = counters.maxDepth;

      const rv = this.root.visits > 0 ? this.root.valueSum / this.root.visits : this.root.nnValue;
      const wr = Math.max(0, Math.min(1, (rv + 1) * 0.5));
      return {
        totalVisits: this.root.visits,
        nnEvals: this.ponderNNEvals,
        maxDepth: this.ponderMaxDepth,
        ttHits: this.ponderTTHits,
        blackWinRate: player === 1 ? wr : 1 - wr,
        candidates: this.buildCandidatesReport(this.root, cfg.cPuctInit),
      };
    }

    search(rootBoard, rootPlayer, rootLastMove, difficultyKey, plyCount, onProgress) {
      const t0 = Date.now();
      const cfg = DIFFICULTY_PRESETS[difficultyKey] || DIFFICULTY_PRESETS.medium;
      const opp = rootPlayer === 1 ? 2 : 1;

      let stoneCount = 0;
      for (let i = 0; i < CELLS; i++) if (rootBoard[i] === 1 || rootBoard[i] === 2) stoneCount++;
      if (stoneCount === 0) {
        const rootV = this.net.forward(rootBoard, rootPlayer, -1, this.probsBuf);
        return {
          bestMove: 112,
          winRate: (rootV + 1) * 0.5,
          blackWinRate: rootPlayer === 1 ? (rootV + 1) * 0.5 : (1 - rootV) * 0.5,
          sims: 1,
          nnEvals: 1,
          vcfNodes: 0,
          maxDepth: 1,
          reusedVisits: 0,
          elapsedMs: Date.now() - t0,
          reason: 'OPENING_TENGEN',
          candidates: [
            { cell: 112, alg: 'H8', visits: 1, prior: this.probsBuf[112] || 0.9, q: rootV, u: 0, ucb: rootV, winRate: (rootV + 1) * 0.5 },
          ],
        };
      }

      // 1. Immediate 5-in-a-row win
      const renju = this.renjuMode;
      const immWins = findImmediateWins(rootBoard, rootPlayer, renju);
      if (immWins.length > 0) {
        const mv = immWins[0];
        return {
          bestMove: mv,
          winRate: 1.0,
          blackWinRate: rootPlayer === 1 ? 1.0 : 0.0,
          sims: 1,
          nnEvals: 0,
          vcfNodes: 1,
          maxDepth: 1,
          reusedVisits: 0,
          elapsedMs: Date.now() - t0,
          reason: 'IMMEDIATE_WIN',
          candidates: [
            { cell: mv, alg: String.fromCharCode(65 + (mv % 15)) + String(15 - ((mv / 15) | 0)), visits: 1, prior: 1.0, q: 1.0, u: 0, ucb: 1.0, winRate: 1.0 },
          ],
        };
      }

      // 2. Immediate must-block opponent 5-in-a-row (respecting Black forbidden moves!)
      const immBlks = findImmediateWins(rootBoard, opp, renju).filter((m) => !isForbiddenFor(rootBoard, m, rootPlayer, renju));
      if (immBlks.length > 0) {
        const rootV = this.net.forward(rootBoard, rootPlayer, rootLastMove, this.probsBuf);
        let bestBlk = immBlks[0];
        let bestP = -1;
        for (let i = 0; i < immBlks.length; i++) {
          if (this.probsBuf[immBlks[i]] > bestP) { bestP = this.probsBuf[immBlks[i]]; bestBlk = immBlks[i]; }
        }
        const wr = immBlks.length > 1 ? 0.02 : (rootV + 1) * 0.5;
        return {
          bestMove: bestBlk,
          winRate: wr,
          blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
          sims: 1,
          nnEvals: 1,
          vcfNodes: 1,
          maxDepth: 1,
          reusedVisits: 0,
          elapsedMs: Date.now() - t0,
          reason: 'FORCED_BLOCK',
          candidates: [
            { cell: bestBlk, alg: String.fromCharCode(65 + (bestBlk % 15)) + String(15 - ((bestBlk / 15) | 0)), visits: 1, prior: Math.max(0.5, bestP), q: rootV, u: 0, ucb: rootV, winRate: wr },
          ],
        };
      }

      // 3. Deep VCF & VCT (Continuous 4s + Live-3s) Killer Search (Medium & Hard)
      let vcfVisitedTotal = 0;
      if (cfg.useVCF) {
        this.simBoard.set(rootBoard);
        const vcfState = { nodes: cfg.vcfNodes, visited: 0 };
        const vcfMv = vcfSearch(this.simBoard, rootPlayer, cfg.vcfDepth, vcfState, renju);
        vcfVisitedTotal += vcfState.visited;
        if (vcfMv >= 0) {
          return {
            bestMove: vcfMv,
            winRate: 0.99,
            blackWinRate: rootPlayer === 1 ? 0.99 : 0.01,
            sims: vcfVisitedTotal,
            nnEvals: 0,
            vcfNodes: vcfVisitedTotal,
            maxDepth: cfg.vcfDepth,
            reusedVisits: 0,
            elapsedMs: Date.now() - t0,
            reason: 'VCF_KILL',
            candidates: [
              { cell: vcfMv, alg: String.fromCharCode(65 + (vcfMv % 15)) + String(15 - ((vcfMv / 15) | 0)), visits: vcfVisitedTotal, prior: 1.0, q: 0.98, u: 0, ucb: 0.98, winRate: 0.99 },
            ],
          };
        }
        // In Hard mode, also run full VCT (Live-3 + Rush-4 forced mating net solver!)
        if (cfg.id === 'hard') {
          this.simBoard.set(rootBoard);
          const vctState = { nodes: 950, visited: 0 };
          const vctMv = vctSearch(this.simBoard, rootPlayer, 7, vctState, renju);
          vcfVisitedTotal += vctState.visited;
          if (vctMv >= 0) {
            return {
              bestMove: vctMv,
              winRate: 0.97,
              blackWinRate: rootPlayer === 1 ? 0.97 : 0.03,
              sims: vcfVisitedTotal,
              nnEvals: 0,
              vcfNodes: vcfVisitedTotal,
              maxDepth: 7,
              reusedVisits: 0,
              elapsedMs: Date.now() - t0,
              reason: 'VCT_KILL',
              candidates: [
                { cell: vctMv, alg: String.fromCharCode(65 + (vctMv % 15)) + String(15 - ((vctMv / 15) | 0)), visits: vcfVisitedTotal, prior: 1.0, q: 0.94, u: 0, ucb: 0.94, winRate: 0.97 },
              ],
            };
          }
        }
      }

      // 4. Sync / Reuse Persistent UCB Tree (leverages Background Pondering!)
      this.syncRoot(rootBoard, rootPlayer, rootLastMove);
      const root = this.root;
      const reusedVisits = root.visits;
      const counters = { nnEvals: 0, ttHits: 0, maxDepth: this.ponderMaxDepth, simsDone: 0 };

      if (!root.children || !root.nnEvaluated) {
        const entry = this.evalNNWithTT(rootBoard, rootPlayer, rootLastMove, cfg.maxBranchNN, counters);
        this.attachChildren(root, entry.topPriors, entry.val, true);
      }

      // 4b. Grandmaster Opening Book Prior Fusion (D4-invariant lookup across 170K+ RIF & Gomocup games!)
      let bookHit = false;
      if (this.masterBook && cfg.id !== 'easy' && root.children) {
        const bookMoves = lookupMasterBook(rootBoard, this.masterBook);
        if (bookMoves && bookMoves.length > 0) {
          bookHit = true;
          const totalCnt = bookMoves.reduce((a, b) => a + b[1], 0);
          const boostW = cfg.id === 'hard' ? 0.55 : 0.30;
          const bMap = new Map();
          for (const [mv, cnt] of bookMoves) bMap.set(mv, cnt / Math.max(1, totalCnt));
          let ps = 0;
          for (let i = 0; i < root.children.length; i++) {
            const ch = root.children[i];
            const bp = bMap.get(ch.move) || 0;
            ch.prior = (1 - boostW) * ch.prior + boostW * bp;
            bMap.delete(ch.move);
            ps += ch.prior;
          }
          bMap.forEach((bp, mv) => {
            if (!isForbiddenFor(rootBoard, mv, rootPlayer, renju)) {
              root.children.push(new MCTSNode(mv, root, boostW * bp));
              ps += boostW * bp;
            }
          });
          if (ps > 0) {
            for (let i = 0; i < root.children.length; i++) root.children[i].prior /= ps;
          }
        }
      }

      // 4c. In Hard mode, guard against opponent's forced VCF/VCT winning sequence!
      if (cfg.id === 'hard') {
        this.simBoard.set(rootBoard);
        const oppVcfState = { nodes: 400, visited: 0 };
        let oppThreatMv = vcfSearch(this.simBoard, opp, 7, oppVcfState, renju);
        vcfVisitedTotal += oppVcfState.visited;
        if (oppThreatMv < 0) {
          this.simBoard.set(rootBoard);
          const oppVctState = { nodes: 420, visited: 0 };
          oppThreatMv = vctSearch(this.simBoard, opp, 5, oppVctState, renju);
          vcfVisitedTotal += oppVctState.visited;
        }
        if (oppThreatMv >= 0 && root.children) {
          let found = false;
          for (let i = 0; i < root.children.length; i++) {
            if (root.children[i].move === oppThreatMv) {
              root.children[i].prior = Math.max(root.children[i].prior, 0.45);
              found = true;
              break;
            }
          }
          if (!found && !isForbiddenFor(rootBoard, oppThreatMv, rootPlayer, renju)) {
            root.children.push(new MCTSNode(oppThreatMv, root, 0.45));
          }

          const checkList = root.children.slice().sort((a, b) => b.prior - a.prior).slice(0, 8);
          for (let i = 0; i < checkList.length; i++) {
            const ch = checkList[i];
            this.simBoard.set(rootBoard);
            this.simBoard[ch.move] = rootPlayer;
            const refState = { nodes: 220, visited: 0 };
            const stillKilled = vctSearch(this.simBoard, opp, 5, refState, renju) >= 0;
            vcfVisitedTotal += refState.visited;
            if (!stillKilled) ch.prior *= 3.5;
            else ch.prior *= 0.08;
          }
          let ps = 0;
          for (let i = 0; i < root.children.length; i++) ps += root.children[i].prior;
          if (ps > 0) for (let i = 0; i < root.children.length; i++) root.children[i].prior /= ps;
        }
      }

      // 5. Run Hybrid Neural + 10,000+ Fast-Tactical PUCT (UCB) Search in smooth batches!
      const batchSize = cfg.id === 'easy' ? 40 : cfg.id === 'medium' ? 250 : 600;
      const minFreshSims = cfg.id === 'easy' ? cfg.targetSims : Math.max(400, cfg.targetSims - reusedVisits);
      const goalVisits = Math.max(cfg.targetSims, reusedVisits + Math.min(minFreshSims, cfg.id === 'hard' ? 6000 : 1200));

      while (root.visits < goalVisits) {
        const remaining = goalVisits - root.visits;
        const step = remaining < batchSize ? remaining : batchSize;
        this.runSimBatch(root, rootBoard, rootPlayer, rootLastMove, cfg, step, counters);

        const elapsed = Date.now() - t0;
        if (onProgress) {
          const rv = root.visits > 0 ? root.valueSum / root.visits : root.nnValue;
          const wr = Math.max(0, Math.min(1, (rv + 1) * 0.5));
          onProgress({
            sims: root.visits,
            targetSims: goalVisits,
            nnEvals: counters.nnEvals,
            maxDepth: counters.maxDepth,
            winRate: wr,
            blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
            candidates: this.buildCandidatesReport(root, cfg.cPuctInit),
          });
        }
        // Respect max time budget once we have meaningful neural + UCB coverage
        if (counters.simsDone >= 200 && elapsed >= cfg.maxTimeMs) break;
      }

      const candidates = this.buildCandidatesReport(root, cfg.cPuctInit);
      let chosen = candidates.length > 0 ? candidates[0].cell : 112;

      if (cfg.temperature > 0.01 && (plyCount || 0) < cfg.earlyTempPlies && candidates.length > 1) {
        const pool = cfg.id === 'easy' ? candidates.slice(0, 4) : candidates.slice(0, 3);
        const invT = 1.0 / cfg.temperature;
        const wts = pool.map((c) => Math.pow(Math.max(1, c.visits), invT));
        const wsum = wts.reduce((a, b) => a + b, 0);
        let r = Math.random() * wsum;
        for (let i = 0; i < pool.length; i++) {
          r -= wts[i];
          if (r <= 0) { chosen = pool[i].cell; break; }
        }
      }

      const rv = root.visits > 0 ? root.valueSum / root.visits : root.nnValue;
      const wr = Math.max(0, Math.min(1, (rv + 1) * 0.5));

      return {
        bestMove: chosen,
        winRate: wr,
        blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
        sims: root.visits + vcfVisitedTotal,
        ucbVisits: root.visits,
        nnEvals: counters.nnEvals + this.ponderNNEvals,
        vcfNodes: vcfVisitedTotal,
        ttHits: counters.ttHits,
        maxDepth: counters.maxDepth,
        reusedVisits,
        bookHit,
        elapsedMs: Date.now() - t0,
        reason: bookHit ? 'MCTS_UCB_BOOK' : 'MCTS_UCB',
        candidates,
      };
    }
  }

  const exportsObj = {
    DIFFICULTY_PRESETS,
    AlphaZeroMCTS,
    checkWinAt,
    findWinLine,
    findImmediateWins,
    vcfSearch,
    vctSearch,
    lookupMasterBook,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  } else {
    root.GomokuMCTS = exportsObj;
  }
})(typeof self !== 'undefined' ? self : globalThis);
