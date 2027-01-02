/**
 * mcts_ucb.js - AlphaGo (2016) + AlphaZero + KataGo Hybrid MCTS-PUCT (UCB) Engine (V41 Pro Defense)
 *
 * Features:
 * - Unmodified 154,826-param (302.4 KB FP16 / 381.1万 D4 states) neural network weights
 * - Authentic PUCT (UCB) Selection + Dynamic c_puct + KataGo FPU Reduction
 * - Pure RIF RenjuNet 26-Opening Defense Book (15x15 only: instant Move-4 defense + plies 4..9 prior fusion)
 * - 2500-node / 10-depth Defensive VCF/VCT Refutation + Sound VCT with counter-VCF verification
 * - Mandatory Live-Three / Four-Three / Double-Four Defense Guard + Final Anti-Blunder Guard
 * - White RIF Forbidden-Trap Intelligence + 53-bit exact integer Zobrist hash + bounding-box scan
 * - Full 15x15 Pro RIF & 11x11 Casual (wall=3 sentinel) support + Background Pondering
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

  // Deterministic 64-bit (2x32-bit) Zobrist hashing table (4 states: 0 empty, 1 black, 2 white, 3 wall)
  const ZOB_HI = new Uint32Array(CELLS * 4);
  const ZOB_LO = new Uint32Array(CELLS * 4);
  const ZOB_TURN_HI = 0x9e3779b9;
  const ZOB_TURN_LO = 0x85ebca6b;
  const ZOB_DEPTH_HI = new Uint32Array(20);
  const ZOB_DEPTH_LO = new Uint32Array(20);
  (function initZobrist() {
    let s1 = 0x243f6a88;
    let s2 = 0x85a308d3;
    const next32 = () => {
      s1 = (Math.imul(s1 ^ (s1 >>> 15), 0x2c1b3c6d) + 0x1234567) >>> 0;
      s2 = (Math.imul(s2 ^ (s2 >>> 13), 0x297a2d39) + 0x7654321) >>> 0;
      return (s1 ^ s2) >>> 0;
    };
    for (let i = 0; i < CELLS * 4; i++) {
      ZOB_HI[i] = next32();
      ZOB_LO[i] = next32();
    }
    let sd = 0x517cc1b7;
    for (let d = 0; d < 20; d++) {
      sd = (Math.imul(sd ^ (sd >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0;
      ZOB_DEPTH_HI[d] = sd;
      sd = (Math.imul(sd ^ (sd >>> 13), 0x297a2d39) + 0x85ebca6b) >>> 0;
      ZOB_DEPTH_LO[d] = sd;
    }
  })();

  function hashBoard(board, player) {
    let hi = player === 1 ? ZOB_TURN_HI : 0;
    let lo = player === 1 ? ZOB_TURN_LO : 0;
    for (let i = 0; i < CELLS; i++) {
      const v = board[i];
      if (v !== 0) {
        const k = i * 4 + (v & 3);
        hi = (hi ^ ZOB_HI[k]) >>> 0;
        lo = (lo ^ ZOB_LO[k]) >>> 0;
      }
    }
    return hi * 4294967296 + lo;
  }

  /** Exact 53-bit integer hash (< Number.MAX_SAFE_INTEGER, zero float precision loss in Set). */
  function hashBoardSafe(board, attacker, depth) {
    let hi = (attacker === 1 ? ZOB_TURN_HI : 0) ^ ZOB_DEPTH_HI[depth & 15];
    let lo = (attacker === 1 ? ZOB_TURN_LO : 0) ^ ZOB_DEPTH_LO[depth & 15];
    for (let i = 0; i < CELLS; i++) {
      const v = board[i];
      if (v !== 0) {
        const k = i * 4 + (v & 3);
        hi = (hi ^ ZOB_HI[k]) >>> 0;
        lo = (lo ^ ZOB_LO[k]) >>> 0;
      }
    }
    return (hi & 0x1fffff) * 4294967296 + (lo >>> 0);
  }

  function getActiveBounds(board) {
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
    if (!any) return [7, 7, 7, 7];
    return [
      rMin > 2 ? rMin - 2 : 0,
      rMax < 12 ? rMax + 2 : 14,
      cMin > 2 ? cMin - 2 : 0,
      cMax < 12 ? cMax + 2 : 14,
    ];
  }

  function hasNeighborOf(board, r, c, p) {
    for (let d = 0; d < 4; d++) {
      const dr = DIRS[d][0];
      const dc = DIRS[d][1];
      let rr = r + dr, cc = c + dc;
      if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
      rr = r - dr; cc = c - dc;
      if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
      rr = r + dr * 2; cc = c + dc * 2;
      if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
      rr = r - dr * 2; cc = c - dc * 2;
      if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
    }
    return false;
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
      let rr = r + dr, cc = c + dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        cnt++; rr += dr; cc += dc;
      }
      rr = r - dr; cc = c - dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        cnt++; rr -= dr; cc -= dc;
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
      let rr = r + dr, cc = c + dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        line.push(rr * BSIZE + cc); rr += dr; cc += dc;
      }
      rr = r - dr; cc = c - dc;
      while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) {
        line.unshift(rr * BSIZE + cc); rr -= dr; cc -= dc;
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
    const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
    for (let r = rMin; r <= rMax; r++) {
      const rOff = r * BSIZE;
      for (let c = cMin; c <= cMax; c++) {
        const i = rOff + c;
        if (board[i] !== 0) continue;
        if (!hasNeighborOf(board, r, c, p)) continue;
        if (NN.evalCellThreat(board, r, c, p) >= 1.0) {
          if (renjuMode && p === 1) {
            board[i] = 1;
            const exact5 = checkWinAt(board, i, 1, true);
            board[i] = 0;
            if (!exact5) continue;
          }
          wins.push(i);
        }
      }
    }
    return wins;
  }

  function findUrgentKillers(board, side, renjuMode, includeDoubleThree) {
    const kills = [];
    const allowD3 = !!includeDoubleThree && (!renjuMode || side === 2);
    const thresh = allowD3 ? 0.78 : 0.85;
    const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
    for (let r = rMin; r <= rMax; r++) {
      const rOff = r * BSIZE;
      for (let c = cMin; c <= cMax; c++) {
        const i = rOff + c;
        if (board[i] !== 0) continue;
        if (!hasNeighborOf(board, r, c, side)) continue;
        if (NN.evalCellThreat(board, r, c, side) >= thresh && !isForbiddenFor(board, i, side, renjuMode)) {
          kills.push(i);
        }
      }
    }
    return kills;
  }

  function findLiveThreeRefutations(board, player, opp, renjuMode, oppKillers) {
    const candSet = new Set();
    for (let k = 0; k < oppKillers.length; k++) {
      const cell = oppKillers[k];
      candSet.add(cell);
      const kr = (cell / BSIZE) | 0;
      const kc = cell - kr * BSIZE;
      for (let d = 0; d < 4; d++) {
        const dr = DIRS[d][0];
        const dc = DIRS[d][1];
        let oppOnLine = 0;
        for (let step = -4; step <= 4; step++) {
          if (step === 0) continue;
          const nr = kr + dr * step, nc = kc + dc * step;
          if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE && board[nr * BSIZE + nc] === opp) oppOnLine++;
        }
        if (oppOnLine >= 2) {
          for (let step = -4; step <= 4; step++) {
            const nr = kr + dr * step, nc = kc + dc * step;
            if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE) {
              const idx = nr * BSIZE + nc;
              if (board[idx] === 0) candSet.add(idx);
            }
          }
        }
      }
    }
    // Counter sleep-4 forcing moves by player can disrupt opponent's live-3!
    const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
    for (let r = rMin; r <= rMax; r++) {
      const rOff = r * BSIZE;
      for (let c = cMin; c <= cMax; c++) {
        const i = rOff + c;
        if (board[i] !== 0) continue;
        if (!hasNeighborOf(board, r, c, player)) continue;
        if (NN.evalCellThreat(board, r, c, player) >= 0.55) candSet.add(i);
      }
    }

    const safeDefs = [];
    candSet.forEach((mv) => {
      if (board[mv] !== 0 || isForbiddenFor(board, mv, player, renjuMode)) return;
      board[mv] = player;
      const myImm = findImmediateWins(board, player, renjuMode);
      let safe = false;
      if (myImm.length >= 2) {
        safe = true;
      } else if (myImm.length === 1) {
        const blk = myImm[0];
        if (isForbiddenFor(board, blk, opp, renjuMode)) {
          safe = true;
        } else {
          board[blk] = opp;
          safe =
            findImmediateWins(board, opp, renjuMode).length === 0 &&
            findUrgentKillers(board, opp, renjuMode, false).length === 0;
          board[blk] = 0;
        }
      } else {
        safe =
          findImmediateWins(board, opp, renjuMode).length === 0 &&
          findUrgentKillers(board, opp, renjuMode, false).length === 0;
      }
      board[mv] = 0;
      if (safe) safeDefs.push(mv);
    });
    return safeDefs;
  }

  // Deep VCF (Victory by Continuous Fours) Solver with 53-bit fail cache & bounding-box scan
  function vcfSearch(board, attacker, depth, state, renjuMode) {
    if (state.nodes <= 0 || depth <= 0) return -1;
    if ((state.visited & 15) === 0 && state.deadlineMs && Date.now() >= state.deadlineMs) {
      state.nodes = 0;
      return -1;
    }
    const cacheKey = state.failed ? hashBoardSafe(board, attacker, depth) : 0;
    if (state.failed && state.failed.has(cacheKey)) return -1;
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
      const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
      for (let r = rMin; r <= rMax; r++) {
        const rOff = r * BSIZE;
        for (let c = cMin; c <= cMax; c++) {
          const i = rOff + c;
          if (board[i] !== 0) continue;
          if (!hasNeighborOf(board, r, c, attacker)) continue;
          const t = NN.evalCellThreat(board, r, c, attacker);
          if (t < 0.55) continue;
          if (isForbiddenFor(board, i, attacker, renjuMode)) continue;
          if (t >= 0.9) return i;
          cands.push(i);
        }
      }
    }

    for (let k = 0; k < cands.length; k++) {
      if (state.nodes <= 0) break;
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
    if (state.failed && state.nodes > 0 && state.failed.size < 4096) {
      state.failed.add(cacheKey);
    }
    return -1;
  }

  // Sound VCT (Victory by Continuous Threats) Solver with defender counter-VCF check & full live-3 outer-end replies!
  function vctSearch(board, attacker, depth, state, renjuMode) {
    if (state.nodes <= 0 || depth <= 0) return -1;
    if ((state.visited & 15) === 0 && state.deadlineMs && Date.now() >= state.deadlineMs) {
      state.nodes = 0;
      return -1;
    }
    const cacheKey = state.failed ? hashBoardSafe(board, attacker, depth) : 0;
    if (state.failed && state.failed.has(cacheKey)) return -1;
    state.nodes--;
    state.visited++;
    const defender = attacker === 1 ? 2 : 1;

    const immAtt = findImmediateWins(board, attacker, renjuMode);
    if (immAtt.length > 0) return immAtt[0];

    const immDef = findImmediateWins(board, defender, renjuMode);
    if (immDef.length > 1) return -1;
    const defWin = immDef.length === 1 ? immDef[0] : -1;

    const vcfBudget = Math.min(state.nodes, 200);
    if (vcfBudget > 10) {
      const sub = { nodes: vcfBudget, visited: 0, deadlineMs: state.deadlineMs };
      const vcfMv = vcfSearch(board, attacker, Math.min(depth + 3, 12), sub, renjuMode);
      state.nodes -= sub.visited;
      state.visited += sub.visited;
      if (vcfMv >= 0) return vcfMv;
    }
    if (depth <= 1 || state.nodes <= 0) return -1;

    const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
    const threats = [];
    if (defWin >= 0) {
      if (isForbiddenFor(board, defWin, attacker, renjuMode)) return -1;
      const t = NN.evalCellThreat(board, (defWin / BSIZE) | 0, defWin % BSIZE, attacker);
      if (t >= 0.38) threats.push([t, defWin]);
      else return -1;
    } else {
      for (let r = rMin; r <= rMax; r++) {
        const rOff = r * BSIZE;
        for (let c = cMin; c <= cMax; c++) {
          const i = rOff + c;
          if (board[i] !== 0) continue;
          if (!hasNeighborOf(board, r, c, attacker)) continue;
          const t = NN.evalCellThreat(board, r, c, attacker);
          if (t < 0.38) continue;
          if (isForbiddenFor(board, i, attacker, renjuMode)) continue;
          if (t >= 0.9) return i;
          if (t >= 0.55 || depth >= 3) threats.push([t, i]);
        }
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
        // Soundness check: verify defender has NO counter-VCF before claiming a live-3 VCT!
        const defVcfBudget = Math.min(state.nodes, 160);
        if (defVcfBudget > 8) {
          const defSub = { nodes: defVcfBudget, visited: 0, deadlineMs: state.deadlineMs };
          const defCounterVcf = vcfSearch(board, defender, 8, defSub, renjuMode);
          state.nodes -= defSub.visited;
          state.visited += defSub.visited;
          if (defCounterVcf >= 0) {
            board[mv] = 0;
            continue;
          }
        }

        const attKillers = findUrgentKillers(board, attacker, renjuMode, false);
        if (attKillers.length === 0) {
          board[mv] = 0;
          continue;
        }
        let defHasLive4 = false;
        const replySet = new Set();
        for (let q = 0; q < attKillers.length; q++) {
          const kc = attKillers[q];
          replySet.add(kc);
          const kr = (kc / BSIZE) | 0;
          const kl = kc - kr * BSIZE;
          for (let d = 0; d < 4; d++) {
            const dr = DIRS[d][0], dc = DIRS[d][1];
            let attOnLine = 0;
            for (let step = -4; step <= 4; step++) {
              if (step === 0) continue;
              const nr = kr + dr * step, nc = kl + dc * step;
              if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE && board[nr * BSIZE + nc] === attacker) attOnLine++;
            }
            if (attOnLine >= 2) {
              for (let step = -4; step <= 4; step++) {
                const nr = kr + dr * step, nc = kl + dc * step;
                if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE) {
                  const idx = nr * BSIZE + nc;
                  if (board[idx] === 0) replySet.add(idx);
                }
              }
            }
          }
        }
        for (let r = rMin; r <= rMax; r++) {
          const rOff = r * BSIZE;
          for (let c = cMin; c <= cMax; c++) {
            const i = rOff + c;
            if (board[i] !== 0) continue;
            if (!hasNeighborOf(board, r, c, defender)) continue;
            const dt = NN.evalCellThreat(board, r, c, defender);
            if (dt >= 0.9 && !isForbiddenFor(board, i, defender, renjuMode)) { defHasLive4 = true; break; }
            if (dt >= 0.55 && !isForbiddenFor(board, i, defender, renjuMode)) replySet.add(i);
          }
          if (defHasLive4) break;
        }
        const defReplies = [];
        replySet.forEach((i) => {
          if (board[i] === 0 && !isForbiddenFor(board, i, defender, renjuMode)) defReplies.push(i);
        });
        if (!defHasLive4 && defReplies.length > 0 && defReplies.length <= 8) {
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
    if (state.failed && state.nodes > 0 && state.failed.size < 4096) {
      state.failed.add(cacheKey);
    }
    return -1;
  }

  // D4 Symmetry tables for Opening Book lookup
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

  /** Pure RIF RenjuNet 26-Opening Defense Book lookup (D4-canonicalized + shift-tolerant + blunder-checked). */
  function lookupProRifBook(board, player, renjuMode, rifBook) {
    if (!rifBook) return null;
    const blacks = [];
    const whites = [];
    for (let i = 0; i < CELLS; i++) {
      if (board[i] === 1) blacks.push(i);
      else if (board[i] === 2) whites.push(i);
    }
    const total = blacks.length + whites.length;
    if (total < 1 || total > 9) return null;
    if ((total % 2 === 0 && player !== 1) || (total % 2 === 1 && player !== 2)) return null;

    let dr = 0, dc = 0;
    if (board[112] !== 1) {
      if (total > 3 || blacks.length === 0) return null;
      const anchor = blacks[0];
      dr = 7 - ((anchor / BSIZE) | 0);
      dc = 7 - (anchor % BSIZE);
      if (Math.abs(dr) > 2 || Math.abs(dc) > 2) return null;
      for (const cell of blacks.concat(whites)) {
        const nr = ((cell / BSIZE) | 0) + dr;
        const nc = (cell % BSIZE) + dc;
        if (nr < 1 || nr > 13 || nc < 1 || nc > 13) return null;
      }
    }

    const shiftedB = dr === 0 && dc === 0 ? blacks : blacks.map((x) => (((x / BSIZE) | 0) + dr) * BSIZE + (x % BSIZE) + dc);
    const shiftedW = dr === 0 && dc === 0 ? whites : whites.map((x) => (((x / BSIZE) | 0) + dr) * BSIZE + (x % BSIZE) + dc);

    let bestBs = null;
    let bestWs = null;
    let bestSym = 0;
    for (let s = 0; s < 8; s++) {
      const tbl = SYM_TABLE[s];
      const bs = shiftedB.map((x) => tbl[x]).sort((a, b) => a - b);
      const ws = shiftedW.map((x) => tbl[x]).sort((a, b) => a - b);
      let smaller = bestBs === null;
      if (!smaller) {
        for (let i = 0; i < bs.length; i++) {
          if (bs[i] !== bestBs[i]) { smaller = bs[i] < bestBs[i]; break; }
        }
        if (!smaller && bs.every((v, i) => v === bestBs[i])) {
          for (let i = 0; i < ws.length; i++) {
            if (ws[i] !== bestWs[i]) { smaller = ws[i] < bestWs[i]; break; }
          }
        }
      }
      if (smaller) {
        bestBs = bs;
        bestWs = ws;
        bestSym = s;
      }
    }
    if (!bestBs || !bestWs) return null;
    const key = bestBs.join(',') + '|' + bestWs.join(',');
    const packedArr = rifBook[key];
    if (!packedArr || packedArr.length === 0) return null;

    const invTbl = SYM_TABLE[INV_SYM[bestSym]];
    const opp = player === 1 ? 2 : 1;
    const out = [];
    for (let i = 0; i < packedArr.length; i++) {
      const packed = packedArr[i];
      const canonMv = Math.floor(packed / 101);
      const wrPct = packed % 101;
      const unrot = invTbl[canonMv];
      const r = ((unrot / BSIZE) | 0) - dr;
      const c = (unrot % BSIZE) - dc;
      if (r < 0 || r >= BSIZE || c < 0 || c >= BSIZE) continue;
      const mv = r * BSIZE + c;
      if (board[mv] !== 0 || isForbiddenFor(board, mv, player, renjuMode)) continue;
      board[mv] = player;
      const blunders =
        findImmediateWins(board, opp, renjuMode).length > 0 ||
        findUrgentKillers(board, opp, renjuMode, false).length > 0;
      board[mv] = 0;
      if (!blunders) out.push({ move: mv, winRate: wrPct / 100 });
    }
    return out.length > 0 ? out : null;
  }

  // Ultra-fast AlphaGo-style tactical pattern prior & value evaluator for deep UCB leaves
  function fastTacticalEval(board, player, maxBranch, outCands, renjuMode) {
    const opp = player === 1 ? 2 : 1;
    outCands.length = 0;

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

    let myBest = 0.0, mySec = 0.0;
    let oppBest = 0.0, oppSec = 0.0;
    let myWinCell = -1;
    const oppWins = [];

    for (let r = rMin; r <= rMax; r++) {
      const rOff = r * BSIZE;
      for (let c = cMin; c <= cMax; c++) {
        const idx = rOff + c;
        if (board[idx] !== 0) continue;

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
        let def = NN.evalCellThreat(board, r, c, opp);

        if (renjuMode && player === 1 && atk >= 0.38 && isForbiddenFor(board, idx, 1, true)) {
          continue;
        }
        // Critical RIF White intelligence: ignore Black's forbidden double-3 / double-4 / overline as "threats"!
        if (renjuMode && opp === 1 && def >= 0.75 && def < 1.0 && isForbiddenFor(board, idx, 1, true)) {
          def = 0.0;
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

    let val;
    const allowMyD3 = !renjuMode || player === 2;
    const allowOppD3 = !renjuMode || opp === 2;
    if (myBest >= 0.9) val = 0.95;
    else if (myBest >= 0.85) val = 0.89;
    else if (oppBest >= 0.9) val = -0.90;
    else if (oppBest >= 0.85) val = -0.84;
    else if (allowMyD3 && myBest >= 0.78 && oppBest < 0.55) val = 0.82;
    else if (allowOppD3 && oppBest >= 0.78 && myBest < 0.55) val = -0.76;
    else {
      const diff = (myBest * 1.25 + mySec * 0.45) - (oppBest * 1.18 + oppSec * 0.44) + 0.03;
      val = Math.tanh(diff * 2.2);
    }

    if (myBest < 0.85 && oppBest >= 0.85) {
      let kept = 0;
      for (let i = 0; i < outCands.length; i++) {
        const idx = outCands[i][1];
        const r = (idx / BSIZE) | 0;
        const c = idx - r * BSIZE;
        const d = NN.evalCellThreat(board, r, c, opp);
        const a = NN.evalCellThreat(board, r, c, player);
        if (d >= 0.85) { outCands[i][0] += 5.0; kept++; }
        else if (a >= 0.55 || d >= 0.38) { outCands[i][0] += 2.6; kept++; }
        else { outCands[i][0] -= 3.5; }
      }
      if (kept > 0 && maxBranch > 8) maxBranch = 8;
    }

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
      maxNNEvals: 6,
      maxTimeMs: 700,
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
      maxNNEvals: 14,
      maxTimeMs: 1600,
      cPuctInit: 1.65,
      fpuReduction: 0.22,
      maxBranchNN: 26,
      maxBranchFast: 14,
      useVCF: true,
      vcfDepth: 8,
      vcfNodes: 600,
      temperature: 0.3,
      earlyTempPlies: 6,
      allowPonder: true,
    },
    hard: {
      id: 'hard',
      label: '高级 · AlphaZero 宗师',
      targetSims: 10000,
      maxNNEvals: 22,
      maxTimeMs: 2200,
      cPuctInit: 1.5,
      fpuReduction: 0.25,
      maxBranchNN: 32,
      maxBranchFast: 16,
      useVCF: true,
      vcfDepth: 14,
      vcfNodes: 2500,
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
      this.terminal = 0;
      this.children = null;
    }
  }

  class AlphaZeroMCTS {
    constructor(net, masterBook, rifBook) {
      this.net = net;
      this.masterBook = masterBook || null;
      this.rifBook = rifBook || (root && root.GOMOKU_RIF_BOOK) || null;
      this.probsBuf = new Float32Array(CELLS);
      this.simBoard = new Uint8Array(CELLS);
      this.tmpCands = [];
      this.tt = new Map();
      this.maxTTSize = 4096;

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

    syncRoot(board, player, lastMove) {
      const h = hashBoard(board, player);
      if (this.root && this.rootHash === h) {
        return true;
      }
      if (this.root && this.root.children) {
        for (let i = 0; i < this.root.children.length; i++) {
          const ch = this.root.children[i];
          if (ch.move === lastMove && this.rootPlayer !== player) {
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
              if (board[idx] === 0) cands.push([this.probsBuf[idx] + 1e-5, idx]);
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

    upgradeNodeWithNN(node, board, player, lastMove, maxBranch, counters) {
      const entry = this.evalNNWithTT(board, player, lastMove, maxBranch, counters);
      node.nnValue = entry.val;
      node.nnEvaluated = true;
      if (!node.children) {
        this.attachChildren(node, entry.topPriors, entry.val, true);
        return entry.val;
      }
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

    runSimBatch(root, rootBoard, rootPlayer, rootLastMove, cfg, numSims, counters, stopAt, nnBudgetEnd) {
      const simBoard = this.simBoard;
      const deadline = stopAt || Infinity;
      const nnEnd = nnBudgetEnd || Infinity;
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

          if (
            !cur.nnEvaluated &&
            cur.visits >= 22 &&
            counters.nnEvals < cfg.maxNNEvals &&
            Date.now() < nnEnd &&
            cur.terminal === 0
          ) {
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
              const useNN =
                counters.nnEvals < cfg.maxNNEvals &&
                Date.now() < nnEnd &&
                (depth <= 1 || (cur.parent && cur.parent.visits >= 28));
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
        if (Date.now() >= deadline) break;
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
      const ponderCfg = { ...cfg, maxNNEvals: Math.max(cfg.maxNNEvals, 60) };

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
      const is15x15 = rootBoard[0] !== 3;
      const renju = this.renjuMode && is15x15;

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

      // 2. Immediate must-block opponent 5-in-a-row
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

      // 2.5 Pure RIF 26-Opening Defense Book lookup (15x15 only!)
      let rifCands = null;
      const rifBook = this.rifBook || (root && root.GOMOKU_RIF_BOOK) || null;
      if (is15x15 && cfg.id !== 'easy' && rifBook && stoneCount >= 1 && stoneCount <= 9) {
        this.simBoard.set(rootBoard);
        rifCands = lookupProRifBook(this.simBoard, rootPlayer, renju, rifBook);
        if (rifCands && rifCands.length > 0 && stoneCount === 3 && rootPlayer === 2) {
          const top = rifCands[0];
          const bwr = 1 - top.winRate;
          return {
            bestMove: top.move,
            winRate: top.winRate,
            blackWinRate: bwr,
            sims: 1,
            nnEvals: 0,
            vcfNodes: 0,
            maxDepth: 9,
            reusedVisits: 0,
            bookHit: true,
            elapsedMs: Date.now() - t0,
            reason: 'BOOK_DEFENSE',
            candidates: rifCands.map((bk, idx) => ({
              cell: bk.move,
              alg: String.fromCharCode(65 + (bk.move % 15)) + String(15 - ((bk.move / 15) | 0)),
              visits: Math.max(1, 3 - idx),
              prior: idx === 0 ? 0.72 : idx === 1 ? 0.2 : 0.08,
              q: bk.winRate * 2 - 1,
              u: 0,
              ucb: bk.winRate * 2 - 1,
              winRate: bk.winRate,
            })),
          };
        }
      }

      // 3. Deep VCF & Sound VCT Killer Search (strict proportional time caps so MCTS never starves!)
      let vcfVisitedTotal = 0;
      const offVcfCap = Math.max(25, Math.round(cfg.maxTimeMs * 0.08));
      const offVctCap = Math.max(30, Math.round(cfg.maxTimeMs * 0.09));
      if (cfg.useVCF) {
        this.simBoard.set(rootBoard);
        const vcfState = {
          nodes: cfg.vcfNodes,
          visited: 0,
          deadlineMs: Date.now() + offVcfCap,
          failed: new Set(),
        };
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
        if (cfg.id === 'hard') {
          this.simBoard.set(rootBoard);
          const vctState = {
            nodes: 2500,
            visited: 0,
            deadlineMs: Date.now() + offVctCap,
            failed: new Set(),
          };
          const vctMv = vctSearch(this.simBoard, rootPlayer, 9, vctState, renju);
          vcfVisitedTotal += vctState.visited;
          if (vctMv >= 0) {
            this.simBoard.set(rootBoard);
            this.simBoard[vctMv] = rootPlayer;
            const oppHasCounter =
              findImmediateWins(this.simBoard, opp, renju).length > 0 ||
              vcfSearch(
                this.simBoard,
                opp,
                10,
                { nodes: 1200, visited: 0, deadlineMs: Date.now() + 25, failed: new Set() },
                renju
              ) >= 0;
            if (!oppHasCounter) {
              return {
                bestMove: vctMv,
                winRate: 0.97,
                blackWinRate: rootPlayer === 1 ? 0.97 : 0.03,
                sims: vcfVisitedTotal,
                nnEvals: 0,
                vcfNodes: vcfVisitedTotal,
                maxDepth: 9,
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
      }

      // 3.5 Mandatory Live-Three / Four-Three / Double-Four Defense Guard (Medium & Hard)
      let forcedDefSet = null;
      let softD3Boost = [];
      if (cfg.id !== 'easy') {
        const oppKillers = findUrgentKillers(rootBoard, opp, renju, false);
        if (oppKillers.length > 0) {
          this.simBoard.set(rootBoard);
          const safeDefs = findLiveThreeRefutations(this.simBoard, rootPlayer, opp, renju, oppKillers);
          if (safeDefs.length === 1) {
            const onlyMv = safeDefs[0];
            const rootV = this.net.forward(rootBoard, rootPlayer, rootLastMove, this.probsBuf);
            const wr = (rootV + 1) * 0.5;
            return {
              bestMove: onlyMv,
              winRate: wr,
              blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
              sims: 1 + vcfVisitedTotal,
              nnEvals: 1,
              vcfNodes: vcfVisitedTotal,
              maxDepth: 2,
              reusedVisits: 0,
              elapsedMs: Date.now() - t0,
              reason: 'FORCED_LIVE3',
              candidates: [
                { cell: onlyMv, alg: String.fromCharCode(65 + (onlyMv % 15)) + String(15 - ((onlyMv / 15) | 0)), visits: 1, prior: Math.max(0.6, this.probsBuf[onlyMv] || 0.6), q: rootV, u: 0, ucb: rootV, winRate: wr },
              ],
            };
          }
          if (safeDefs.length > 1) {
            forcedDefSet = new Set(safeDefs);
          }
        } else if (!renju || opp === 2) {
          softD3Boost = findUrgentKillers(rootBoard, opp, renju, true);
        }
      }

      // 4. Sync / Reuse Persistent UCB Tree (leverages Background Pondering!)
      this.syncRoot(rootBoard, rootPlayer, rootLastMove);
      const rootNode = this.root;
      const reusedVisits = rootNode.visits;
      const counters = { nnEvals: 0, ttHits: 0, maxDepth: this.ponderMaxDepth, simsDone: 0 };

      if (!rootNode.children || !rootNode.nnEvaluated) {
        const entry = this.evalNNWithTT(rootBoard, rootPlayer, rootLastMove, cfg.maxBranchNN, counters);
        this.attachChildren(rootNode, entry.topPriors, entry.val, true);
      }

      // 4a. Pure RIF 26-Opening Defense Book Prior Fusion (15x15, plies 1..9) or Master Book fallback
      let bookHit = false;
      if (rifCands && rifCands.length > 0 && rootNode.children && !forcedDefSet) {
        bookHit = true;
        const boostW = cfg.id === 'hard' ? 0.52 : 0.32;
        const weights = rifCands.length === 1 ? [1.0] : rifCands.length === 2 ? [0.68, 0.32] : [0.56, 0.28, 0.16];
        const bMap = new Map();
        for (let i = 0; i < rifCands.length; i++) bMap.set(rifCands[i].move, weights[i] || 0.1);
        let ps = 0;
        for (let i = 0; i < rootNode.children.length; i++) {
          const ch = rootNode.children[i];
          const bp = bMap.get(ch.move) || 0;
          ch.prior = (1 - boostW) * ch.prior + boostW * bp;
          bMap.delete(ch.move);
          ps += ch.prior;
        }
        bMap.forEach((bp, mv) => {
          if (!isForbiddenFor(rootBoard, mv, rootPlayer, renju)) {
            rootNode.children.push(new MCTSNode(mv, rootNode, boostW * bp));
            ps += boostW * bp;
          }
        });
        if (ps > 0) for (let i = 0; i < rootNode.children.length; i++) rootNode.children[i].prior /= ps;
      } else if (is15x15 && this.masterBook && cfg.id !== 'easy' && rootNode.children && !forcedDefSet) {
        const bookMoves = lookupMasterBook(rootBoard, this.masterBook);
        if (bookMoves && bookMoves.length > 0) {
          bookHit = true;
          const totalCnt = bookMoves.reduce((a, b) => a + b[1], 0);
          const boostW = cfg.id === 'hard' ? 0.45 : 0.28;
          const bMap = new Map();
          for (const [mv, cnt] of bookMoves) bMap.set(mv, cnt / Math.max(1, totalCnt));
          let ps = 0;
          for (let i = 0; i < rootNode.children.length; i++) {
            const ch = rootNode.children[i];
            const bp = bMap.get(ch.move) || 0;
            ch.prior = (1 - boostW) * ch.prior + boostW * bp;
            bMap.delete(ch.move);
            ps += ch.prior;
          }
          bMap.forEach((bp, mv) => {
            if (!isForbiddenFor(rootBoard, mv, rootPlayer, renju)) {
              rootNode.children.push(new MCTSNode(mv, rootNode, boostW * bp));
              ps += boostW * bp;
            }
          });
          if (ps > 0) for (let i = 0; i < rootNode.children.length; i++) rootNode.children[i].prior /= ps;
        }
      }

      // Soft prior boost for legal double-three point on 11x11 or White without pruning counterattacks
      if (softD3Boost.length > 0 && rootNode.children && !forcedDefSet) {
        let ps = 0;
        const d3Set = new Set(softD3Boost);
        for (let i = 0; i < rootNode.children.length; i++) {
          if (d3Set.has(rootNode.children[i].move)) {
            rootNode.children[i].prior = Math.max(rootNode.children[i].prior * 2.4, 0.25);
            d3Set.delete(rootNode.children[i].move);
          }
          ps += rootNode.children[i].prior;
        }
        d3Set.forEach((mv) => {
          if (!isForbiddenFor(rootBoard, mv, rootPlayer, renju)) {
            rootNode.children.push(new MCTSNode(mv, rootNode, 0.22));
            ps += 0.22;
          }
        });
        if (ps > 0) for (let i = 0; i < rootNode.children.length; i++) rootNode.children[i].prior /= ps;
      }

      // Apply mandatory live-3 / 4-3 hard filter to root children
      if (forcedDefSet && rootNode.children) {
        const existing = new Map();
        for (let i = 0; i < rootNode.children.length; i++) existing.set(rootNode.children[i].move, rootNode.children[i]);
        const filtered = [];
        forcedDefSet.forEach((mv) => {
          const ex = existing.get(mv);
          filtered.push(ex || new MCTSNode(mv, rootNode, 0.2));
        });
        if (filtered.length > 0) {
          let ps = 0;
          for (let i = 0; i < filtered.length; i++) ps += filtered[i].prior;
          if (ps > 0) for (let i = 0; i < filtered.length; i++) filtered[i].prior /= ps;
          rootNode.children = filtered;
        }
      }

      // 4c. Upgraded Hard-Mode Deep Defensive VCF/VCT Refutation (2500 nodes / 10 depth, strictly time-capped!)
      let defenseRestricted = forcedDefSet !== null;
      if (cfg.id === 'hard' && rootNode.children && rootNode.children.length > 0) {
        const defVcfCap = Math.max(25, Math.round(cfg.maxTimeMs * 0.08));
        const defVctCap = Math.max(30, Math.round(cfg.maxTimeMs * 0.09));
        const defRefCap = Math.max(40, Math.round(cfg.maxTimeMs * 0.12));

        this.simBoard.set(rootBoard);
        const oppVcfState = {
          nodes: 2500,
          visited: 0,
          deadlineMs: Date.now() + defVcfCap,
          failed: new Set(),
        };
        let oppThreatMv = vcfSearch(this.simBoard, opp, 10, oppVcfState, renju);
        vcfVisitedTotal += oppVcfState.visited;
        const threatIsVcf = oppThreatMv >= 0;

        if (oppThreatMv < 0) {
          this.simBoard.set(rootBoard);
          const oppVctState = {
            nodes: 2500,
            visited: 0,
            deadlineMs: Date.now() + defVctCap,
            failed: new Set(),
          };
          oppThreatMv = vctSearch(this.simBoard, opp, 10, oppVctState, renju);
          vcfVisitedTotal += oppVctState.visited;
        }

        if (oppThreatMv >= 0) {
          defenseRestricted = true;
          const existingSet = new Set(rootNode.children.map((ch) => ch.move));
          const ensureCand = (mv, priorFloor) => {
            if (mv < 0 || mv >= CELLS || rootBoard[mv] !== 0 || isForbiddenFor(rootBoard, mv, rootPlayer, renju)) return;
            if (forcedDefSet && !forcedDefSet.has(mv)) return;
            if (!existingSet.has(mv)) {
              rootNode.children.push(new MCTSNode(mv, rootNode, priorFloor));
              existingSet.add(mv);
            } else {
              for (let i = 0; i < rootNode.children.length; i++) {
                if (rootNode.children[i].move === mv) {
                  rootNode.children[i].prior = Math.max(rootNode.children[i].prior, priorFloor);
                  break;
                }
              }
            }
          };
          ensureCand(oppThreatMv, 0.42);
          const [rMin, rMax, cMin, cMax] = getActiveBounds(rootBoard);
          const extraCands = [];
          for (let r = rMin; r <= rMax; r++) {
            const rOff = r * BSIZE;
            for (let c = cMin; c <= cMax; c++) {
              const i = rOff + c;
              if (rootBoard[i] !== 0) continue;
              const dt = hasNeighborOf(rootBoard, r, c, opp) ? NN.evalCellThreat(rootBoard, r, c, opp) : 0;
              const at = hasNeighborOf(rootBoard, r, c, rootPlayer) ? NN.evalCellThreat(rootBoard, r, c, rootPlayer) : 0;
              if (dt >= 0.42 || at >= 0.55) extraCands.push([dt * 1.6 + at * 1.3, i]);
            }
          }
          extraCands.sort((a, b) => b[0] - a[0]);
          for (let i = 0; i < Math.min(6, extraCands.length); i++) ensureCand(extraCands[i][1], 0.14);

          const refDeadline = Date.now() + defRefCap;
          const topCheck = rootNode.children.slice().sort((a, b) => b.prior - a.prior).slice(0, 14);
          const vcfSurvivors = [];
          let testedAllVcf = true;

          for (let i = 0; i < topCheck.length; i++) {
            if (Date.now() >= refDeadline) { testedAllVcf = false; break; }
            const ch = topCheck[i];
            this.simBoard.set(rootBoard);
            this.simBoard[ch.move] = rootPlayer;
            let killedByVcf =
              findImmediateWins(this.simBoard, opp, renju).length > 0 ||
              findUrgentKillers(this.simBoard, opp, renju, false).length > 0;
            if (!killedByVcf) {
              const refVcf = {
                nodes: 1000,
                visited: 0,
                deadlineMs: Math.min(refDeadline, Date.now() + 20),
                failed: new Set(),
              };
              killedByVcf = vcfSearch(this.simBoard, opp, 10, refVcf, renju) >= 0;
              vcfVisitedTotal += refVcf.visited;
            }
            if (!killedByVcf) {
              vcfSurvivors.push(ch);
              if (!threatIsVcf && Date.now() < refDeadline) {
                const refVct = {
                  nodes: 600,
                  visited: 0,
                  deadlineMs: Math.min(refDeadline, Date.now() + 22),
                  failed: new Set(),
                };
                const stillVct = vctSearch(this.simBoard, opp, 6, refVct, renju) >= 0;
                vcfVisitedTotal += refVct.visited;
                if (!stillVct) ch.prior *= 4.0;
                else ch.prior *= 0.14;
              } else {
                ch.prior *= 3.8;
              }
            } else {
              ch.prior *= 0.04;
            }
          }

          if (threatIsVcf && testedAllVcf && vcfSurvivors.length > 0) {
            rootNode.children = vcfSurvivors;
          }
          let ps = 0;
          for (let i = 0; i < rootNode.children.length; i++) ps += rootNode.children[i].prior;
          if (ps > 0) for (let i = 0; i < rootNode.children.length; i++) rootNode.children[i].prior /= ps;
        }
      }

      // 5. Run Hybrid Neural + Deep Fast-Tactical PUCT (UCB) Search with balanced NN vs fast-UCB budget!
      const batchSize = cfg.id === 'easy' ? 40 : cfg.id === 'medium' ? 250 : 600;
      const minFreshSims = cfg.id === 'easy' ? cfg.targetSims : Math.max(400, cfg.targetSims - reusedVisits);
      const goalVisits = Math.max(cfg.targetSims, reusedVisits + Math.min(minFreshSims, cfg.id === 'hard' ? 6000 : 1200));
      const mctsStart = Date.now();
      const mctsDeadline = Math.max(t0 + cfg.maxTimeMs, mctsStart + Math.round(cfg.maxTimeMs * 0.55));
      const nnBudgetEnd = mctsStart + Math.round((mctsDeadline - mctsStart) * 0.50);

      while (rootNode.visits < goalVisits) {
        const remaining = goalVisits - rootNode.visits;
        const step = remaining < batchSize ? remaining : batchSize;
        this.runSimBatch(rootNode, rootBoard, rootPlayer, rootLastMove, cfg, step, counters, mctsDeadline, nnBudgetEnd);

        if (onProgress) {
          const rv = rootNode.visits > 0 ? rootNode.valueSum / rootNode.visits : rootNode.nnValue;
          const wr = Math.max(0, Math.min(1, (rv + 1) * 0.5));
          onProgress({
            sims: rootNode.visits,
            targetSims: goalVisits,
            nnEvals: counters.nnEvals,
            maxDepth: counters.maxDepth,
            winRate: wr,
            blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
            candidates: this.buildCandidatesReport(rootNode, cfg.cPuctInit),
          });
        }
        if (counters.simsDone >= 200 && Date.now() >= mctsDeadline) break;
      }

      const candidates = this.buildCandidatesReport(rootNode, cfg.cPuctInit);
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

      // 6. Final Anti-Blunder Guard (Medium & Hard)
      if (cfg.id !== 'easy' && candidates.length > 1) {
        const isBlunderMove = (mv) => {
          if (rootBoard[mv] !== 0) return true;
          this.simBoard.set(rootBoard);
          this.simBoard[mv] = rootPlayer;
          if (findImmediateWins(this.simBoard, opp, renju).length > 0) return true;
          if (findUrgentKillers(this.simBoard, opp, renju, false).length > 0) return true;
          if (cfg.id === 'hard') {
            const chk = { nodes: 1200, visited: 0, deadlineMs: Date.now() + 25, failed: new Set() };
            const oppVcf = vcfSearch(this.simBoard, opp, 10, chk, renju);
            vcfVisitedTotal += chk.visited;
            if (oppVcf >= 0) return true;
          }
          return false;
        };
        if (isBlunderMove(chosen)) {
          for (let i = 0; i < candidates.length; i++) {
            const alt = candidates[i].cell;
            if (alt !== chosen && !isBlunderMove(alt)) {
              chosen = alt;
              defenseRestricted = true;
              break;
            }
          }
        }
      }

      const rv = rootNode.visits > 0 ? rootNode.valueSum / rootNode.visits : rootNode.nnValue;
      const wr = Math.max(0, Math.min(1, (rv + 1) * 0.5));

      return {
        bestMove: chosen,
        winRate: wr,
        blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
        sims: rootNode.visits + vcfVisitedTotal,
        ucbVisits: rootNode.visits,
        nnEvals: counters.nnEvals + this.ponderNNEvals,
        vcfNodes: vcfVisitedTotal,
        ttHits: counters.ttHits,
        maxDepth: counters.maxDepth,
        reusedVisits,
        bookHit,
        elapsedMs: Date.now() - t0,
        reason: defenseRestricted ? 'STRONG_DEF_UCB' : bookHit ? 'MCTS_UCB_BOOK' : 'MCTS_UCB',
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
    findUrgentKillers,
    vcfSearch,
    vctSearch,
    lookupMasterBook,
    lookupProRifBook,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  } else {
    root.GomokuMCTS = exportsObj;
  }
})(typeof self !== 'undefined' ? self : globalThis);
