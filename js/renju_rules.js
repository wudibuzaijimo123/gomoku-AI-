/**
 * renju_rules.js - Exact Official RIF Renju Forbidden Move Engine (黑先禁手引擎)
 *
 * Implements complete official RIF rules for Black (player 1):
 *  1. Exact-5 Priority: Forming exact 5-in-a-row wins immediately (overrides 3-3 / 4-4).
 *  2. Overline (长连禁手): Forming 6 or more contiguous Black stones is forbidden.
 *  3. Double-Four (四四禁手): Forming 2+ Fours (including same-line double-four like B_BB_B) is forbidden.
 *  4. Double-Three (三三禁手): Forming 2+ True Open Threes is forbidden, INCLUDING recursive check
 *     that the follow-up Live-4 move is itself legal (not forbidden) and free of overline!
 */
(function (root) {
  'use strict';

  const BSIZE = 15;
  const CELLS = 225;
  const DIRS = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];

  function inBounds(r, c) {
    return r >= 0 && r < BSIZE && c >= 0 && c < BSIZE;
  }

  /** Count contiguous stones of player `p` through (r, c) along direction (dr, dc). Assumes board[r,c] == p. */
  function countLine(board, r, c, dr, dc, p) {
    let cnt = 1;
    let rr = r + dr;
    let cc = c + dc;
    while (inBounds(rr, cc) && board[rr * BSIZE + cc] === p) {
      cnt++;
      rr += dr;
      cc += dc;
    }
    rr = r - dr;
    cc = c - dc;
    while (inBounds(rr, cc) && board[rr * BSIZE + cc] === p) {
      cnt++;
      rr -= dr;
      cc -= dc;
    }
    return cnt;
  }

  /** Check if Black currently at (r, c) makes EXACT 5 (or >=5 for White / freestyle). */
  function isExactFive(board, r, c, p) {
    for (let d = 0; d < 4; d++) {
      if (countLine(board, r, c, DIRS[d][0], DIRS[d][1], p) === 5) return true;
    }
    return false;
  }

  function isOverline(board, r, c, p) {
    for (let d = 0; d < 4; d++) {
      if (countLine(board, r, c, DIRS[d][0], DIRS[d][1], p) >= 6) return true;
    }
    return false;
  }

  /**
   * Check whether placing Black at (r, c) creates a Five (exact 5, not overline) along direction d.
   * Assumes board[r*15+c] is currently 0!
   */
  function makesExactFiveOnDir(board, r, c, dr, dc) {
    const idx = r * BSIZE + c;
    board[idx] = 1;
    const len = countLine(board, r, c, dr, dc, 1);
    board[idx] = 0;
    return len === 5;
  }

  /**
   * Count how many distinct Fours Black creates along direction d through (r, c).
   * Assumes board[r*15+c] is already 1!
   * Handles both normal 4s (XXXX_, X_XXX, XX_XX) AND same-line double-fours (e.g., B_BB_B -> 2 distinct 5-points!).
   * Returns { count, isLiveFour }:
   *  - A contiguous open-4 (_BBBB_) has 2 five-points on the SAME 4-stone block -> counts as 1 Live-4 (NOT double-4!).
   *  - A split double-four (B_BB_B, B_B_BB_B, etc.) has 2 five-points that form DIFFERENT 5-in-a-row sets -> counts as 2 Fours!
   */
  function countFoursOnDir(board, r, c, dr, dc) {
    // Scan empty cells within [-4, +4] along direction d that would make an EXACT 5 for Black!
    const fiveOffsets = [];
    for (let step = -4; step <= 4; step++) {
      if (step === 0) continue;
      const nr = r + dr * step;
      const nc = c + dc * step;
      if (!inBounds(nr, nc)) continue;
      const nIdx = nr * BSIZE + nc;
      if (board[nIdx] !== 0) continue;
      if (makesExactFiveOnDir(board, nr, nc, dr, dc)) {
        fiveOffsets.push(step);
      }
    }

    if (fiveOffsets.length === 0) return { count: 0, isLiveFour: false };
    if (fiveOffsets.length === 1) return { count: 1, isLiveFour: false };

    // Multiple 5-points along this line: check if it's a single contiguous Live-4 (_BBBB_)
    // A single contiguous Live-4 has contiguous length == 4 and exactly 2 five-points at its two ends (distance == 5).
    const contLen = countLine(board, r, c, dr, dc, 1);
    if (contLen === 4 && fiveOffsets.length === 2 && Math.abs(fiveOffsets[1] - fiveOffsets[0]) === 5) {
      return { count: 1, isLiveFour: true };
    }
    // Otherwise, e.g. B_B_B + B = B_BB_B -> TWO distinct fours on the same line -> Double-Four!
    return { count: 2, isLiveFour: false };
  }

  /**
   * Check whether Black has a TRUE Live Three along direction d through (r, c).
   * Assumes board[r*15+c] is already 1!
   * Official RIF definition:
   *  There exists an empty cell `e` within [-3, +3] along direction d such that:
   *   1. Placing Black at `e` creates a Live-4 along direction d (2 exact-5 points, contiguous 4), AND
   *   2. Placing Black at `e` is NOT itself a forbidden move (recursive check!).
   */
  function hasTrueLiveThreeOnDir(board, r, c, dr, dc, depth) {
    // If this direction already makes a 4, it's not a 3.
    const fInfo = countFoursOnDir(board, r, c, dr, dc);
    if (fInfo.count > 0) return false;

    for (let step = -3; step <= 3; step++) {
      if (step === 0) continue;
      const nr = r + dr * step;
      const nc = c + dc * step;
      if (!inBounds(nr, nc)) continue;
      const nIdx = nr * BSIZE + nc;
      if (board[nIdx] !== 0) continue;

      board[nIdx] = 1;
      const afterFour = countFoursOnDir(board, nr, nc, dr, dc);
      let isValid = false;
      if (afterFour.isLiveFour) {
        // Check if `nIdx` itself is NOT forbidden (recursive RIF rule!)
        if (depth > 0) {
          board[nIdx] = 0;
          const subReason = checkForbiddenMoveInternal(board, nIdx, depth - 1);
          isValid = subReason === null;
        } else {
          isValid = true;
        }
      } else {
        board[nIdx] = 0;
      }
      // Restore if still placed
      if (board[nIdx] !== 0) board[nIdx] = 0;
      if (isValid) return true;
    }
    return false;
  }

  function checkForbiddenMoveInternal(board, cell, depth) {
    if (cell < 0 || cell >= CELLS || board[cell] !== 0) return null;
    const r = (cell / BSIZE) | 0;
    const c = cell - r * BSIZE;

    board[cell] = 1;

    // 1. Exact-5 wins immediately — NEVER forbidden!
    if (isExactFive(board, r, c, 1)) {
      board[cell] = 0;
      return null;
    }

    // 2. Overline (6+ in a row) -> 长连禁手
    if (isOverline(board, r, c, 1)) {
      board[cell] = 0;
      return 'overline';
    }

    // 3. Double-Four (四四禁手)
    let totalFours = 0;
    for (let d = 0; d < 4; d++) {
      totalFours += countFoursOnDir(board, r, c, DIRS[d][0], DIRS[d][1]).count;
      if (totalFours >= 2) {
        board[cell] = 0;
        return 'double_four';
      }
    }

    // 4. Double-Three (三三禁手, with recursive false-three elimination!)
    let totalThrees = 0;
    for (let d = 0; d < 4; d++) {
      if (hasTrueLiveThreeOnDir(board, r, c, DIRS[d][0], DIRS[d][1], depth)) {
        totalThrees++;
        if (totalThrees >= 2) {
          board[cell] = 0;
          return 'double_three';
        }
      }
    }

    board[cell] = 0;
    return null;
  }

  /**
   * Public API: Check if placing Black (1) at `cell` is a RIF forbidden move.
   * Returns null if legal, or 'overline' | 'double_four' | 'double_three'.
   */
  function checkForbiddenMove(board, cell) {
    return checkForbiddenMoveInternal(board, cell, 3);
  }

  function forbiddenLabel(code) {
    if (code === 'overline') return '长连禁手 (6连及以上)';
    if (code === 'double_four') return '四四禁手 (双冲四)';
    if (code === 'double_three') return '三三禁手 (双活三)';
    return '';
  }

  /** Return Map<cell, reasonCode> of all forbidden moves for Black on current board. */
  function getAllForbiddenMoves(board) {
    const map = new Map();
    for (let i = 0; i < CELLS; i++) {
      if (board[i] !== 0) continue;
      // Fast filter: only check cells within distance 2 of at least one Black stone
      const r = (i / BSIZE) | 0;
      const c = i - r * BSIZE;
      let nearB = false;
      const r0 = r > 1 ? r - 2 : 0;
      const r1 = r < 13 ? r + 2 : 14;
      const c0 = c > 1 ? c - 2 : 0;
      const c1 = c < 13 ? c + 2 : 14;
      for (let nr = r0; nr <= r1 && !nearB; nr++) {
        const off = nr * BSIZE;
        for (let nc = c0; nc <= c1; nc++) {
          if (board[off + nc] === 1) { nearB = true; break; }
        }
      }
      if (!nearB) continue;
      const reason = checkForbiddenMove(board, i);
      if (reason) map.set(i, reason);
    }
    return map;
  }

  /** Win check respecting rule mode: in Renju mode, Black needs EXACT 5 (6+ is forbidden); White wins on >=5. */
  function checkWinWithRules(board, move, player, renjuMode) {
    const r = (move / BSIZE) | 0;
    const c = move - r * BSIZE;
    for (let d = 0; d < 4; d++) {
      const len = countLine(board, r, c, DIRS[d][0], DIRS[d][1], player);
      if (renjuMode && player === 1) {
        if (len === 5) return true;
      } else {
        if (len >= 5) return true;
      }
    }
    return false;
  }

  const exportsObj = {
    checkForbiddenMove,
    forbiddenLabel,
    getAllForbiddenMoves,
    checkWinWithRules,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  } else {
    root.GomokuRenju = exportsObj;
  }
})(typeof self !== 'undefined' ? self : globalThis);
