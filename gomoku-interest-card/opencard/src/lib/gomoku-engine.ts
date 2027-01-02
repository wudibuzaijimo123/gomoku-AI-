/**
 * gomoku-engine.ts
 * Complete TypeScript port of the exact trained GomokuMasterNet-AZ-v2 engine:
 * - Unmodified 154,826-param (302.4 KB FP16 / 381.1万 D4 states) neural network weights
 * - Pure-JS IEEE-754 Float16 decoder + 7-block KataGo-Master 5x5 DWConvNeXt + Global SE inference
 * - Hybrid MCTS-PUCT (AlphaGo/AlphaZero UCB) + KataGo FPU Reduction + Zobrist TT + Deep VCF/VCT
 * - Non-blocking async sliced search (smooth UI updates + instant cancel on page hide/reset)
 * - Exact Official RIF Renju Forbidden Moves (Exact-5 Priority, Overline, Double-Four, Recursive Double-Three)
 * - 15x15 Pro Board & 11x11 Casual Board (centered offset=2 with wall=3 isolation)
 * - Complete 26 Official RIF Openings + 7 Classic Folk Formations with D4 recognition
 */

import { GOMOKU_V2_MODEL_B64 } from './gomoku-v2-weights';
import { PRO_OPENING_BOOK } from './opening-book';

export const BSIZE = 15;
export const CELLS = 225;

export type BoardSize = 15 | 11;
export type DifficultyKey = 'easy' | 'medium' | 'hard';
export type Player = 1 | 2; // 1 = Black, 2 = White
export type ForbiddenCode = 'overline' | 'double_four' | 'double_three';

export interface CandidateMove {
  cell: number;
  alg: string;
  visits: number;
  prior: number;
  q: number;
  u: number;
  ucb: number;
  winRate: number; // side-to-move win rate [0..1]
  blackWinRate: number; // black perspective [0..1]
}

export interface SearchProgress {
  sims: number;
  targetSims: number;
  nnEvals: number;
  maxDepth: number;
  winRate: number;
  blackWinRate: number;
  candidates: CandidateMove[];
}

export interface SearchResult {
  bestMove: number;
  winRate: number;
  blackWinRate: number;
  sims: number;
  ucbVisits: number;
  nnEvals: number;
  vcfNodes: number;
  maxDepth: number;
  elapsedMs: number;
  reason: string;
  candidates: CandidateMove[];
}

export interface OpeningInfo {
  id: string;
  code: string;
  name: string;
  en: string;
  cat: string;
  eval: string;
  moves: string[];
  cells: number[];
  desc: string;
}

export interface SearchProfile {
  targetSims: number;
  maxNNEvals: number;
  maxTimeMs: number;
  cPuctInit: number;
  fpuReduction: number;
  maxBranchNN: number;
  maxBranchFast: number;
  useVCF: boolean;
  vcfDepth: number;
  vcfNodes: number;
  temperature: number;
  earlyTempPlies: number;
}

const DIRS: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 0],
  [1, 1],
  [1, -1],
];

// ---- Board coordinate helpers (15x15 & centered 11x11) ----

export function boardOffsetFor(size: BoardSize): number {
  return size === 11 ? 2 : 0;
}

export function createLogicalBoard(size: BoardSize): Uint8Array {
  const b = new Uint8Array(CELLS);
  if (size === 15) return b;
  // Wall sentinel = 3 outside active 11x11 area so V2 CNN & MCTS never play out-of-bounds
  b.fill(3);
  const off = 2;
  for (let r = off; r < off + 11; r++) {
    for (let c = off; c < off + 11; c++) {
      b[r * BSIZE + c] = 0;
    }
  }
  return b;
}

export function localToCell(r: number, c: number, size: BoardSize): number {
  const off = boardOffsetFor(size);
  return (r + off) * BSIZE + (c + off);
}

export function cellToLocal(cell: number, size: BoardSize): { r: number; c: number } {
  const off = boardOffsetFor(size);
  const br = (cell / BSIZE) | 0;
  const bc = cell - br * BSIZE;
  return { r: br - off, c: bc - off };
}

export function cellToAlg(cell: number, size: BoardSize = 15): string {
  const { r, c } = cellToLocal(cell, size);
  if (r < 0 || r >= size || c < 0 || c >= size) return '--';
  return String.fromCharCode(65 + c) + String(size - r);
}

export function algToCell(s: string): number {
  const str = s.trim().toLowerCase();
  const col = str.charCodeAt(0) - 97;
  const rowNum = parseInt(str.slice(1), 10);
  const row = BSIZE - rowNum;
  return row * BSIZE + col;
}

// ---- Exact threat feature evaluator matching C++ & PyTorch 100% ----

export function evalCellThreat(board: Uint8Array, r: number, c: number, p: number): number {
  let max1 = 0.0;
  let max2 = 0.0;
  for (let d = 0; d < 4; d++) {
    const dr = DIRS[d][0];
    const dc = DIRS[d][1];

    let c1 = 0;
    let rr = r + dr;
    let cc = c + dc;
    while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p && c1 < 4) {
      c1++;
      rr += dr;
      cc += dc;
    }
    const open1 = rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === 0 ? 1 : 0;
    let g1 = 0;
    let gopen1 = 0;
    if (open1) {
      let r2 = rr + dr;
      let c2x = cc + dc;
      while (r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] === p && g1 < 4) {
        g1++;
        r2 += dr;
        c2x += dc;
      }
      if (g1 > 0) {
        gopen1 = r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] === 0 ? 1 : 0;
      }
    }

    let c2 = 0;
    rr = r - dr;
    cc = c - dc;
    while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p && c2 < 4) {
      c2++;
      rr -= dr;
      cc -= dc;
    }
    const open2 = rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === 0 ? 1 : 0;
    let g2 = 0;
    let gopen2 = 0;
    if (open2) {
      let r2 = rr - dr;
      let c2x = cc - dc;
      while (r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] === p && g2 < 4) {
        g2++;
        r2 -= dr;
        c2x -= dc;
      }
      if (g2 > 0) {
        gopen2 = r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] === 0 ? 1 : 0;
      }
    }

    const len = 1 + c1 + c2;
    let s = 0.0;
    if (len >= 5) {
      s = 1.0;
    } else if (len === 4) {
      if (open1 && open2) s = 0.85;
      else if (open1 || open2) s = 0.58;
    } else if ((open1 && g1 > 0 && len + g1 >= 4) || (open2 && g2 > 0 && len + g2 >= 4)) {
      s = 0.55;
    } else if (len === 3) {
      if (open1 && open2) s = 0.42;
      else if (open1 || open2) s = 0.16;
    } else if (
      (open1 && open2 && g1 > 0 && gopen1 && len + g1 === 3) ||
      (open1 && open2 && g2 > 0 && gopen2 && len + g2 === 3)
    ) {
      s = 0.38;
    } else if (len === 2) {
      if (open1 && open2) s = 0.14;
      else if (open1 || open2) s = 0.05;
    } else if (
      (open1 && open2 && g1 > 0 && gopen1 && len + g1 === 2) ||
      (open1 && open2 && g2 > 0 && gopen2 && len + g2 === 2)
    ) {
      s = 0.1;
    }

    if (s > max1) {
      max2 = max1;
      max1 = s;
    } else if (s > max2) {
      max2 = s;
    }
  }

  if (max1 >= 1.0) return 1.0;
  if (max1 >= 0.85) return 0.9;
  if (max1 >= 0.55 && max2 >= 0.55) return 0.88;
  if (max1 >= 0.55 && max2 >= 0.38) return 0.85;
  if (max1 >= 0.38 && max2 >= 0.38) return 0.78;
  const comb = max1 + 0.35 * max2;
  return comb > 0.72 ? 0.72 : comb;
}

// ---- Exact Official RIF Renju Forbidden Move Engine ----

function inBounds(r: number, c: number): boolean {
  return r >= 0 && r < BSIZE && c >= 0 && c < BSIZE;
}

function countLine(board: Uint8Array, r: number, c: number, dr: number, dc: number, p: number): number {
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

function isExactFive(board: Uint8Array, r: number, c: number, p: number): boolean {
  for (let d = 0; d < 4; d++) {
    if (countLine(board, r, c, DIRS[d][0], DIRS[d][1], p) === 5) return true;
  }
  return false;
}

function isOverline(board: Uint8Array, r: number, c: number, p: number): boolean {
  for (let d = 0; d < 4; d++) {
    if (countLine(board, r, c, DIRS[d][0], DIRS[d][1], p) >= 6) return true;
  }
  return false;
}

function makesExactFiveOnDir(board: Uint8Array, r: number, c: number, dr: number, dc: number): boolean {
  const idx = r * BSIZE + c;
  board[idx] = 1;
  const len = countLine(board, r, c, dr, dc, 1);
  board[idx] = 0;
  return len === 5;
}

function countFoursOnDir(
  board: Uint8Array,
  r: number,
  c: number,
  dr: number,
  dc: number
): { count: number; isLiveFour: boolean } {
  const fiveOffsets: number[] = [];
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
  const contLen = countLine(board, r, c, dr, dc, 1);
  if (contLen === 4 && fiveOffsets.length === 2 && Math.abs(fiveOffsets[1] - fiveOffsets[0]) === 5) {
    return { count: 1, isLiveFour: true };
  }
  return { count: 2, isLiveFour: false };
}

function hasTrueLiveThreeOnDir(
  board: Uint8Array,
  r: number,
  c: number,
  dr: number,
  dc: number,
  depth: number
): boolean {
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
      if (depth > 0) {
        board[nIdx] = 0;
        isValid = checkForbiddenMoveInternal(board, nIdx, depth - 1) === null;
      } else {
        isValid = true;
      }
    } else {
      board[nIdx] = 0;
    }
    if (board[nIdx] !== 0) board[nIdx] = 0;
    if (isValid) return true;
  }
  return false;
}

function checkForbiddenMoveInternal(board: Uint8Array, cell: number, depth: number): ForbiddenCode | null {
  if (cell < 0 || cell >= CELLS || board[cell] !== 0) return null;
  const r = (cell / BSIZE) | 0;
  const c = cell - r * BSIZE;
  board[cell] = 1;

  if (isExactFive(board, r, c, 1)) {
    board[cell] = 0;
    return null;
  }
  if (isOverline(board, r, c, 1)) {
    board[cell] = 0;
    return 'overline';
  }
  let totalFours = 0;
  for (let d = 0; d < 4; d++) {
    totalFours += countFoursOnDir(board, r, c, DIRS[d][0], DIRS[d][1]).count;
    if (totalFours >= 2) {
      board[cell] = 0;
      return 'double_four';
    }
  }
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

export function checkForbiddenMove(board: Uint8Array, cell: number): ForbiddenCode | null {
  return checkForbiddenMoveInternal(board, cell, 3);
}

export function forbiddenLabel(code: ForbiddenCode | null): string {
  if (code === 'overline') return '长连禁手（六连及以上）';
  if (code === 'double_four') return '四四禁手（双冲四）';
  if (code === 'double_three') return '三三禁手（双活三）';
  return '';
}

export function getAllForbiddenMoves(board: Uint8Array): Map<number, ForbiddenCode> {
  const map = new Map<number, ForbiddenCode>();
  for (let i = 0; i < CELLS; i++) {
    if (board[i] !== 0) continue;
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
        if (board[off + nc] === 1) {
          nearB = true;
          break;
        }
      }
    }
    if (!nearB) continue;
    const reason = checkForbiddenMove(board, i);
    if (reason) map.set(i, reason);
  }
  return map;
}

export function checkWinAt(board: Uint8Array, move: number, player: number, renjuMode: boolean): boolean {
  if (move < 0 || move >= CELLS) return false;
  const r = (move / BSIZE) | 0;
  const c = move - r * BSIZE;
  for (let d = 0; d < 4; d++) {
    const len = countLine(board, r, c, DIRS[d][0], DIRS[d][1], player);
    if (renjuMode && player === 1) {
      if (len === 5) return true;
    } else if (len >= 5) {
      return true;
    }
  }
  return false;
}

export function findWinLine(board: Uint8Array, move: number, player: number, renjuMode: boolean): number[] | null {
  if (move < 0 || move >= CELLS) return null;
  const r = (move / BSIZE) | 0;
  const c = move - r * BSIZE;
  for (let d = 0; d < 4; d++) {
    const dr = DIRS[d][0];
    const dc = DIRS[d][1];
    const line: number[] = [move];
    let rr = r + dr;
    let cc = c + dc;
    while (inBounds(rr, cc) && board[rr * BSIZE + cc] === player) {
      line.push(rr * BSIZE + cc);
      rr += dr;
      cc += dc;
    }
    rr = r - dr;
    cc = c - dc;
    while (inBounds(rr, cc) && board[rr * BSIZE + cc] === player) {
      line.unshift(rr * BSIZE + cc);
      rr -= dr;
      cc -= dc;
    }
    if (renjuMode && player === 1) {
      if (line.length === 5) return line;
    } else if (line.length >= 5) {
      return line;
    }
  }
  return null;
}

// ---- Pure-JS Base64 & IEEE-754 Float16 Decoder (100% Lynx / MiniProgram / H5 portable) ----

const B64_LOOKUP = new Int16Array(128);
B64_LOOKUP.fill(-1);
(function initB64() {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (let i = 0; i < chars.length; i++) {
    B64_LOOKUP[chars.charCodeAt(i)] = i;
  }
})();

function decodeBase64ToBytes(b64: string): Uint8Array {
  const len = b64.length;
  let pad = 0;
  if (len >= 2 && b64.charCodeAt(len - 1) === 61) pad++;
  if (len >= 2 && b64.charCodeAt(len - 2) === 61) pad++;
  const outLen = ((len * 3) >> 2) - pad;
  const bytes = new Uint8Array(outLen);
  let p = 0;
  for (let i = 0; i < len; i += 4) {
    const a = B64_LOOKUP[b64.charCodeAt(i) & 127];
    const b = B64_LOOKUP[b64.charCodeAt(i + 1) & 127];
    const c = i + 2 < len ? B64_LOOKUP[b64.charCodeAt(i + 2) & 127] : -1;
    const d = i + 3 < len ? B64_LOOKUP[b64.charCodeAt(i + 3) & 127] : -1;
    const triple = ((a & 63) << 18) | ((b & 63) << 12) | (((c >= 0 ? c : 0) & 63) << 6) | ((d >= 0 ? d : 0) & 63);
    if (p < outLen) bytes[p++] = (triple >> 16) & 255;
    if (p < outLen) bytes[p++] = (triple >> 8) & 255;
    if (p < outLen) bytes[p++] = triple & 255;
  }
  return bytes;
}

let f16TableCache: Float32Array | null = null;
function getF16Table(): Float32Array {
  if (f16TableCache) return f16TableCache;
  const tbl = new Float32Array(65536);
  const u32 = new Uint32Array(1);
  const f32 = new Float32Array(u32.buffer);
  for (let h = 0; h < 65536; h++) {
    const s = (h >>> 15) & 1;
    let e = (h >>> 10) & 0x1f;
    let m = h & 0x3ff;
    if (e === 0) {
      if (m === 0) {
        u32[0] = s << 31;
      } else {
        e = 1;
        while ((m & 0x400) === 0) {
          m <<= 1;
          e--;
        }
        m &= 0x3ff;
        u32[0] = (s << 31) | ((e + 112) << 23) | (m << 13);
      }
    } else if (e === 31) {
      u32[0] = (s << 31) | (0xff << 23) | (m << 13);
    } else {
      u32[0] = (s << 31) | ((e + 112) << 23) | (m << 13);
    }
    tbl[h] = f32[0];
  }
  f16TableCache = tbl;
  return tbl;
}

// ---- Neural Network Inference (Exact GomokuMasterNet-AZ-v2, 154,826 params) ----

interface ResBlockWeights {
  dwW: Float32Array;
  dwB: Float32Array;
  pw1W: Float32Array;
  pw1B: Float32Array;
  se1W: Float32Array;
  se1B: Float32Array;
  se2W: Float32Array;
  se2B: Float32Array;
  pw2W: Float32Array;
  pw2B: Float32Array;
}

function extractFeatures(board: Uint8Array, currentPlayer: number, lastMove: number, out: Float32Array): void {
  const opp = currentPlayer === 1 ? 2 : 1;
  const colorVal = currentPlayer === 1 ? 1.0 : 0.0;
  const off1 = CELLS;
  const off2 = 2 * CELLS;
  const off3 = 3 * CELLS;
  const off4 = 4 * CELLS;
  const off5 = 5 * CELLS;

  for (let i = 0; i < CELLS; i++) {
    const v = board[i];
    out[i] = v === currentPlayer ? 1.0 : 0.0;
    out[off1 + i] = v === opp ? 1.0 : 0.0;
    out[off2 + i] = i === lastMove ? 1.0 : 0.0;
    out[off3 + i] = colorVal;
    if (v === 0) {
      const r = (i / BSIZE) | 0;
      const c = i - r * BSIZE;
      out[off4 + i] = evalCellThreat(board, r, c, currentPlayer);
      out[off5 + i] = evalCellThreat(board, r, c, opp);
    } else {
      out[off4 + i] = 0.0;
      out[off5 + i] = 0.0;
    }
  }
}

export class GomokuMasterNetV2 {
  loaded = false;
  paramCount = 0;
  inCh = 6;
  ch = 64;
  mid = 104;
  seHid = 24;
  numBlocks = 7;

  private stemW!: Float32Array;
  private stemB!: Float32Array;
  private blocks: ResBlockWeights[] = [];
  private pol1W!: Float32Array;
  private pol1B!: Float32Array;
  private pol2W!: Float32Array;
  private pol2B!: Float32Array;
  private val1W!: Float32Array;
  private val1B!: Float32Array;
  private vfc1W!: Float32Array;
  private vfc1B!: Float32Array;
  private vfc2W!: Float32Array;
  private vfc2B!: Float32Array;

  private feat!: Float32Array;
  private cur!: Float32Array;
  private tmpC!: Float32Array;
  private tmpM!: Float32Array;
  private p16!: Float32Array;
  private v16!: Float32Array;
  private seAvg!: Float32Array;
  private seH!: Float32Array;
  private logits!: Float32Array;
  private vcat!: Float32Array;
  private vhid!: Float32Array;

  loadFromBase64(b64: string): this {
    if (this.loaded) return this;
    const bytes = decodeBase64ToBytes(b64);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = dv.getInt32(0, true);
    if (magic !== 0x314b4d47) {
      throw new Error(`Invalid GMK1 header: 0x${(magic >>> 0).toString(16)}`);
    }
    const dtype = dv.getInt32(8, true);
    this.inCh = dv.getInt32(12, true);
    this.ch = dv.getInt32(16, true);
    this.mid = dv.getInt32(20, true);
    this.seHid = dv.getInt32(24, true);
    this.numBlocks = dv.getInt32(28, true);

    const nParams =
      this.ch * this.inCh * 25 +
      this.ch +
      this.numBlocks *
        (this.ch * 25 +
          this.ch +
          this.mid * this.ch +
          this.mid +
          this.seHid * this.mid +
          this.seHid +
          this.mid * this.seHid +
          this.mid +
          this.ch * this.mid +
          this.ch) +
      16 * this.ch +
      16 +
      16 * 9 +
      1 +
      16 * this.ch +
      16 +
      32 * 32 +
      32 +
      32 +
      1;

    this.paramCount = nParams;
    const weights = new Float32Array(nParams);
    if (dtype === 0) {
      weights.set(new Float32Array(bytes.buffer, bytes.byteOffset + 32, nParams));
    } else {
      const f16 = getF16Table();
      const u16 = new Uint16Array(bytes.buffer, bytes.byteOffset + 32, nParams);
      for (let i = 0; i < nParams; i++) weights[i] = f16[u16[i]];
    }

    let off = 0;
    const take = (n: number): Float32Array => {
      const sub = weights.subarray(off, off + n);
      off += n;
      return sub;
    };

    this.stemW = take(this.ch * this.inCh * 25);
    this.stemB = take(this.ch);
    this.blocks = [];
    for (let b = 0; b < this.numBlocks; b++) {
      this.blocks.push({
        dwW: take(this.ch * 25),
        dwB: take(this.ch),
        pw1W: take(this.mid * this.ch),
        pw1B: take(this.mid),
        se1W: take(this.seHid * this.mid),
        se1B: take(this.seHid),
        se2W: take(this.mid * this.seHid),
        se2B: take(this.mid),
        pw2W: take(this.ch * this.mid),
        pw2B: take(this.ch),
      });
    }
    this.pol1W = take(16 * this.ch);
    this.pol1B = take(16);
    this.pol2W = take(16 * 9);
    this.pol2B = take(1);
    this.val1W = take(16 * this.ch);
    this.val1B = take(16);
    this.vfc1W = take(32 * 32);
    this.vfc1B = take(32);
    this.vfc2W = take(32);
    this.vfc2B = take(1);

    this.feat = new Float32Array(this.inCh * CELLS);
    this.cur = new Float32Array(this.ch * CELLS);
    this.tmpC = new Float32Array(this.ch * CELLS);
    this.tmpM = new Float32Array(this.mid * CELLS);
    this.p16 = new Float32Array(16 * CELLS);
    this.v16 = new Float32Array(16 * CELLS);
    this.seAvg = new Float32Array(this.mid);
    this.seH = new Float32Array(this.seHid);
    this.logits = new Float32Array(CELLS);
    this.vcat = new Float32Array(32);
    this.vhid = new Float32Array(32);

    this.loaded = true;
    return this;
  }

  forward(board: Uint8Array, currentPlayer: number, lastMove: number, outProbs: Float32Array): number {
    const inCh = this.inCh;
    const ch = this.ch;
    const mid = this.mid;
    const seHid = this.seHid;
    const feat = this.feat;
    const cur = this.cur;
    const tmpC = this.tmpC;
    const tmpM = this.tmpM;

    extractFeatures(board, currentPlayer, lastMove, feat);

    const stemW = this.stemW;
    const stemB = this.stemB;
    for (let oc = 0; oc < ch; oc++) {
      const dstOff = oc * CELLS;
      const bias = stemB[oc];
      for (let i = 0; i < CELLS; i++) cur[dstOff + i] = bias;

      for (let ic = 0; ic < inCh; ic++) {
        const srcOff = ic * CELLS;
        const kwOff = (oc * inCh + ic) * 25;
        for (let r = 0; r < BSIZE; r++) {
          const kr0 = r < 2 ? 2 - r : 0;
          const kr1 = r > 12 ? 16 - r : 4;
          const rBase = r * BSIZE;
          for (let c = 0; c < BSIZE; c++) {
            let sum = 0.0;
            const kc0 = c < 2 ? 2 - c : 0;
            const kc1 = c > 12 ? 16 - c : 4;
            for (let kr = kr0; kr <= kr1; kr++) {
              const sRow = srcOff + (r + kr - 2) * BSIZE + (c - 2);
              const kRow = kwOff + kr * 5;
              for (let kc = kc0; kc <= kc1; kc++) {
                sum += feat[sRow + kc] * stemW[kRow + kc];
              }
            }
            cur[dstOff + rBase + c] += sum;
          }
        }
      }
      for (let i = 0; i < CELLS; i++) {
        if (cur[dstOff + i] < 0.0) cur[dstOff + i] = 0.0;
      }
    }

    const invCells = 1.0 / CELLS;
    for (let b = 0; b < this.numBlocks; b++) {
      const blk = this.blocks[b];
      const dwW = blk.dwW;
      const dwB = blk.dwB;

      for (let ci = 0; ci < ch; ci++) {
        const srcOff = ci * CELLS;
        const kwOff = ci * 25;
        const bias = dwB[ci];
        for (let r = 0; r < BSIZE; r++) {
          const kr0 = r < 2 ? 2 - r : 0;
          const kr1 = r > 12 ? 16 - r : 4;
          const rBase = r * BSIZE;
          for (let c = 0; c < BSIZE; c++) {
            let sum = bias;
            const kc0 = c < 2 ? 2 - c : 0;
            const kc1 = c > 12 ? 16 - c : 4;
            for (let kr = kr0; kr <= kr1; kr++) {
              const sRow = srcOff + (r + kr - 2) * BSIZE + (c - 2);
              const kRow = kwOff + kr * 5;
              for (let kc = kc0; kc <= kc1; kc++) {
                sum += cur[sRow + kc] * dwW[kRow + kc];
              }
            }
            tmpC[srcOff + rBase + c] = sum > 0.0 ? sum : 0.0;
          }
        }
      }

      const pw1W = blk.pw1W;
      const pw1B = blk.pw1B;
      const seAvg = this.seAvg;
      for (let oc = 0; oc < mid; oc++) {
        const dstOff = oc * CELLS;
        const bias = pw1B[oc];
        for (let i = 0; i < CELLS; i++) tmpM[dstOff + i] = bias;
        const wBase = oc * ch;
        for (let ic = 0; ic < ch; ic++) {
          const w = pw1W[wBase + ic];
          const srcOff = ic * CELLS;
          for (let i = 0; i < CELLS; i++) tmpM[dstOff + i] += w * tmpC[srcOff + i];
        }
        let avg = 0.0;
        for (let i = 0; i < CELLS; i++) {
          const v = tmpM[dstOff + i];
          if (v > 0.0) avg += v;
          else tmpM[dstOff + i] = 0.0;
        }
        seAvg[oc] = avg * invCells;
      }

      const se1W = blk.se1W;
      const se1B = blk.se1B;
      const se2W = blk.se2W;
      const se2B = blk.se2B;
      const seH = this.seH;
      for (let h = 0; h < seHid; h++) {
        let s = se1B[h];
        const wBase = h * mid;
        for (let m = 0; m < mid; m++) s += se1W[wBase + m] * seAvg[m];
        seH[h] = s > 0.0 ? s : 0.0;
      }
      for (let m = 0; m < mid; m++) {
        let s = se2B[m];
        const wBase = m * seHid;
        for (let h = 0; h < seHid; h++) s += se2W[wBase + h] * seH[h];
        const gate = 1.0 / (1.0 + Math.exp(-s));
        const dstOff = m * CELLS;
        for (let i = 0; i < CELLS; i++) tmpM[dstOff + i] *= gate;
      }

      const pw2W = blk.pw2W;
      const pw2B = blk.pw2B;
      for (let oc = 0; oc < ch; oc++) {
        const dstOff = oc * CELLS;
        const bias = pw2B[oc];
        for (let i = 0; i < CELLS; i++) tmpC[dstOff + i] = bias;
        const wBase = oc * mid;
        for (let ic = 0; ic < mid; ic++) {
          const w = pw2W[wBase + ic];
          const srcOff = ic * CELLS;
          for (let i = 0; i < CELLS; i++) tmpC[dstOff + i] += w * tmpM[srcOff + i];
        }
        for (let i = 0; i < CELLS; i++) {
          const v = cur[dstOff + i] + tmpC[dstOff + i];
          cur[dstOff + i] = v > 0.0 ? v : 0.0;
        }
      }
    }

    // Policy head
    const p16 = this.p16;
    const pol1W = this.pol1W;
    const pol1B = this.pol1B;
    for (let oc = 0; oc < 16; oc++) {
      const dstOff = oc * CELLS;
      const bias = pol1B[oc];
      for (let i = 0; i < CELLS; i++) p16[dstOff + i] = bias;
      const wBase = oc * ch;
      for (let ic = 0; ic < ch; ic++) {
        const w = pol1W[wBase + ic];
        const srcOff = ic * CELLS;
        for (let i = 0; i < CELLS; i++) p16[dstOff + i] += w * cur[srcOff + i];
      }
      for (let i = 0; i < CELLS; i++) {
        if (p16[dstOff + i] < 0.0) p16[dstOff + i] = 0.0;
      }
    }

    const pol2W = this.pol2W;
    const pol2B0 = this.pol2B[0];
    const logits = this.logits;
    let maxLogit = -1e30;
    for (let r = 0; r < BSIZE; r++) {
      const rBase = r * BSIZE;
      for (let c = 0; c < BSIZE; c++) {
        const idx = rBase + c;
        if (board[idx] !== 0) {
          logits[idx] = -1e30;
          continue;
        }
        let sum = pol2B0;
        for (let ic = 0; ic < 16; ic++) {
          const srcOff = ic * CELLS;
          const kwOff = ic * 9;
          for (let kr = 0; kr < 3; kr++) {
            const sr = r + kr - 1;
            if (sr < 0 || sr >= BSIZE) continue;
            const srOff = srcOff + sr * BSIZE;
            const kRow = kwOff + kr * 3;
            for (let kc = 0; kc < 3; kc++) {
              const sc = c + kc - 1;
              if (sc < 0 || sc >= BSIZE) continue;
              sum += p16[srOff + sc] * pol2W[kRow + kc];
            }
          }
        }
        logits[idx] = sum;
        if (sum > maxLogit) maxLogit = sum;
      }
    }

    let sumExp = 0.0;
    for (let i = 0; i < CELLS; i++) {
      if (board[i] === 0) {
        const e = Math.exp(logits[i] - maxLogit);
        outProbs[i] = e;
        sumExp += e;
      } else {
        outProbs[i] = 0.0;
      }
    }
    if (sumExp > 0.0) {
      const inv = 1.0 / sumExp;
      for (let i = 0; i < CELLS; i++) outProbs[i] *= inv;
    }

    // Value head
    const v16 = this.v16;
    const val1W = this.val1W;
    const val1B = this.val1B;
    const vcat = this.vcat;
    for (let oc = 0; oc < 16; oc++) {
      const dstOff = oc * CELLS;
      const bias = val1B[oc];
      for (let i = 0; i < CELLS; i++) v16[dstOff + i] = bias;
      const wBase = oc * ch;
      for (let ic = 0; ic < ch; ic++) {
        const w = val1W[wBase + ic];
        const srcOff = ic * CELLS;
        for (let i = 0; i < CELLS; i++) v16[dstOff + i] += w * cur[srcOff + i];
      }
      let avg = 0.0;
      let mx = 0.0;
      for (let i = 0; i < CELLS; i++) {
        const v = v16[dstOff + i] > 0.0 ? v16[dstOff + i] : 0.0;
        avg += v;
        if (v > mx) mx = v;
      }
      vcat[oc] = avg * invCells;
      vcat[16 + oc] = mx;
    }

    const vfc1W = this.vfc1W;
    const vfc1B = this.vfc1B;
    const vhid = this.vhid;
    for (let h = 0; h < 32; h++) {
      let s = vfc1B[h];
      const wBase = h * 32;
      for (let j = 0; j < 32; j++) s += vfc1W[wBase + j] * vcat[j];
      vhid[h] = s > 0.0 ? s : 0.0;
    }
    let vout = this.vfc2B[0];
    const vfc2W = this.vfc2W;
    for (let h = 0; h < 32; h++) vout += vfc2W[h] * vhid[h];
    return Math.tanh(vout);
  }
}

// ---- Zobrist Hashing & Tactical VCF/VCT ----

const ZOB_HI = new Uint32Array(CELLS * 4);
const ZOB_LO = new Uint32Array(CELLS * 4);
const ZOB_TURN_HI = 0x9e3779b9;
const ZOB_TURN_LO = 0x85ebca6b;

(function initZobrist() {
  let s1 = 0x243f6a88;
  let s2 = 0x85a308d3;
  const next32 = (): number => {
    s1 = (Math.imul(s1 ^ (s1 >>> 15), 0x2c1b3c6d) + 0x1234567) >>> 0;
    s2 = (Math.imul(s2 ^ (s2 >>> 13), 0x297a2d39) + 0x7654321) >>> 0;
    return (s1 ^ s2) >>> 0;
  };
  for (let i = 0; i < CELLS * 4; i++) {
    ZOB_HI[i] = next32();
    ZOB_LO[i] = next32();
  }
})();

function hashBoard(board: Uint8Array, player: number): number {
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

const ZOB_DEPTH_HI = new Uint32Array(20);
const ZOB_DEPTH_LO = new Uint32Array(20);
(function initDepthZobrist() {
  let s = 0x517cc1b7;
  for (let d = 0; d < 20; d++) {
    s = (Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0;
    ZOB_DEPTH_HI[d] = s;
    s = (Math.imul(s ^ (s >>> 13), 0x297a2d39) + 0x85ebca6b) >>> 0;
    ZOB_DEPTH_LO[d] = s;
  }
})();

/** Exact 53-bit integer hash (strictly < Number.MAX_SAFE_INTEGER, zero float precision loss). */
function hashBoardSafe(board: Uint8Array, attacker: number, depth: number): number {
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

function getActiveBounds(board: Uint8Array): [number, number, number, number] {
  let rMin = 14;
  let rMax = 0;
  let cMin = 14;
  let cMax = 0;
  let any = false;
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

function hasNeighborOf(board: Uint8Array, r: number, c: number, p: number): boolean {
  for (let d = 0; d < 4; d++) {
    const dr = DIRS[d][0];
    const dc = DIRS[d][1];
    let rr = r + dr;
    let cc = c + dc;
    if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
    rr = r - dr;
    cc = c - dc;
    if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
    rr = r + dr * 2;
    cc = c + dc * 2;
    if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
    rr = r - dr * 2;
    cc = c - dc * 2;
    if (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] === p) return true;
  }
  return false;
}

function isForbiddenFor(board: Uint8Array, cell: number, player: number, renjuMode: boolean): boolean {
  if (!renjuMode || player !== 1) return false;
  return checkForbiddenMove(board, cell) !== null;
}

function findImmediateWins(board: Uint8Array, p: number, renjuMode: boolean): number[] {
  const wins: number[] = [];
  const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
  for (let r = rMin; r <= rMax; r++) {
    const rOff = r * BSIZE;
    for (let c = cMin; c <= cMax; c++) {
      const i = rOff + c;
      if (board[i] !== 0) continue;
      if (!hasNeighborOf(board, r, c, p)) continue;
      if (evalCellThreat(board, r, c, p) >= 1.0) {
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

interface ThreatSearchState {
  nodes: number;
  visited: number;
  deadlineMs?: number;
  failed?: Set<number>;
}

function vcfSearch(
  board: Uint8Array,
  attacker: number,
  depth: number,
  state: ThreatSearchState,
  renjuMode: boolean
): number {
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

  const cands: number[] = [];
  if (defWin >= 0) {
    if (isForbiddenFor(board, defWin, attacker, renjuMode)) return -1;
    const t = evalCellThreat(board, (defWin / BSIZE) | 0, defWin % BSIZE, attacker);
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
        const t = evalCellThreat(board, r, c, attacker);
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
        won = true;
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

function vctSearch(
  board: Uint8Array,
  attacker: number,
  depth: number,
  state: ThreatSearchState,
  renjuMode: boolean
): number {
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
    const sub: ThreatSearchState = {
      nodes: vcfBudget,
      visited: 0,
      deadlineMs: state.deadlineMs,
    };
    const vcfMv = vcfSearch(board, attacker, Math.min(depth + 3, 12), sub, renjuMode);
    state.nodes -= sub.visited;
    state.visited += sub.visited;
    if (vcfMv >= 0) return vcfMv;
  }
  if (depth <= 1 || state.nodes <= 0) return -1;

  const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
  const threats: Array<[number, number]> = [];
  if (defWin >= 0) {
    if (isForbiddenFor(board, defWin, attacker, renjuMode)) return -1;
    const t = evalCellThreat(board, (defWin / BSIZE) | 0, defWin % BSIZE, attacker);
    if (t >= 0.38) threats.push([t, defWin]);
    else return -1;
  } else {
    for (let r = rMin; r <= rMax; r++) {
      const rOff = r * BSIZE;
      for (let c = cMin; c <= cMax; c++) {
        const i = rOff + c;
        if (board[i] !== 0) continue;
        if (!hasNeighborOf(board, r, c, attacker)) continue;
        const t = evalCellThreat(board, r, c, attacker);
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
        return mv;
      }
      board[blk] = defender;
      const won = vctSearch(board, attacker, depth - 1, state, renjuMode) >= 0;
      board[blk] = 0;
      board[mv] = 0;
      if (won) return mv;
      continue;
    }

    if (depth >= 3 && tScore >= 0.38) {
      // CRITICAL SOUNDNESS: before treating a live-3 as a forced VCT, verify defender has NO counter-VCF kill!
      const defVcfBudget = Math.min(state.nodes, 160);
      if (defVcfBudget > 8) {
        const defSub: ThreatSearchState = {
          nodes: defVcfBudget,
          visited: 0,
          deadlineMs: state.deadlineMs,
        };
        const defCounterVcf = vcfSearch(board, defender, 8, defSub, renjuMode);
        state.nodes -= defSub.visited;
        state.visited += defSub.visited;
        if (defCounterVcf >= 0) {
          board[mv] = 0;
          continue;
        }
      }

      // Collect ALL valid defenses against attacker's live-3 (blocking squares + outer ends + defender counter-4s)
      const attKillers = findUrgentKillers(board, attacker, renjuMode);
      if (attKillers.length === 0) {
        board[mv] = 0;
        continue;
      }
      let defHasLive4 = false;
      const replySet = new Set<number>();
      for (let q = 0; q < attKillers.length; q++) {
        const kc = attKillers[q];
        replySet.add(kc);
        const kr = (kc / BSIZE) | 0;
        const kl = kc - kr * BSIZE;
        for (let d = 0; d < 4; d++) {
          const dr = DIRS[d][0];
          const dc = DIRS[d][1];
          let attOnLine = 0;
          for (let step = -4; step <= 4; step++) {
            if (step === 0) continue;
            const nr = kr + dr * step;
            const nc = kl + dc * step;
            if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE && board[nr * BSIZE + nc] === attacker) attOnLine++;
          }
          if (attOnLine >= 2) {
            for (let step = -4; step <= 4; step++) {
              const nr = kr + dr * step;
              const nc = kl + dc * step;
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
          const dt = evalCellThreat(board, r, c, defender);
          if (dt >= 0.9 && !isForbiddenFor(board, i, defender, renjuMode)) {
            defHasLive4 = true;
            break;
          }
          if (dt >= 0.55 && !isForbiddenFor(board, i, defender, renjuMode)) {
            replySet.add(i);
          }
        }
        if (defHasLive4) break;
      }

      const defReplies: number[] = [];
      replySet.forEach((i) => {
        if (board[i] === 0 && !isForbiddenFor(board, i, defender, renjuMode)) {
          defReplies.push(i);
        }
      });

      // Only claim sound VCT if defender has <= 8 legal blocking/counter-4 replies and ALL of them lose!
      if (!defHasLive4 && defReplies.length > 0 && defReplies.length <= 8) {
        let allDefeated = true;
        for (let j = 0; j < defReplies.length; j++) {
          if (state.nodes <= 0) {
            allDefeated = false;
            break;
          }
          const dmv = defReplies[j];
          board[dmv] = defender;
          const res = vctSearch(board, attacker, depth - 2, state, renjuMode);
          board[dmv] = 0;
          if (res < 0) {
            allDefeated = false;
            break;
          }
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

/**
 * Find all legal cells where `side` creates an immediate unstoppable killer on the next move:
 * live-4 (>= 0.90), double-four (>= 0.88), four-three (>= 0.85), or legal double-three (>= 0.78 when no forbidden moves).
 */
function findUrgentKillers(board: Uint8Array, side: number, renjuMode: boolean, includeDoubleThree = false): number[] {
  const kills: number[] = [];
  const allowD3 = includeDoubleThree && (!renjuMode || side === 2);
  const thresh = allowD3 ? 0.78 : 0.85;
  const [rMin, rMax, cMin, cMax] = getActiveBounds(board);
  for (let r = rMin; r <= rMax; r++) {
    const rOff = r * BSIZE;
    for (let c = cMin; c <= cMax; c++) {
      const i = rOff + c;
      if (board[i] !== 0) continue;
      if (!hasNeighborOf(board, r, c, side)) continue;
      if (evalCellThreat(board, r, c, side) >= thresh && !isForbiddenFor(board, i, side, renjuMode)) {
        kills.push(i);
      }
    }
  }
  return kills;
}

/**
 * Exact tactical live-3 / four-three / double-four refutation generator.
 * Returns every legal move for `player` that genuinely neutralizes ALL of `opp`'s
 * immediate >= 0.85 threats (including blocking endpoints, jump-3 gaps, outer ends,
 * and counter sleep-4 forcing moves).
 */
function findLiveThreeRefutations(
  board: Uint8Array,
  player: number,
  opp: number,
  renjuMode: boolean,
  oppKillers: number[]
): number[] {
  const candSet = new Set<number>();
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
        const nr = kr + dr * step;
        const nc = kc + dc * step;
        if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE && board[nr * BSIZE + nc] === opp) {
          oppOnLine++;
        }
      }
      if (oppOnLine >= 2) {
        for (let step = -4; step <= 4; step++) {
          const nr = kr + dr * step;
          const nc = kc + dc * step;
          if (nr >= 0 && nr < BSIZE && nc >= 0 && nc < BSIZE) {
            const idx = nr * BSIZE + nc;
            if (board[idx] === 0) candSet.add(idx);
          }
        }
      }
    }
  }
  // Counter sleep-4 forcing moves by `player` can disrupt opponent's live-3!
  for (let i = 0; i < CELLS; i++) {
    if (board[i] !== 0) continue;
    const r = (i / BSIZE) | 0;
    const c = i - r * BSIZE;
    if (evalCellThreat(board, r, c, player) >= 0.55) {
      candSet.add(i);
    }
  }

  const safeDefs: number[] = [];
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
          findUrgentKillers(board, opp, renjuMode).length === 0;
        board[blk] = 0;
      }
    } else {
      safe =
        findImmediateWins(board, opp, renjuMode).length === 0 &&
        findUrgentKillers(board, opp, renjuMode).length === 0;
    }
    board[mv] = 0;
    if (safe) safeDefs.push(mv);
  });
  return safeDefs;
}

// ---- Precomputed D4 Symmetry Table for 26-Opening Pro Defense Book ----

const BOOK_SYM: number[][] = Array.from({ length: 8 }, (_, sym) => {
  const arr = new Array<number>(CELLS);
  for (let cell = 0; cell < CELLS; cell++) {
    let r = (cell / BSIZE) | 0;
    let c = cell - r * BSIZE;
    const rot = sym & 3;
    const flip = (sym >> 2) & 1;
    if (flip) c = BSIZE - 1 - c;
    for (let k = 0; k < rot; k++) {
      const nr = c;
      const nc = BSIZE - 1 - r;
      r = nr;
      c = nc;
    }
    arr[cell] = r * BSIZE + c;
  }
  return arr;
});

const BOOK_INV_SYM: number[] = Array.from({ length: 8 }, (_, s) => {
  for (let inv = 0; inv < 8; inv++) {
    let ok = true;
    for (let i = 0; i < CELLS; i++) {
      if (BOOK_SYM[inv][BOOK_SYM[s][i]] !== i) {
        ok = false;
        break;
      }
    }
    if (ok) return inv;
  }
  return 0;
});

function lookupProOpeningBook(
  board: Uint8Array,
  player: Player,
  renjuMode: boolean
): Array<{ move: number; winRate: number }> | null {
  const blacks: number[] = [];
  const whites: number[] = [];
  for (let i = 0; i < CELLS; i++) {
    if (board[i] === 1) blacks.push(i);
    else if (board[i] === 2) whites.push(i);
  }
  const total = blacks.length + whites.length;
  if (total < 1 || total > 9) return null;
  if ((total % 2 === 0 && player !== 1) || (total % 2 === 1 && player !== 2)) return null;

  // Support exact H8 center openings AND slightly shifted near-center openings (|dr|,|dc| <= 2)
  let dr = 0;
  let dc = 0;
  if (board[112] !== 1) {
    if (total > 3 || blacks.length === 0) return null;
    const anchor = blacks[0];
    dr = 7 - ((anchor / BSIZE) | 0);
    dc = 7 - (anchor % BSIZE);
    if (Math.abs(dr) > 2 || Math.abs(dc) > 2) return null;
    for (const cell of [...blacks, ...whites]) {
      const nr = ((cell / BSIZE) | 0) + dr;
      const nc = (cell % BSIZE) + dc;
      if (nr < 1 || nr > 13 || nc < 1 || nc > 13) return null;
    }
  }

  const shiftedB = dr === 0 && dc === 0 ? blacks : blacks.map((x) => (((x / BSIZE) | 0) + dr) * BSIZE + (x % BSIZE) + dc);
  const shiftedW = dr === 0 && dc === 0 ? whites : whites.map((x) => (((x / BSIZE) | 0) + dr) * BSIZE + (x % BSIZE) + dc);

  let bestKey = '';
  let bestSym = 0;
  let bestBs: number[] | null = null;
  let bestWs: number[] | null = null;

  for (let s = 0; s < 8; s++) {
    const tbl = BOOK_SYM[s];
    const bs = shiftedB.map((x) => tbl[x]).sort((a, b) => a - b);
    const ws = shiftedW.map((x) => tbl[x]).sort((a, b) => a - b);
    let smaller = bestBs === null;
    if (!smaller && bestBs && bestWs) {
      for (let i = 0; i < bs.length; i++) {
        if (bs[i] !== bestBs[i]) {
          smaller = bs[i] < bestBs[i];
          break;
        }
      }
      if (!smaller && bs.every((v, i) => v === bestBs![i])) {
        for (let i = 0; i < ws.length; i++) {
          if (ws[i] !== bestWs[i]) {
            smaller = ws[i] < bestWs[i];
            break;
          }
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
  bestKey = `${bestBs.join(',')}|${bestWs.join(',')}`;
  const packedArr = PRO_OPENING_BOOK[bestKey];
  if (!packedArr || packedArr.length === 0) return null;

  const invTbl = BOOK_SYM[BOOK_INV_SYM[bestSym]];
  const opp = player === 1 ? 2 : 1;
  const out: Array<{ move: number; winRate: number }> = [];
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
      findUrgentKillers(board, opp, renjuMode).length > 0;
    board[mv] = 0;
    if (!blunders) out.push({ move: mv, winRate: wrPct / 100 });
  }
  return out.length > 0 ? out : null;
}

function fastTacticalEval(
  board: Uint8Array,
  player: number,
  maxBranch: number,
  outCands: Array<[number, number]>,
  renjuMode: boolean
): number {
  const opp = player === 1 ? 2 : 1;
  outCands.length = 0;

  let rMin = 14;
  let rMax = 0;
  let cMin = 14;
  let cMax = 0;
  let any = false;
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
  const oppWins: number[] = [];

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
          if (board[nOff + nc] === 1 || board[nOff + nc] === 2) {
            near = true;
            break;
          }
        }
      }
      if (!near) continue;

      const atk = evalCellThreat(board, r, c, player);
      let def = evalCellThreat(board, r, c, opp);

      if (renjuMode && player === 1 && atk >= 0.38 && isForbiddenFor(board, idx, 1, true)) {
        continue;
      }
      // Critical RIF White intelligence: ignore Black's forbidden double-3 / double-4 / overline as "threats"!
      if (renjuMode && opp === 1 && def >= 0.75 && def < 1.0 && isForbiddenFor(board, idx, 1, true)) {
        def = 0.0;
      }

      if (atk >= 1.0) myWinCell = idx;
      if (def >= 1.0) oppWins.push(idx);

      if (atk > myBest) {
        mySec = myBest;
        myBest = atk;
      } else if (atk > mySec) {
        mySec = atk;
      }
      if (def > oppBest) {
        oppSec = oppBest;
        oppBest = def;
      } else if (def > oppSec) {
        oppSec = def;
      }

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

  let val: number;
  const allowMyD3 = !renjuMode || player === 2;
  const allowOppD3 = !renjuMode || opp === 2;
  if (myBest >= 0.9) val = 0.95;
  else if (myBest >= 0.85) val = 0.89;
  else if (oppBest >= 0.9) val = -0.9;
  else if (oppBest >= 0.85) val = -0.84;
  else if (allowMyD3 && myBest >= 0.78 && oppBest < 0.55) val = 0.82;
  else if (allowOppD3 && oppBest >= 0.78 && myBest < 0.55) val = -0.76;
  else {
    const diff = myBest * 1.25 + mySec * 0.45 - (oppBest * 1.18 + oppSec * 0.44) + 0.03;
    val = Math.tanh(diff * 2.2);
  }

  // If opponent threatens an immediate live-4 / 4-3 / double-4 (>=0.85) and we don't have >=0.85,
  // focus MCTS rollout branches on real blocks & counter-4s!
  if (myBest < 0.85 && oppBest >= 0.85) {
    let kept = 0;
    for (let i = 0; i < outCands.length; i++) {
      const idx = outCands[i][1];
      const r = (idx / BSIZE) | 0;
      const c = idx - r * BSIZE;
      const d = evalCellThreat(board, r, c, opp);
      const a = evalCellThreat(board, r, c, player);
      if (d >= 0.85) {
        outCands[i][0] += 5.0;
        kept++;
      } else if (a >= 0.55 || d >= 0.38) {
        outCands[i][0] += 2.6;
        kept++;
      } else {
        outCands[i][0] -= 3.5;
      }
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

export const CARD_PROFILES: Record<DifficultyKey, SearchProfile> = {
  easy: {
    targetSims: 360,
    maxNNEvals: 2,
    maxTimeMs: 420,
    cPuctInit: 2.25,
    fpuReduction: 0.14,
    maxBranchNN: 16,
    maxBranchFast: 10,
    useVCF: false,
    vcfDepth: 0,
    vcfNodes: 0,
    temperature: 1.05,
    earlyTempPlies: 200,
  },
  medium: {
    targetSims: 1800,
    maxNNEvals: 5,
    maxTimeMs: 780,
    cPuctInit: 1.65,
    fpuReduction: 0.22,
    maxBranchNN: 24,
    maxBranchFast: 14,
    useVCF: true,
    vcfDepth: 5,
    vcfNodes: 240,
    temperature: 0.28,
    earlyTempPlies: 6,
  },
  hard: {
    targetSims: 5200,
    maxNNEvals: 10,
    maxTimeMs: 1250,
    cPuctInit: 1.5,
    fpuReduction: 0.25,
    maxBranchNN: 28,
    maxBranchFast: 16,
    useVCF: true,
    vcfDepth: 12,
    vcfNodes: 2500,
    temperature: 0.0,
    earlyTempPlies: 0,
  },
};

export const LANDING_PROFILES: Record<DifficultyKey, SearchProfile> = {
  easy: {
    targetSims: 360,
    maxNNEvals: 3,
    maxTimeMs: 550,
    cPuctInit: 2.25,
    fpuReduction: 0.14,
    maxBranchNN: 16,
    maxBranchFast: 10,
    useVCF: false,
    vcfDepth: 0,
    vcfNodes: 0,
    temperature: 1.05,
    earlyTempPlies: 200,
  },
  medium: {
    targetSims: 4000,
    maxNNEvals: 10,
    maxTimeMs: 1300,
    cPuctInit: 1.65,
    fpuReduction: 0.22,
    maxBranchNN: 26,
    maxBranchFast: 14,
    useVCF: true,
    vcfDepth: 8,
    vcfNodes: 600,
    temperature: 0.28,
    earlyTempPlies: 6,
  },
  hard: {
    targetSims: 10000,
    maxNNEvals: 18,
    maxTimeMs: 2200,
    cPuctInit: 1.5,
    fpuReduction: 0.25,
    maxBranchNN: 32,
    maxBranchFast: 16,
    useVCF: true,
    vcfDepth: 14,
    vcfNodes: 3000,
    temperature: 0.0,
    earlyTempPlies: 0,
  },
};

class MCTSNode {
  move: number;
  parent: MCTSNode | null;
  prior: number;
  visits = 0;
  valueSum = 0.0;
  nnValue = 0.0;
  nnEvaluated = false;
  terminal = 0;
  children: MCTSNode[] | null = null;

  constructor(move: number, parent: MCTSNode | null, prior: number) {
    this.move = move;
    this.parent = parent;
    this.prior = prior;
  }
}

interface TTEntry {
  val: number;
  topPriors: Array<[number, number]>;
}

function yieldSearch(delayMs = 0): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, delayMs));
}

export class AlphaZeroGomokuEngine {
  readonly net = new GomokuMasterNetV2();
  private probsBuf = new Float32Array(CELLS);
  private simBoard = new Uint8Array(CELLS);
  private tmpCands: Array<[number, number]> = [];
  private transTable = new Map<number, TTEntry>();
  private maxTTSize = 2048;

  private root: MCTSNode | null = null;
  private rootHash = 0;
  private rootPlayer: Player = 1;
  private rootBoard = new Uint8Array(CELLS);
  renjuMode = true;

  ensureLoaded(): void {
    if (!this.net.loaded) {
      this.net.loadFromBase64(GOMOKU_V2_MODEL_B64);
    }
  }

  setRenjuMode(enabled: boolean): void {
    if (this.renjuMode !== enabled) {
      this.renjuMode = enabled;
      this.clearTree();
      this.transTable.clear();
    }
  }

  clearTree(): void {
    this.root = null;
    this.rootHash = 0;
  }

  private syncRoot(board: Uint8Array, player: Player, lastMove: number): void {
    const h = hashBoard(board, player);
    if (this.root && this.rootHash === h) return;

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
            this.rootBoard.set(board);
            return;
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
                this.rootBoard.set(board);
                return;
              }
            }
          }
        }
      }
    }

    this.root = new MCTSNode(lastMove, null, 1.0);
    this.rootHash = h;
    this.rootPlayer = player;
    this.rootBoard.set(board);
  }

  private evalNNWithTT(
    board: Uint8Array,
    player: number,
    lastMove: number,
    maxBranch: number,
    counters: { nnEvals: number }
  ): TTEntry {
    const h = hashBoard(board, player);
    const cached = this.transTable.get(h);
    if (cached) return cached;

    const nnVal = this.net.forward(board, player, lastMove, this.probsBuf);
    counters.nnEvals++;

    const opp = player === 1 ? 2 : 1;
    const renju = this.renjuMode;
    const blkList = findImmediateWins(board, opp, renju);
    const cands: Array<[number, number]> = [];
    if (blkList.length > 0) {
      for (let i = 0; i < blkList.length; i++) {
        if (!isForbiddenFor(board, blkList[i], player, renju)) {
          cands.push([this.probsBuf[blkList[i]] + 1e-4, blkList[i]]);
        }
      }
    }
    if (cands.length === 0) {
      let anyStone = false;
      for (let i = 0; i < CELLS; i++) {
        if (board[i] === 1 || board[i] === 2) {
          anyStone = true;
          break;
        }
      }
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
              if (board[nOff + nc] === 1 || board[nOff + nc] === 2) {
                near = true;
                break;
              }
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

    const entry: TTEntry = { val: nnVal, topPriors: cands };
    if (this.transTable.size >= this.maxTTSize) {
      const firstKey = this.transTable.keys().next().value;
      if (firstKey !== undefined) this.transTable.delete(firstKey);
    }
    this.transTable.set(h, entry);
    return entry;
  }

  private attachChildren(node: MCTSNode, priorsList: Array<[number, number]>, nnVal: number, isNN: boolean): void {
    node.nnValue = nnVal;
    node.nnEvaluated = isNN;
    const children: MCTSNode[] = new Array(priorsList.length);
    for (let i = 0; i < priorsList.length; i++) {
      children[i] = new MCTSNode(priorsList[i][1], node, priorsList[i][0]);
    }
    node.children = children;
  }

  private upgradeNodeWithNN(
    node: MCTSNode,
    board: Uint8Array,
    player: number,
    lastMove: number,
    maxBranch: number,
    counters: { nnEvals: number }
  ): void {
    const entry = this.evalNNWithTT(board, player, lastMove, maxBranch, counters);
    node.nnValue = entry.val;
    node.nnEvaluated = true;
    if (!node.children) {
      this.attachChildren(node, entry.topPriors, entry.val, true);
      return;
    }
    const pMap = new Map<number, number>();
    for (let i = 0; i < entry.topPriors.length; i++) {
      pMap.set(entry.topPriors[i][1], entry.topPriors[i][0]);
    }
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
      if (p >= 0.03 && node.children) {
        node.children.push(new MCTSNode(mv, node, p * 0.75));
        sum += p * 0.75;
      }
    });
    if (sum > 0) {
      for (let i = 0; i < node.children.length; i++) node.children[i].prior /= sum;
    }
  }

  private runSimBatch(
    root: MCTSNode,
    rootBoard: Uint8Array,
    rootPlayer: Player,
    rootLastMove: number,
    cfg: SearchProfile,
    numSims: number,
    stopAt: number,
    nnBudgetEnd: number,
    counters: { nnEvals: number; maxDepth: number }
  ): void {
    const simBoard = this.simBoard;
    for (let s = 0; s < numSims; s++) {
      simBoard.set(rootBoard);
      let cur = root;
      let player: number = rootPlayer;
      let lastMv = rootLastMove;
      let depth = 0;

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
          Date.now() < nnBudgetEnd &&
          cur.terminal === 0
        ) {
          this.upgradeNodeWithNN(cur, simBoard, player, lastMv, cfg.maxBranchNN, counters);
        }
      }

      if (depth > counters.maxDepth) counters.maxDepth = depth;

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
              Date.now() < nnBudgetEnd &&
              (depth <= 1 || (cur.parent !== null && cur.parent.visits >= 28));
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

      let v = leafVal;
      let node: MCTSNode | null = cur;
      while (node !== null) {
        node.visits++;
        node.valueSum += v;
        v = -v;
        node = node.parent;
      }
      // Finish one complete simulation even if a slow device has exhausted its budget.
      if (Date.now() >= stopAt) break;
    }
  }

  private buildCandidates(root: MCTSNode, cPuctInit: number, rootPlayer: Player, boardSize: BoardSize): CandidateMove[] {
    if (!root.children || root.children.length === 0) return [];
    const sqrtN = Math.sqrt(Math.max(1, root.visits));
    const cPuct = cPuctInit + Math.log((root.visits + 19652 + 1) / 19652);
    return root.children
      .map((ch) => {
        const q = ch.visits > 0 ? -ch.valueSum / ch.visits : root.nnValue;
        const u = (cPuct * ch.prior * sqrtN) / (1 + ch.visits);
        const ucb = q + u;
        const wr = Math.max(0, Math.min(1, (q + 1) * 0.5));
        return {
          cell: ch.move,
          alg: cellToAlg(ch.move, boardSize),
          visits: ch.visits,
          prior: ch.prior,
          q,
          u,
          ucb,
          winRate: wr,
          blackWinRate: rootPlayer === 1 ? wr : 1 - wr,
        };
      })
      .sort((a, b) => b.visits - a.visits || b.ucb - a.ucb)
      .slice(0, 6);
  }

  /**
   * Non-blocking async sliced AlphaZero V2 + MCTS-PUCT (UCB) + VCF/VCT search.
   * Yields cleanly between slices so mobile UI stays silky smooth and cancelable.
   */
  async searchAsync(opts: {
    board: Uint8Array;
    player: Player;
    lastMove: number;
    difficulty: DifficultyKey;
    boardSize: BoardSize;
    plyCount: number;
    profiles?: Record<DifficultyKey, SearchProfile>;
    isCancelled?: () => boolean;
    onProgress?: (prog: SearchProgress) => void;
  }): Promise<SearchResult | null> {
    const t0 = Date.now();
    const {
      board,
      player,
      lastMove,
      difficulty,
      boardSize,
      plyCount,
      isCancelled,
      onProgress,
    } = opts;
    const profileMap = opts.profiles ?? LANDING_PROFILES;
    const cfg = profileMap[difficulty] ?? profileMap.medium;
    const opp: Player = player === 1 ? 2 : 1;
    const renju = this.renjuMode && boardSize === 15;
    const rootBoardCopy = new Uint8Array(board);

    // Let the human move paint before loading the model or starting threat search.
    if (isCancelled?.()) return null;
    await yieldSearch(16);
    if (isCancelled?.()) return null;
    this.ensureLoaded();

    // 0. Empty board -> center Tengen H8
    let stoneCount = 0;
    for (let i = 0; i < CELLS; i++) if (rootBoardCopy[i] === 1 || rootBoardCopy[i] === 2) stoneCount++;
    if (stoneCount === 0) {
      const rootV = this.net.forward(rootBoardCopy, player, -1, this.probsBuf);
      const wr = (rootV + 1) * 0.5;
      const bwr = player === 1 ? wr : 1 - wr;
      return {
        bestMove: 112,
        winRate: wr,
        blackWinRate: bwr,
        sims: 1,
        ucbVisits: 1,
        nnEvals: 1,
        vcfNodes: 0,
        maxDepth: 1,
        elapsedMs: Date.now() - t0,
        reason: '天元开局',
        candidates: [
          {
            cell: 112,
            alg: cellToAlg(112, boardSize),
            visits: 1,
            prior: this.probsBuf[112] || 0.9,
            q: rootV,
            u: 0,
            ucb: rootV,
            winRate: wr,
            blackWinRate: bwr,
          },
        ],
      };
    }

    // 1. Immediate 5-in-a-row win
    const immWins = findImmediateWins(rootBoardCopy, player, renju);
    if (immWins.length > 0) {
      const mv = immWins[0];
      const bwr = player === 1 ? 1.0 : 0.0;
      return {
        bestMove: mv,
        winRate: 1.0,
        blackWinRate: bwr,
        sims: 1,
        ucbVisits: 1,
        nnEvals: 0,
        vcfNodes: 1,
        maxDepth: 1,
        elapsedMs: Date.now() - t0,
        reason: '五连绝杀',
        candidates: [
          {
            cell: mv,
            alg: cellToAlg(mv, boardSize),
            visits: 1,
            prior: 1.0,
            q: 1.0,
            u: 0,
            ucb: 1.0,
            winRate: 1.0,
            blackWinRate: bwr,
          },
        ],
      };
    }

    // 2. Immediate forced defense
    const immBlks = findImmediateWins(rootBoardCopy, opp, renju).filter(
      (m) => !isForbiddenFor(rootBoardCopy, m, player, renju)
    );
    if (immBlks.length > 0) {
      const rootV = this.net.forward(rootBoardCopy, player, lastMove, this.probsBuf);
      let bestBlk = immBlks[0];
      let bestP = -1;
      for (let i = 0; i < immBlks.length; i++) {
        if (this.probsBuf[immBlks[i]] > bestP) {
          bestP = this.probsBuf[immBlks[i]];
          bestBlk = immBlks[i];
        }
      }
      const wr = immBlks.length > 1 ? 0.02 : (rootV + 1) * 0.5;
      const bwr = player === 1 ? wr : 1 - wr;
      return {
        bestMove: bestBlk,
        winRate: wr,
        blackWinRate: bwr,
        sims: 1,
        ucbVisits: 1,
        nnEvals: 1,
        vcfNodes: 1,
        maxDepth: 1,
        elapsedMs: Date.now() - t0,
        reason: '必防冲四',
        candidates: [
          {
            cell: bestBlk,
            alg: cellToAlg(bestBlk, boardSize),
            visits: 1,
            prior: Math.max(0.5, bestP),
            q: rootV,
            u: 0,
            ucb: rootV,
            winRate: wr,
            blackWinRate: bwr,
          },
        ],
      };
    }

    // 2.5 Pure RIF 26-Opening Defense Book lookup (15x15 only: instant exact White-4 on Move 4; MCTS prior fusion on plies 4..9!)
    let bookCands: Array<{ move: number; winRate: number }> | null = null;
    if (boardSize === 15 && difficulty !== 'easy' && stoneCount >= 1 && stoneCount <= 9) {
      this.simBoard.set(rootBoardCopy);
      bookCands = lookupProOpeningBook(this.simBoard, player, renju);
      // On exact Move 4 (ply 3, White facing one of the 26 Official RIF Openings), play the top pro White-4 defense immediately!
      if (bookCands && bookCands.length > 0 && stoneCount === 3 && player === 2) {
        const top = bookCands[0];
        const bwr = 1 - top.winRate;
        return {
          bestMove: top.move,
          winRate: top.winRate,
          blackWinRate: bwr,
          sims: 1,
          ucbVisits: 1,
          nnEvals: 0,
          vcfNodes: 0,
          maxDepth: 9,
          elapsedMs: Date.now() - t0,
          reason: '26开局定式',
          candidates: bookCands.map((bk, idx) => ({
            cell: bk.move,
            alg: cellToAlg(bk.move, boardSize),
            visits: Math.max(1, 3 - idx),
            prior: idx === 0 ? 0.72 : idx === 1 ? 0.2 : 0.08,
            q: bk.winRate * 2 - 1,
            u: 0,
            ucb: bk.winRate * 2 - 1,
            winRate: bk.winRate,
            blackWinRate: 1 - bk.winRate,
          })),
        };
      }
    }

    // 3. VCF / VCT forced killer search (strict proportional time caps so MCTS ALWAYS gets >= 70% of budget!)
    let vcfVisitedTotal = 0;
    const isCardBudget = cfg.maxTimeMs <= 1600;
    const offVcfCap = Math.max(20, Math.round(cfg.maxTimeMs * 0.08));
    const offVctCap = Math.max(25, Math.round(cfg.maxTimeMs * 0.09));
    if (cfg.useVCF) {
      this.simBoard.set(rootBoardCopy);
      const vcfState: ThreatSearchState = {
        nodes: cfg.vcfNodes,
        visited: 0,
        deadlineMs: Date.now() + offVcfCap,
        failed: new Set<number>(),
      };
      const vcfMv = vcfSearch(this.simBoard, player, cfg.vcfDepth, vcfState, renju);
      vcfVisitedTotal += vcfState.visited;
      if (vcfMv >= 0) {
        const bwr = player === 1 ? 0.99 : 0.01;
        return {
          bestMove: vcfMv,
          winRate: 0.99,
          blackWinRate: bwr,
          sims: vcfVisitedTotal,
          ucbVisits: vcfVisitedTotal,
          nnEvals: 0,
          vcfNodes: vcfVisitedTotal,
          maxDepth: cfg.vcfDepth,
          elapsedMs: Date.now() - t0,
          reason: 'VCF连冲算杀',
          candidates: [
            {
              cell: vcfMv,
              alg: cellToAlg(vcfMv, boardSize),
              visits: vcfVisitedTotal,
              prior: 1.0,
              q: 0.98,
              u: 0,
              ucb: 0.98,
              winRate: 0.99,
              blackWinRate: bwr,
            },
          ],
        };
      }
      if (difficulty === 'hard') {
        this.simBoard.set(rootBoardCopy);
        const vctState: ThreatSearchState = {
          nodes: isCardBudget ? 1600 : 2500,
          visited: 0,
          deadlineMs: Date.now() + offVctCap,
          failed: new Set<number>(),
        };
        const vctMv = vctSearch(this.simBoard, player, isCardBudget ? 7 : 9, vctState, renju);
        vcfVisitedTotal += vctState.visited;
        if (vctMv >= 0) {
          // Root verification: ensure VCT move does not walk into an opponent immediate killer or counter-VCF!
          this.simBoard.set(rootBoardCopy);
          this.simBoard[vctMv] = player;
          const oppHasCounter =
            findImmediateWins(this.simBoard, opp, renju).length > 0 ||
            vcfSearch(
              this.simBoard,
              opp,
              10,
              { nodes: 1200, visited: 0, deadlineMs: Date.now() + 20, failed: new Set<number>() },
              renju
            ) >= 0;
          if (!oppHasCounter) {
            const bwr = player === 1 ? 0.97 : 0.03;
            return {
              bestMove: vctMv,
              winRate: 0.97,
              blackWinRate: bwr,
              sims: vcfVisitedTotal,
              ucbVisits: vcfVisitedTotal,
              nnEvals: 0,
              vcfNodes: vcfVisitedTotal,
              maxDepth: isCardBudget ? 7 : 9,
              elapsedMs: Date.now() - t0,
              reason: 'VCT活三绝杀',
              candidates: [
                {
                  cell: vctMv,
                  alg: cellToAlg(vctMv, boardSize),
                  visits: vcfVisitedTotal,
                  prior: 1.0,
                  q: 0.94,
                  u: 0,
                  ucb: 0.94,
                  winRate: 0.97,
                  blackWinRate: bwr,
                },
              ],
            };
          }
        }
      }
    }

    // 3.5 Mandatory Live-Three / Four-Three / Double-Four Defense Guard (Medium & Hard)
    // Hard-filter ONLY for mathematically lethal >= 0.85 killers (live-4 / 4-3 / double-4);
    // for legal 0.78 double-three threats (11x11 or White), boost blockers in MCTS priors without pruning counterattacks!
    let forcedDefSet: Set<number> | null = null;
    let softD3Boost: number[] = [];
    if (difficulty !== 'easy') {
      const oppKillers = findUrgentKillers(rootBoardCopy, opp, renju, false);
      if (oppKillers.length > 0) {
        this.simBoard.set(rootBoardCopy);
        const safeDefs = findLiveThreeRefutations(this.simBoard, player, opp, renju, oppKillers);
        if (safeDefs.length === 1) {
          const onlyMv = safeDefs[0];
          const rootV = this.net.forward(rootBoardCopy, player, lastMove, this.probsBuf);
          const wr = (rootV + 1) * 0.5;
          const bwr = player === 1 ? wr : 1 - wr;
          return {
            bestMove: onlyMv,
            winRate: wr,
            blackWinRate: bwr,
            sims: 1 + vcfVisitedTotal,
            ucbVisits: 1,
            nnEvals: 1,
            vcfNodes: vcfVisitedTotal,
            maxDepth: 2,
            elapsedMs: Date.now() - t0,
            reason: '必防活三/四三',
            candidates: [
              {
                cell: onlyMv,
                alg: cellToAlg(onlyMv, boardSize),
                visits: 1,
                prior: Math.max(0.6, this.probsBuf[onlyMv] || 0.6),
                q: rootV,
                u: 0,
                ucb: rootV,
                winRate: wr,
                blackWinRate: bwr,
              },
            ],
          };
        }
        if (safeDefs.length > 1) {
          forcedDefSet = new Set<number>(safeDefs);
        }
      } else if (!renju || opp === 2) {
        softD3Boost = findUrgentKillers(rootBoardCopy, opp, renju, true);
      }
    }

    if (cfg.useVCF) {
      await yieldSearch();
      if (isCancelled?.()) return null;
    }

    // 4. Sync persistent UCB tree + V2 Neural Root Eval
    this.syncRoot(rootBoardCopy, player, lastMove);
    const root = this.root!;
    const counters = { nnEvals: 0, maxDepth: 1 };
    if (!root.children || !root.nnEvaluated) {
      const entry = this.evalNNWithTT(rootBoardCopy, player, lastMove, cfg.maxBranchNN, counters);
      this.attachChildren(root, entry.topPriors, entry.val, true);
    }

    // 4a. Pure RIF Pro Opening Prior Fusion for plies 1..9 (blends pro theory into MCTS without skipping search!)
    if (bookCands && bookCands.length > 0 && root.children && !forcedDefSet) {
      const boostW = difficulty === 'hard' ? 0.52 : 0.32;
      const weights = bookCands.length === 1 ? [1.0] : bookCands.length === 2 ? [0.68, 0.32] : [0.56, 0.28, 0.16];
      const bMap = new Map<number, number>();
      for (let i = 0; i < bookCands.length; i++) bMap.set(bookCands[i].move, weights[i] || 0.1);
      let ps = 0;
      for (let i = 0; i < root.children.length; i++) {
        const ch = root.children[i];
        const bp = bMap.get(ch.move) || 0;
        ch.prior = (1 - boostW) * ch.prior + boostW * bp;
        bMap.delete(ch.move);
        ps += ch.prior;
      }
      bMap.forEach((bp, mv) => {
        if (!isForbiddenFor(rootBoardCopy, mv, player, renju)) {
          root.children!.push(new MCTSNode(mv, root, boostW * bp));
          ps += boostW * bp;
        }
      });
      if (ps > 0) {
        for (let i = 0; i < root.children.length; i++) root.children[i].prior /= ps;
      }
    }

    // Soft prior boost for blocking opponent's legal double-three point (11x11 / White) without pruning counterattacks
    if (softD3Boost.length > 0 && root.children && !forcedDefSet) {
      let ps = 0;
      const d3Set = new Set<number>(softD3Boost);
      for (let i = 0; i < root.children.length; i++) {
        if (d3Set.has(root.children[i].move)) {
          root.children[i].prior = Math.max(root.children[i].prior * 2.4, 0.25);
          d3Set.delete(root.children[i].move);
        }
        ps += root.children[i].prior;
      }
      d3Set.forEach((mv) => {
        if (!isForbiddenFor(rootBoardCopy, mv, player, renju)) {
          root.children!.push(new MCTSNode(mv, root, 0.22));
          ps += 0.22;
        }
      });
      if (ps > 0) for (let i = 0; i < root.children.length; i++) root.children[i].prior /= ps;
    }

    // Apply live-3 / 4-3 hard filter to root children so MCTS NEVER drops a live-3 or 4-3 kill
    if (forcedDefSet && root.children) {
      const existing = new Map<number, MCTSNode>();
      for (let i = 0; i < root.children.length; i++) existing.set(root.children[i].move, root.children[i]);
      const filtered: MCTSNode[] = [];
      forcedDefSet.forEach((mv) => {
        const ex = existing.get(mv);
        if (ex) {
          filtered.push(ex);
        } else {
          filtered.push(new MCTSNode(mv, root, 0.2));
        }
      });
      if (filtered.length > 0) {
        let ps = 0;
        for (let i = 0; i < filtered.length; i++) ps += filtered[i].prior;
        if (ps > 0) for (let i = 0; i < filtered.length; i++) filtered[i].prior /= ps;
        root.children = filtered;
      }
    }

    // 4b. Upgraded Hard-Mode Deep Defensive VCF/VCT Refutation (2500 nodes / 10 depth, strictly budgeted so MCTS gets >=65% time!)
    let defenseRestricted = forcedDefSet !== null;
    if (difficulty === 'hard' && root.children && root.children.length > 0) {
      await yieldSearch();
      if (isCancelled?.()) return null;
      const defVcfCap = Math.max(20, Math.round(cfg.maxTimeMs * 0.08));
      const defVctCap = Math.max(28, Math.round(cfg.maxTimeMs * 0.09));
      const defRefCap = Math.max(35, Math.round(cfg.maxTimeMs * 0.12));

      this.simBoard.set(rootBoardCopy);
      const oppVcfState: ThreatSearchState = {
        nodes: 2500,
        visited: 0,
        deadlineMs: Date.now() + defVcfCap,
        failed: new Set<number>(),
      };
      let oppThreatMv = vcfSearch(this.simBoard, opp, 10, oppVcfState, renju);
      vcfVisitedTotal += oppVcfState.visited;
      const threatIsVcf = oppThreatMv >= 0;

      if (oppThreatMv < 0) {
        this.simBoard.set(rootBoardCopy);
        const oppVctState: ThreatSearchState = {
          nodes: 2500,
          visited: 0,
          deadlineMs: Date.now() + defVctCap,
          failed: new Set<number>(),
        };
        oppThreatMv = vctSearch(this.simBoard, opp, 10, oppVctState, renju);
        vcfVisitedTotal += oppVctState.visited;
      }

      if (oppThreatMv >= 0) {
        defenseRestricted = true;
        const existingSet = new Set<number>(root.children.map((ch) => ch.move));
        const ensureCand = (mv: number, priorFloor: number) => {
          if (mv < 0 || mv >= CELLS || rootBoardCopy[mv] !== 0 || isForbiddenFor(rootBoardCopy, mv, player, renju)) {
            return;
          }
          if (forcedDefSet && !forcedDefSet.has(mv)) return;
          if (!existingSet.has(mv)) {
            root.children!.push(new MCTSNode(mv, root, priorFloor));
            existingSet.add(mv);
          } else {
            for (let i = 0; i < root.children!.length; i++) {
              if (root.children![i].move === mv) {
                root.children![i].prior = Math.max(root.children![i].prior, priorFloor);
                break;
              }
            }
          }
        };
        ensureCand(oppThreatMv, 0.42);
        const [rMin, rMax, cMin, cMax] = getActiveBounds(rootBoardCopy);
        const extraCands: Array<[number, number]> = [];
        for (let r = rMin; r <= rMax; r++) {
          const rOff = r * BSIZE;
          for (let c = cMin; c <= cMax; c++) {
            const i = rOff + c;
            if (rootBoardCopy[i] !== 0) continue;
            const dt = hasNeighborOf(rootBoardCopy, r, c, opp) ? evalCellThreat(rootBoardCopy, r, c, opp) : 0;
            const at = hasNeighborOf(rootBoardCopy, r, c, player) ? evalCellThreat(rootBoardCopy, r, c, player) : 0;
            if (dt >= 0.42 || at >= 0.55) {
              extraCands.push([dt * 1.6 + at * 1.3, i]);
            }
          }
        }
        extraCands.sort((a, b) => b[0] - a[0]);
        for (let i = 0; i < Math.min(6, extraCands.length); i++) {
          ensureCand(extraCands[i][1], 0.14);
        }

        const testLimit = isCardBudget ? 10 : 14;
        const refDeadline = Date.now() + defRefCap;
        const topCheck = root.children
          .slice()
          .sort((a, b) => b.prior - a.prior)
          .slice(0, testLimit);

        const vcfSurvivors: MCTSNode[] = [];
        let testedAllVcf = true;

        for (let i = 0; i < topCheck.length; i++) {
          if (Date.now() >= refDeadline) {
            testedAllVcf = false;
            break;
          }
          const ch = topCheck[i];
          this.simBoard.set(rootBoardCopy);
          this.simBoard[ch.move] = player;

          let killedByVcf =
            findImmediateWins(this.simBoard, opp, renju).length > 0 ||
            findUrgentKillers(this.simBoard, opp, renju).length > 0;
          if (!killedByVcf) {
            const refVcf: ThreatSearchState = {
              nodes: 1000,
              visited: 0,
              deadlineMs: Math.min(refDeadline, Date.now() + 18),
              failed: new Set<number>(),
            };
            killedByVcf = vcfSearch(this.simBoard, opp, 10, refVcf, renju) >= 0;
            vcfVisitedTotal += refVcf.visited;
          }
          if (!killedByVcf) {
            vcfSurvivors.push(ch);
            if (!threatIsVcf && Date.now() < refDeadline) {
              const refVct: ThreatSearchState = {
                nodes: 600,
                visited: 0,
                deadlineMs: Math.min(refDeadline, Date.now() + 20),
                failed: new Set<number>(),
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

        // Only HARD-PRUNE when opponent had a 100% sound VCF and we verified surviving defenses!
        if (threatIsVcf && testedAllVcf && vcfSurvivors.length > 0) {
          root.children = vcfSurvivors;
        }

        let ps = 0;
        for (let i = 0; i < root.children.length; i++) ps += root.children[i].prior;
        if (ps > 0) for (let i = 0; i < root.children.length; i++) root.children[i].prior /= ps;
      }
    }

    const goalVisits = Math.max(cfg.targetSims, root.visits + (difficulty === 'easy' ? 200 : 480));
    const mctsStart = Date.now();
    const mctsDeadline = Math.max(t0 + cfg.maxTimeMs, mctsStart + Math.round(cfg.maxTimeMs * 0.55));
    // Give NN up to 50% of remaining MCTS window (fits full 10 NN evals) while reserving 50%+ for 2,000-5,200+ deep fast UCB sims!
    const nnBudgetEnd = mctsStart + Math.round((mctsDeadline - mctsStart) * 0.50);
    let lastProgressMs = 0;
    // Only the wake-up runs in a timer. Exceptions in simulations and UI callbacks
    // reject searchAsync, so callers can release their turn lock on failure.
    while (true) {
      await yieldSearch();
      if (isCancelled?.()) return null;
      const now = Date.now();
      const stopAt = Math.min(now + 22, mctsDeadline);
      this.runSimBatch(
        root,
        rootBoardCopy,
        player,
        lastMove,
        cfg,
        goalVisits - root.visits,
        stopAt,
        nnBudgetEnd,
        counters
      );
      const elapsed = Date.now() - t0;
      const done = root.visits >= goalVisits || Date.now() >= mctsDeadline;
      if (!done && (!onProgress || elapsed - lastProgressMs < 100)) continue;
      const rv = root.visits > 0 ? root.valueSum / root.visits : root.nnValue;
      const wr = Math.max(0, Math.min(1, (rv + 1) * 0.5));
      const bwr = player === 1 ? wr : 1 - wr;
      const candidates = this.buildCandidates(root, cfg.cPuctInit, player, boardSize);

      if (!done && onProgress) {
        lastProgressMs = elapsed;
        onProgress({
          sims: root.visits,
          targetSims: goalVisits,
          nnEvals: counters.nnEvals,
          maxDepth: counters.maxDepth,
          winRate: wr,
          blackWinRate: bwr,
          candidates,
        });
      }

      if (done) {
        let chosen = candidates.length > 0 ? candidates[0].cell : 112;
        if (cfg.temperature > 0.01 && plyCount < cfg.earlyTempPlies && candidates.length > 1) {
          const pool = difficulty === 'easy' ? candidates.slice(0, 4) : candidates.slice(0, 3);
          const invT = 1.0 / cfg.temperature;
          const wts = pool.map((c) => Math.pow(Math.max(1, c.visits), invT));
          const wsum = wts.reduce((a, b) => a + b, 0);
          let rnd = Math.random() * wsum;
          for (let i = 0; i < pool.length; i++) {
            rnd -= wts[i];
            if (rnd <= 0) {
              chosen = pool[i].cell;
              break;
            }
          }
        }

        // 5. Final Anti-Blunder Guard (Medium & Hard): never hand opponent an immediate >=0.85 or sound VCF kill!
        if (difficulty !== 'easy' && candidates.length > 1) {
          const isBlunderMove = (mv: number): boolean => {
            if (rootBoardCopy[mv] !== 0) return true;
            this.simBoard.set(rootBoardCopy);
            this.simBoard[mv] = player;
            if (findImmediateWins(this.simBoard, opp, renju).length > 0) return true;
            if (findUrgentKillers(this.simBoard, opp, renju).length > 0) return true;
            if (difficulty === 'hard') {
              const chk: ThreatSearchState = {
                nodes: 1200,
                visited: 0,
                deadlineMs: Date.now() + 20,
                failed: new Set<number>(),
              };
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

        // Fallback safety if board nearly full
        if (rootBoardCopy[chosen] !== 0) {
          for (let i = 0; i < CELLS; i++) {
            if (rootBoardCopy[i] === 0 && !isForbiddenFor(rootBoardCopy, i, player, renju)) {
              chosen = i;
              break;
            }
          }
        }
        return {
          bestMove: chosen,
          winRate: wr,
          blackWinRate: bwr,
          sims: root.visits + vcfVisitedTotal,
          ucbVisits: root.visits,
          nnEvals: counters.nnEvals,
          vcfNodes: vcfVisitedTotal,
          maxDepth: counters.maxDepth,
          elapsedMs: Date.now() - t0,
          reason: defenseRestricted ? '强防+UCB' : bookCands ? '定式+UCB' : '神经+UCB',
          candidates,
        };
      }
    }
  }
}

// ---- Complete 26 Official RIF Openings + 7 Classic Formations ----

function transformCell(cell: number, sym: number): number {
  let r = (cell / BSIZE) | 0;
  let c = cell % BSIZE;
  const rot = sym & 3;
  const flip = (sym >> 2) & 1;
  if (flip) c = BSIZE - 1 - c;
  for (let k = 0; k < rot; k++) {
    const nr = c;
    const nc = BSIZE - 1 - r;
    r = nr;
    c = nc;
  }
  return r * BSIZE + c;
}

const RAW_OFFICIAL_26: Array<Omit<OpeningInfo, 'cells'>> = [
  { id: 'd1', code: '直1', name: '寒星局', en: 'Kansei', cat: '直指', eval: '黑优', moves: ['h8', 'h9', 'h10'], desc: '黑3紧顶白2外侧，强行争夺纵线主导权，攻防变化极为丰富。' },
  { id: 'd2', code: '直2', name: '溪月局', en: 'Keigetsu', cat: '直指', eval: '黑强优', moves: ['h8', 'h9', 'i10'], desc: '黑3马步斜跃，兼具纵横双线进攻弹性，职业棋坛常见必胜变。' },
  { id: 'd3', code: '直3', name: '疏星局', en: 'Sosei', cat: '直指', eval: '平衡', moves: ['h8', 'h9', 'j10'], desc: '黑3大斜远跳，棋形舒展，中盘牵制力强，攻守平衡。' },
  { id: 'd4', code: '直4', name: '花月局', en: 'Kagetsu', cat: '直指', eval: '黑必胜名局', moves: ['h8', 'h9', 'i9'], desc: '五子棋最著名的两大必胜开局之一，黑棋贴身展开易成连环四三杀。' },
  { id: 'd5', code: '直5', name: '残月局', en: 'Zangetsu', cat: '直指', eval: '黑强优', moves: ['h8', 'h9', 'j9'], desc: '黑3飞压右翼，后续易成交叉活三与斜线冲四联动。' },
  { id: 'd6', code: '直6', name: '雨月局', en: 'Ugetsu', cat: '直指', eval: '黑优', moves: ['h8', 'h9', 'i8'], desc: '黑3平连成横二，棋形厚重稳健，先手连攻节奏极强。' },
  { id: 'd7', code: '直7', name: '金星局', en: 'Kinsei', cat: '直指', eval: '黑略优', moves: ['h8', 'h9', 'j8'], desc: '黑3横跳一格，留有中间嵌点，白棋需谨慎封锁外势。' },
  { id: 'd8', code: '直8', name: '松月局', en: 'Shogetsu', cat: '直指', eval: '平衡名局', moves: ['h8', 'h9', 'h7'], desc: '黑3向下紧连，经典均衡开局，考验双方中盘算力与做棋功底。' },
  { id: 'd9', code: '直9', name: '丘月局', en: 'Kyugetsu', cat: '直指', eval: '黑优', moves: ['h8', 'h9', 'i7'], desc: '黑3斜连右下，灵活多变，擅长在下半盘构筑复合攻势。' },
  { id: 'd10', code: '直10', name: '新月局', en: 'Shingetsu', cat: '直指', eval: '黑强优', moves: ['h8', 'h9', 'j7'], desc: '黑3马步右下展开，攻势凶猛且暗藏多路跳活三。' },
  { id: 'd11', code: '直11', name: '瑞星局', en: 'Zuisei', cat: '直指', eval: '平衡名局', moves: ['h8', 'h9', 'h6'], desc: '黑3纵跳留空，被誉为最耐人寻味的均衡定式之一，职业赛常客。' },
  { id: 'd12', code: '直12', name: '山月局', en: 'Sangetsu', cat: '直指', eval: '平衡', moves: ['h8', 'h9', 'i6'], desc: '黑3大马步向南拓展，子力分散但远距离呼应极佳。' },
  { id: 'd13', code: '直13', name: '游星局', en: 'Yusei', cat: '直指', eval: '白可战', moves: ['h8', 'h9', 'j6'], desc: '直指中最远的斜跳开局，子力联系最弱，白棋极易反夺先手。' },
  { id: 'i1', code: '斜1', name: '长星局', en: 'Chosei', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'j10'], desc: '黑3斜顶白2，如长枪直刺，双方沿主对角线激烈拼杀。' },
  { id: 'i2', code: '斜2', name: '峡月局', en: 'Kyogetsu', cat: '斜指', eval: '黑强优', moves: ['h8', 'i9', 'j9'], desc: '黑3挟击白2右侧，攻势凌厉，白棋防守稍有不慎即遭速杀。' },
  { id: 'i3', code: '斜3', name: '恒星局', en: 'Kosei', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'j8'], desc: '黑3平跳两格，与天元遥相呼应，中盘空间宽广。' },
  { id: 'i4', code: '斜4', name: '水月局', en: 'Suigetsu', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'j7'], desc: '黑3马步右南展开，走势飘逸，易形成隐蔽的斜线杀机。' },
  { id: 'i5', code: '斜5', name: '流星局', en: 'Ryusei', cat: '斜指', eval: '平衡', moves: ['h8', 'i9', 'j6'], desc: '黑3大斜远攻，变化诡谲复杂，双方均可展开大局攻防。' },
  { id: 'i6', code: '斜6', name: '云月局', en: 'Ungetsu', cat: '斜指', eval: '黑强优', moves: ['h8', 'i9', 'i8'], desc: '黑3紧靠天元右侧，紧凑厚实，先手连攻压迫力极强。' },
  { id: 'i7', code: '斜7', name: '浦月局', en: 'Hogetsu', cat: '斜指', eval: '黑必胜名局', moves: ['h8', 'i9', 'i7'], desc: '与花月齐名的斜指最强必胜开局，黑棋斜连如虹杀招层出不穷。' },
  { id: 'i8', code: '斜8', name: '岚月局', en: 'Rangetsu', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'i6'], desc: '黑3南向跳步蓄力待发，擅长通过局部缠斗拉开战线。' },
  { id: 'i9', code: '斜9', name: '银月局', en: 'Gingetsu', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'h7'], desc: '黑3竖连天元下方，攻守兼备，白棋需严防纵横交叉进攻。' },
  { id: 'i10', code: '斜10', name: '明星局', en: 'Myojo', cat: '斜指', eval: '黑优', moves: ['h8', 'i9', 'h6'], desc: '黑3纵跳留眼，布局稳重，后续易于构筑外围包围网。' },
  { id: 'i11', code: '斜11', name: '斜月局', en: 'Shagetsu', cat: '斜指', eval: '平衡名局', moves: ['h8', 'i9', 'g7'], desc: '黑3与白2对称斜连，斜指中最经典的平衡名局，考验深度搜索。' },
  { id: 'i12', code: '斜12', name: '名月局', en: 'Meigetsu', cat: '斜指', eval: '黑略优', moves: ['h8', 'i9', 'g6'], desc: '黑3向西南马步舒展，格局开阔，战术腾挪空间大。' },
  { id: 'i13', code: '斜13', name: '彗星局', en: 'Suisei', cat: '斜指', eval: '白优', moves: ['h8', 'i9', 'f6'], desc: '26局中对黑棋最不利的远跳局，白棋可直接反攻夺取胜势。' },
];

const RAW_CLASSIC_FORMATIONS: Array<Omit<OpeningInfo, 'cells'>> = [
  { id: 'f_bagua', code: '阵法', name: '八卦阵 · 马步连环', en: 'Bagua Array', cat: '经典阵法', eval: '攻守兼备', moves: ['h8', 'i9', 'j7', 'h9', 'g6', 'i8', 'f8', 'g9'], desc: '传统民间最负盛名的马步联防阵法，每子互成日字呼应，防守严密且暗藏反杀。' },
  { id: 'f_meihua', code: '阵法', name: '梅花阵 · 五瓣中宫', en: 'Plum Blossom', cat: '经典阵法', eval: '控场强阵', moves: ['h8', 'h9', 'g9', 'i8', 'i7', 'g7', 'g8', 'i9'], desc: '以天元为蕊、四角交错布防，兼具斜线与正线多路接应，常用于全盘压制。' },
  { id: 'f_kagetsu_win', code: '必胜谱', name: '花月必胜 · 强攻变', en: 'Kagetsu Attack', cat: '必胜定式', eval: '黑棋猛攻', moves: ['h8', 'h9', 'i9', 'j10', 'i8', 'g8', 'g7'], desc: '花月局最具代表性的强攻定式，黑棋多点发力直指四三绝杀。' },
  { id: 'f_hogetsu_win', code: '必胜谱', name: '浦月必胜 · 主攻变', en: 'Hogetsu Attack', cat: '必胜定式', eval: '黑棋猛攻', moves: ['h8', 'i9', 'i7', 'h9', 'g8', 'f9', 'j8'], desc: '浦月局经典主攻型，斜纵交织压迫白棋防线，检验 AI 精准解杀与反击。' },
  { id: 'f_sword', code: '阵法', name: '利剑阵 · 斜锋直指', en: 'Sword Array', cat: '经典阵法', eval: '锐利突击', moves: ['h8', 'h9', 'i9', 'j10', 'g7', 'f6', 'i7'], desc: '沿主对角线构筑锋锐矛头并辅以侧翼护锋，以快打慢专破散漫防守。' },
  { id: 'f_snake', code: '阵法', name: '一字长蛇 · 破阵战', en: 'Long Snake', cat: '经典阵法', eval: '正面交锋', moves: ['h8', 'h9', 'i8', 'g8', 'j8', 'k8', 'i7'], desc: '横向一字排开施压并借机向纵斜两翼变阵，适合演练正面攻防转换。' },
  { id: 'f_swallow', code: '阵法', name: '燕阵 · 双翼展翅', en: 'Swallow Array', cat: '经典阵法', eval: '灵动反击', moves: ['h8', 'h9', 'g7', 'i9', 'i7', 'h7', 'f8'], desc: '双翼对称舒展的机动阵型，进可合围成双活三，退可封锁外围连攻线路。' },
];

export const OFFICIAL_26: OpeningInfo[] = RAW_OFFICIAL_26.map((o) => ({
  ...o,
  cells: o.moves.map(algToCell),
}));

export const CLASSIC_FORMATIONS: OpeningInfo[] = RAW_CLASSIC_FORMATIONS.map((f) => ({
  ...f,
  cells: f.moves.map(algToCell),
}));

export function recognizeOpening(historyCells: number[]): OpeningInfo | null {
  if (!historyCells || historyCells.length < 3) return null;

  if (historyCells.length >= 5) {
    for (const fm of CLASSIC_FORMATIONS) {
      if (historyCells.length >= fm.cells.length) {
        for (let sym = 0; sym < 8; sym++) {
          let ok = true;
          for (let i = 0; i < fm.cells.length; i++) {
            if (transformCell(fm.cells[i], sym) !== historyCells[i]) {
              ok = false;
              break;
            }
          }
          if (ok) return fm;
        }
      }
    }
  }

  const m0 = historyCells[0];
  const r0 = (m0 / BSIZE) | 0;
  const c0 = m0 % BSIZE;
  const dr = 7 - r0;
  const dc = 7 - c0;
  const shifted: number[] = [];
  for (let i = 0; i < 3; i++) {
    const r = ((historyCells[i] / BSIZE) | 0) + dr;
    const c = (historyCells[i] % BSIZE) + dc;
    if (r < 0 || r >= BSIZE || c < 0 || c >= BSIZE) return null;
    shifted.push(r * BSIZE + c);
  }

  for (const op of OFFICIAL_26) {
    for (let sym = 0; sym < 8; sym++) {
      if (
        transformCell(op.cells[0], sym) === shifted[0] &&
        transformCell(op.cells[1], sym) === shifted[1] &&
        transformCell(op.cells[2], sym) === shifted[2]
      ) {
        return op;
      }
    }
  }
  return null;
}

export const MODEL_TRAINING_META = {
  modelName: 'GomokuMasterNet-AZ-v2',
  architecture: '7层 KataGo 5×5 深度可分离 ConvNeXt + 全局 SE 通道注意力（64ch/104mid/24SE）',
  params: 154826,
  weightsKb: 302.4,
  quantization: 'IEEE-754 Float16（BN融合量化）',
  totalPositions: 476330,
  d4States: 3810640,
  gomocupPositions: 222698,
  renjunetPositions: 218625,
  humanPositions: 35007,
  slTop1: 54.83,
  slTop3: 77.81,
  v2VsV1Wr: 66.7,
  vsHeuristicWr: 97.5,
  trainSeconds: 944.6,
  rlGenerations: [
    { gen: 'SL-V2', desc: '47.6万真实谱监督预训练（对内部启发式基准）', wrHeur: '92.5%', top1: '54.83%' },
    { gen: 'RL-Gen1', desc: '160局 MCTS 自博弈（对内部启发式基准）', wrHeur: '95.0%', top1: '53.83%' },
    { gen: 'RL-Gen2', desc: '320局自博弈 · 内部擂台胜前代 52.5%', wrHeur: '100.0%', top1: '53.13%' },
    { gen: 'RL-Gen3', desc: '480局内部擂台晋级权重（当前部署，对基准引擎）', wrHeur: '100.0%', top1: '52.91%' },
  ],
};

let sharedEngine: AlphaZeroGomokuEngine | null = null;
export function getSharedGomokuEngine(): AlphaZeroGomokuEngine {
  if (!sharedEngine) {
    sharedEngine = new AlphaZeroGomokuEngine();
  }
  return sharedEngine;
}
