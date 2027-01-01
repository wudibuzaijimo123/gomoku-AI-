/**
 * nn_inference.js - Pure JavaScript Quantized Float16/Float32 Inference for GomokuNanoNet
 * Exact mathematical match to PyTorch model.py and C++ mcts_selfplay.cpp (GMK1 binary format).
 * Works in Browser Main Thread, Web Worker, and Node.js with zero external dependencies.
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

  // Exact threat feature evaluator matching C++ eval_cell_threat 100%
  function evalCellThreat(board, r, c, p) {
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

  function extractFeatures(board, currentPlayer, lastMove, out) {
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

  // IEEE-754 float16 -> float32 lookup table (65536 entries = 256 KB, instant decoding!)
  const F16_TABLE = new Float32Array(65536);
  (function buildF16Table() {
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
      F16_TABLE[h] = f32[0];
    }
  })();

  function base64ToArrayBuffer(b64) {
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    }
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  class GomokuNanoNetJS {
    constructor() {
      this.loaded = false;
      this.paramCount = 0;
    }

    loadFromBase64(b64) {
      return this.loadFromArrayBuffer(base64ToArrayBuffer(b64));
    }

    loadFromArrayBuffer(buffer) {
      const dv = new DataView(buffer);
      const magic = dv.getInt32(0, true);
      if (magic !== 0x314b4d47) {
        throw new Error('Invalid GMK1 model magic: 0x' + (magic >>> 0).toString(16));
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
        weights.set(new Float32Array(buffer, 32, nParams));
      } else {
        const u16 = new Uint16Array(buffer, 32, nParams);
        for (let i = 0; i < nParams; i++) weights[i] = F16_TABLE[u16[i]];
      }

      let off = 0;
      const take = (n) => {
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

      // Pre-allocate scratch buffers (zero GC during MCTS!)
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

    forward(board, currentPlayer, lastMove, outProbs) {
      const inCh = this.inCh;
      const ch = this.ch;
      const mid = this.mid;
      const seHid = this.seHid;
      const feat = this.feat;
      const cur = this.cur;
      const tmpC = this.tmpC;
      const tmpM = this.tmpM;

      extractFeatures(board, currentPlayer, lastMove, feat);

      // 1. Stem 5x5 Conv + ReLU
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

      // 2. KataGo-Nano DW5x5 + PW + SE Residual Blocks
      const invCells = 1.0 / CELLS;
      for (let b = 0; b < this.numBlocks; b++) {
        const blk = this.blocks[b];
        const dwW = blk.dwW;
        const dwB = blk.dwB;

        // DW 5x5 + ReLU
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

        // PW1 1x1 (ch -> mid) + ReLU + Global Avg Pool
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
            if (v > 0.0) {
              avg += v;
            } else {
              tmpM[dstOff + i] = 0.0;
            }
          }
          seAvg[oc] = avg * invCells;
        }

        // Global SE Gate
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

        // PW2 1x1 (mid -> ch) + Residual Add + ReLU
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

      // 3. Policy Head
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

      // 4. Value Head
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

  const exportsObj = {
    BSIZE,
    CELLS,
    evalCellThreat,
    extractFeatures,
    GomokuNanoNetJS,
    base64ToArrayBuffer,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  } else {
    root.GomokuNN = exportsObj;
  }
})(typeof self !== 'undefined' ? self : globalThis);
