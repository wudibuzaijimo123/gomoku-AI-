/*
 * mcts_selfplay.cpp - High-Performance C++17 OpenMP AlphaZero/KataGo Engine for 15x15 Gomoku
 *
 * Implements:
 * 1. Exact GomokuNanoNet forward pass matching PyTorch model.py (GMK1 binary weight format)
 * 2. Exact 6-plane symmetry-invariant feature extractor (my, opp, last, color, my_threat, opp_threat)
 * 3. Authentic AlphaGo/AlphaZero/KataGo MCTS with PUCT (UCB):
 *      UCB(s, a) = Q_eff(s, a) + c_puct(N) * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
 *    including Dynamic c_puct, FPU reduction, Root Dirichlet Noise, Playout Cap Randomization,
 *    and immediate win/block + fast VCF tactical verification!
 * 4. Multi-threaded (OpenMP) Self-Play data generator starting from:
 *    - Empty board (free play)
 *    - All 26 Official Renju Openings (13 Direct + 13 Indirect, with D4 symmetries)
 *    - Classic Folk Formations (Bagua/Eight-Trigrams, Plum Blossom, Sword, Long Snake, Four-Corners, etc.)
 * 5. Multi-threaded Arena evaluator (Model A vs Model B) & Strong Heuristic Baseline benchmark
 * 6. Fast batch feature extractor for Supervised Learning datasets!
 *
 * Compile:
 *   g++ -O3 -march=native -fopenmp -std=c++17 mcts_selfplay.cpp -o mcts_selfplay.exe
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int BSIZE = 15;
static constexpr int CELLS = 225;
static constexpr int IN_CH = 6;
static constexpr int DIRS[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

// ============================================================
// 1. Exact Threat Feature Extractor (matches Python & JS 100%)
// ============================================================
static inline float eval_cell_threat(const uint8_t* board, int r, int c, uint8_t p) {
    float max1 = 0.0f, max2 = 0.0f;
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS[d][0], dc = DIRS[d][1];
        int c1 = 0, rr = r + dr, cc = c + dc;
        while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] == p && c1 < 4) {
            c1++; rr += dr; cc += dc;
        }
        int open1 = (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] == 0) ? 1 : 0;
        int g1 = 0, gopen1 = 0;
        if (open1) {
            int r2 = rr + dr, c2x = cc + dc;
            while (r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] == p && g1 < 4) {
                g1++; r2 += dr; c2x += dc;
            }
            if (g1 > 0) {
                gopen1 = (r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] == 0) ? 1 : 0;
            }
        }

        int c2 = 0;
        rr = r - dr; cc = c - dc;
        while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] == p && c2 < 4) {
            c2++; rr -= dr; cc -= dc;
        }
        int open2 = (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] == 0) ? 1 : 0;
        int g2 = 0, gopen2 = 0;
        if (open2) {
            int r2 = rr - dr, c2x = cc - dc;
            while (r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] == p && g2 < 4) {
                g2++; r2 -= dr; c2x -= dc;
            }
            if (g2 > 0) {
                gopen2 = (r2 >= 0 && r2 < BSIZE && c2x >= 0 && c2x < BSIZE && board[r2 * BSIZE + c2x] == 0) ? 1 : 0;
            }
        }

        int len = 1 + c1 + c2;
        float s = 0.0f;
        if (len >= 5) {
            s = 1.00f;
        } else if (len == 4) {
            if (open1 && open2) s = 0.85f;
            else if (open1 || open2) s = 0.58f;
        } else if ((open1 && g1 > 0 && len + g1 >= 4) || (open2 && g2 > 0 && len + g2 >= 4)) {
            s = 0.55f;
        } else if (len == 3) {
            if (open1 && open2) s = 0.42f;
            else if (open1 || open2) s = 0.16f;
        } else if ((open1 && open2 && g1 > 0 && gopen1 && len + g1 == 3) ||
                   (open1 && open2 && g2 > 0 && gopen2 && len + g2 == 3)) {
            s = 0.38f;
        } else if (len == 2) {
            if (open1 && open2) s = 0.14f;
            else if (open1 || open2) s = 0.05f;
        } else if ((open1 && open2 && g1 > 0 && gopen1 && len + g1 == 2) ||
                   (open1 && open2 && g2 > 0 && gopen2 && len + g2 == 2)) {
            s = 0.10f;
        }

        if (s > max1) { max2 = max1; max1 = s; }
        else if (s > max2) { max2 = s; }
    }

    if (max1 >= 1.00f) return 1.00f;
    if (max1 >= 0.85f) return 0.90f;
    if (max1 >= 0.55f && max2 >= 0.55f) return 0.88f;
    if (max1 >= 0.55f && max2 >= 0.38f) return 0.85f;
    if (max1 >= 0.38f && max2 >= 0.38f) return 0.78f;
    float comb = max1 + 0.35f * max2;
    return comb > 0.72f ? 0.72f : comb;
}

static void extract_features(const uint8_t* board, uint8_t current_player, int last_move, float* out) {
    uint8_t opp = (current_player == 1) ? 2 : 1;
    float color_val = (current_player == 1) ? 1.0f : 0.0f;
    float* p0 = out + 0 * CELLS;
    float* p1 = out + 1 * CELLS;
    float* p2 = out + 2 * CELLS;
    float* p3 = out + 3 * CELLS;
    float* p4 = out + 4 * CELLS;
    float* p5 = out + 5 * CELLS;

    for (int i = 0; i < CELLS; ++i) {
        uint8_t v = board[i];
        p0[i] = (v == current_player) ? 1.0f : 0.0f;
        p1[i] = (v == opp) ? 1.0f : 0.0f;
        p2[i] = (i == last_move) ? 1.0f : 0.0f;
        p3[i] = color_val;
        if (v == 0) {
            int r = i / BSIZE, c = i % BSIZE;
            p4[i] = eval_cell_threat(board, r, c, current_player);
            p5[i] = eval_cell_threat(board, r, c, opp);
        } else {
            p4[i] = 0.0f;
            p5[i] = 0.0f;
        }
    }
}

static bool check_win_at(const uint8_t* board, int move, uint8_t p) {
    int r = move / BSIZE, c = move % BSIZE;
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS[d][0], dc = DIRS[d][1];
        int cnt = 1;
        int rr = r + dr, cc = c + dc;
        while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] == p) {
            cnt++; rr += dr; cc += dc;
        }
        rr = r - dr; cc = c - dc;
        while (rr >= 0 && rr < BSIZE && cc >= 0 && cc < BSIZE && board[rr * BSIZE + cc] == p) {
            cnt++; rr -= dr; cc -= dc;
        }
        if (cnt >= 5) return true;
    }
    return false;
}

// ============================================================
// 2. Compact Neural Network Inference (Exact Match to model.py)
// ============================================================
struct NanoNet {
    int in_ch = 6, ch = 40, mid = 56, se_hid = 16, num_blocks = 5;
    std::vector<float> weights;
    bool loaded = false;

    // Pointers into weights vector
    const float *stem_w = nullptr, *stem_b = nullptr;
    struct BlockPtrs {
        const float *dw_w, *dw_b;
        const float *pw1_w, *pw1_b;
        const float *se1_w, *se1_b;
        const float *se2_w, *se2_b;
        const float *pw2_w, *pw2_b;
    };
    std::vector<BlockPtrs> blocks;
    const float *pol1_w = nullptr, *pol1_b = nullptr;
    const float *pol2_w = nullptr, *pol2_b = nullptr;
    const float *val1_w = nullptr, *val1_b = nullptr;
    const float *vfc1_w = nullptr, *vfc1_b = nullptr;
    const float *vfc2_w = nullptr, *vfc2_b = nullptr;

    static float half_to_float(uint16_t h) {
        uint32_t s = (h >> 15) & 1u;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t f;
        if (e == 0) {
            if (m == 0) { f = s << 31; }
            else {
                e = 1;
                while ((m & 0x400u) == 0) { m <<= 1; e--; }
                m &= 0x3FFu;
                f = (s << 31) | ((e + 112) << 23) | (m << 13);
            }
        } else if (e == 31) {
            f = (s << 31) | (0xFFu << 23) | (m << 13);
        } else {
            f = (s << 31) | ((e + 112) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &f, sizeof(float));
        return out;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        int32_t hdr[8];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != 0x314B4D47) return false;
        int dtype = hdr[2];
        in_ch = hdr[3]; ch = hdr[4]; mid = hdr[5]; se_hid = hdr[6]; num_blocks = hdr[7];

        size_t n_params = (size_t)ch * in_ch * 25 + ch
            + (size_t)num_blocks * ((size_t)ch * 25 + ch + (size_t)mid * ch + mid
                + (size_t)se_hid * mid + se_hid + (size_t)mid * se_hid + mid
                + (size_t)ch * mid + ch)
            + (size_t)16 * ch + 16 + 16 * 9 + 1
            + (size_t)16 * ch + 16 + 32 * 32 + 32 + 32 + 1;

        weights.resize(n_params);
        if (dtype == 0) {
            f.read(reinterpret_cast<char*>(weights.data()), n_params * sizeof(float));
        } else {
            std::vector<uint16_t> buf(n_params);
            f.read(reinterpret_cast<char*>(buf.data()), n_params * sizeof(uint16_t));
            for (size_t i = 0; i < n_params; ++i) weights[i] = half_to_float(buf[i]);
        }
        if (!f) return false;

        const float* p = weights.data();
        auto take = [&](size_t n) { const float* r = p; p += n; return r; };
        stem_w = take((size_t)ch * in_ch * 25);
        stem_b = take(ch);
        blocks.resize(num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            blocks[b].dw_w = take((size_t)ch * 25);
            blocks[b].dw_b = take(ch);
            blocks[b].pw1_w = take((size_t)mid * ch);
            blocks[b].pw1_b = take(mid);
            blocks[b].se1_w = take((size_t)se_hid * mid);
            blocks[b].se1_b = take(se_hid);
            blocks[b].se2_w = take((size_t)mid * se_hid);
            blocks[b].se2_b = take(mid);
            blocks[b].pw2_w = take((size_t)ch * mid);
            blocks[b].pw2_b = take(ch);
        }
        pol1_w = take((size_t)16 * ch); pol1_b = take(16);
        pol2_w = take(16 * 9);          pol2_b = take(1);
        val1_w = take((size_t)16 * ch); val1_b = take(16);
        vfc1_w = take(32 * 32);         vfc1_b = take(32);
        vfc2_w = take(32);              vfc2_b = take(1);
        loaded = true;
        return true;
    }

    struct Scratch {
        std::vector<float> feat, cur, tmp_c, tmp_m, p16, v16, se_avg, se_h;
        Scratch(int in_ch, int ch, int mid, int se_hid)
            : feat(in_ch * CELLS), cur(ch * CELLS), tmp_c(ch * CELLS),
              tmp_m(mid * CELLS), p16(16 * CELLS), v16(16 * CELLS),
              se_avg(mid), se_h(se_hid) {}
    };

    void forward(const uint8_t* board, uint8_t player, int last_move,
                 float* policy_probs, float& value_out, Scratch& sc) const {
        extract_features(board, player, last_move, sc.feat.data());

        // 1. Stem 5x5 Conv (in_ch -> ch) + ReLU
        for (int oc = 0; oc < ch; ++oc) {
            float bias = stem_b[oc];
            float* dst = sc.cur.data() + oc * CELLS;
            std::fill(dst, dst + CELLS, bias);
            for (int ic = 0; ic < in_ch; ++ic) {
                const float* src = sc.feat.data() + ic * CELLS;
                const float* kw = stem_w + (oc * in_ch + ic) * 25;
                for (int r = 0; r < BSIZE; ++r) {
                    for (int c = 0; c < BSIZE; ++c) {
                        float sum = 0.0f;
                        int kr0 = (r < 2) ? (2 - r) : 0;
                        int kr1 = (r > BSIZE - 3) ? (BSIZE + 1 - r) : 4;
                        int kc0 = (c < 2) ? (2 - c) : 0;
                        int kc1 = (c > BSIZE - 3) ? (BSIZE + 1 - c) : 4;
                        for (int kr = kr0; kr <= kr1; ++kr) {
                            int sr = r + kr - 2;
                            const float* srow = src + sr * BSIZE + (c - 2);
                            const float* krow = kw + kr * 5;
                            for (int kc = kc0; kc <= kc1; ++kc) {
                                sum += srow[kc] * krow[kc];
                            }
                        }
                        dst[r * BSIZE + c] += sum;
                    }
                }
            }
            for (int i = 0; i < CELLS; ++i) {
                if (dst[i] < 0.0f) dst[i] = 0.0f;
            }
        }

        // 2. Residual Blocks
        for (int b = 0; b < num_blocks; ++b) {
            const auto& blk = blocks[b];
            // DW 5x5 + ReLU: cur -> tmp_c
            for (int c_idx = 0; c_idx < ch; ++c_idx) {
                const float* src = sc.cur.data() + c_idx * CELLS;
                float* dst = sc.tmp_c.data() + c_idx * CELLS;
                const float* kw = blk.dw_w + c_idx * 25;
                float bias = blk.dw_b[c_idx];
                for (int r = 0; r < BSIZE; ++r) {
                    int kr0 = (r < 2) ? (2 - r) : 0;
                    int kr1 = (r > BSIZE - 3) ? (BSIZE + 1 - r) : 4;
                    for (int c = 0; c < BSIZE; ++c) {
                        float sum = bias;
                        int kc0 = (c < 2) ? (2 - c) : 0;
                        int kc1 = (c > BSIZE - 3) ? (BSIZE + 1 - c) : 4;
                        for (int kr = kr0; kr <= kr1; ++kr) {
                            const float* srow = src + (r + kr - 2) * BSIZE + (c - 2);
                            const float* krow = kw + kr * 5;
                            for (int kc = kc0; kc <= kc1; ++kc) {
                                sum += srow[kc] * krow[kc];
                            }
                        }
                        dst[r * BSIZE + c] = sum > 0.0f ? sum : 0.0f;
                    }
                }
            }

            // PW1 1x1 (ch -> mid) + ReLU + Global Avg Pool for SE
            for (int oc = 0; oc < mid; ++oc) {
                float* dst = sc.tmp_m.data() + oc * CELLS;
                float bias = blk.pw1_b[oc];
                std::fill(dst, dst + CELLS, bias);
                const float* wrow = blk.pw1_w + oc * ch;
                for (int ic = 0; ic < ch; ++ic) {
                    float w = wrow[ic];
                    const float* src = sc.tmp_c.data() + ic * CELLS;
                    for (int i = 0; i < CELLS; ++i) dst[i] += w * src[i];
                }
                float avg = 0.0f;
                for (int i = 0; i < CELLS; ++i) {
                    float v = dst[i] > 0.0f ? dst[i] : 0.0f;
                    dst[i] = v;
                    avg += v;
                }
                sc.se_avg[oc] = avg * (1.0f / CELLS);
            }

            // Global SE Gate
            for (int h = 0; h < se_hid; ++h) {
                float s = blk.se1_b[h];
                const float* wrow = blk.se1_w + h * mid;
                for (int m = 0; m < mid; ++m) s += wrow[m] * sc.se_avg[m];
                sc.se_h[h] = s > 0.0f ? s : 0.0f;
            }
            for (int m = 0; m < mid; ++m) {
                float s = blk.se2_b[m];
                const float* wrow = blk.se2_w + m * se_hid;
                for (int h = 0; h < se_hid; ++h) s += wrow[h] * sc.se_h[h];
                float gate = 1.0f / (1.0f + std::exp(-s));
                float* dst = sc.tmp_m.data() + m * CELLS;
                for (int i = 0; i < CELLS; ++i) dst[i] *= gate;
            }

            // PW2 1x1 (mid -> ch) + Residual Add + ReLU
            for (int oc = 0; oc < ch; ++oc) {
                float* dst = sc.cur.data() + oc * CELLS;
                float bias = blk.pw2_b[oc];
                const float* wrow = blk.pw2_w + oc * mid;
                // accumulate into tmp_c[oc] then add to cur[oc]
                float* acc = sc.tmp_c.data() + oc * CELLS;
                std::fill(acc, acc + CELLS, bias);
                for (int ic = 0; ic < mid; ++ic) {
                    float w = wrow[ic];
                    const float* src = sc.tmp_m.data() + ic * CELLS;
                    for (int i = 0; i < CELLS; ++i) acc[i] += w * src[i];
                }
                for (int i = 0; i < CELLS; ++i) {
                    float v = dst[i] + acc[i];
                    dst[i] = v > 0.0f ? v : 0.0f;
                }
            }
        }

        // 3. Policy Head: 1x1 (ch -> 16) + ReLU -> 3x3 (16 -> 1) -> Masked Softmax
        for (int oc = 0; oc < 16; ++oc) {
            float* dst = sc.p16.data() + oc * CELLS;
            std::fill(dst, dst + CELLS, pol1_b[oc]);
            const float* wrow = pol1_w + oc * ch;
            for (int ic = 0; ic < ch; ++ic) {
                float w = wrow[ic];
                const float* src = sc.cur.data() + ic * CELLS;
                for (int i = 0; i < CELLS; ++i) dst[i] += w * src[i];
            }
            for (int i = 0; i < CELLS; ++i) if (dst[i] < 0.0f) dst[i] = 0.0f;
        }
        float max_logit = -1e30f;
        float logits[CELLS];
        for (int r = 0; r < BSIZE; ++r) {
            for (int c = 0; c < BSIZE; ++c) {
                int idx = r * BSIZE + c;
                if (board[idx] != 0) { logits[idx] = -1e30f; continue; }
                float sum = pol2_b[0];
                for (int ic = 0; ic < 16; ++ic) {
                    const float* src = sc.p16.data() + ic * CELLS;
                    const float* kw = pol2_w + ic * 9;
                    for (int kr = 0; kr < 3; ++kr) {
                        int sr = r + kr - 1;
                        if (sr < 0 || sr >= BSIZE) continue;
                        for (int kc = 0; kc < 3; ++kc) {
                            int sc_c = c + kc - 1;
                            if (sc_c < 0 || sc_c >= BSIZE) continue;
                            sum += src[sr * BSIZE + sc_c] * kw[kr * 3 + kc];
                        }
                    }
                }
                logits[idx] = sum;
                if (sum > max_logit) max_logit = sum;
            }
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < CELLS; ++i) {
            if (board[i] == 0) {
                float e = std::exp(logits[i] - max_logit);
                policy_probs[i] = e;
                sum_exp += e;
            } else {
                policy_probs[i] = 0.0f;
            }
        }
        if (sum_exp > 0.0f) {
            float inv = 1.0f / sum_exp;
            for (int i = 0; i < CELLS; ++i) policy_probs[i] *= inv;
        }

        // 4. Value Head: 1x1 (ch -> 16) + ReLU -> Avg+Max Pool (32) -> FC(32) -> FC(1) -> tanh
        float vcat[32];
        for (int oc = 0; oc < 16; ++oc) {
            float* dst = sc.v16.data() + oc * CELLS;
            std::fill(dst, dst + CELLS, val1_b[oc]);
            const float* wrow = val1_w + oc * ch;
            for (int ic = 0; ic < ch; ++ic) {
                float w = wrow[ic];
                const float* src = sc.cur.data() + ic * CELLS;
                for (int i = 0; i < CELLS; ++i) dst[i] += w * src[i];
            }
            float avg = 0.0f, mx = 0.0f;
            for (int i = 0; i < CELLS; ++i) {
                float v = dst[i] > 0.0f ? dst[i] : 0.0f;
                avg += v;
                if (v > mx) mx = v;
            }
            vcat[oc] = avg * (1.0f / CELLS);
            vcat[16 + oc] = mx;
        }
        float vhid[32];
        for (int h = 0; h < 32; ++h) {
            float s = vfc1_b[h];
            const float* wrow = vfc1_w + h * 32;
            for (int j = 0; j < 32; ++j) s += wrow[j] * vcat[j];
            vhid[h] = s > 0.0f ? s : 0.0f;
        }
        float vout = vfc2_b[0];
        for (int h = 0; h < 32; ++h) vout += vfc2_w[h] * vhid[h];
        value_out = std::tanh(vout);
    }
};

// ============================================================
// 3. Tactical Helpers (Immediate 5 / Block 5 / Fast VCF)
// ============================================================
static int find_immediate_win(const uint8_t* board, uint8_t p) {
    for (int i = 0; i < CELLS; ++i) {
        if (board[i] != 0) continue;
        if (eval_cell_threat(board, i / BSIZE, i % BSIZE, p) >= 1.0f) return i;
    }
    return -1;
}

// Fast VCF (Victory by Continuous Fours): checks if `attacker` has a forced win by 4s within max_depth plies
static bool vcf_search(uint8_t* board, uint8_t attacker, int depth, int& best_move, int& nodes) {
    if (nodes <= 0 || depth <= 0) return false;
    nodes--;
    uint8_t defender = (attacker == 1) ? 2 : 1;

    // 1. Can attacker win immediately?
    for (int i = 0; i < CELLS; ++i) {
        if (board[i] == 0 && eval_cell_threat(board, i / BSIZE, i % BSIZE, attacker) >= 1.0f) {
            best_move = i;
            return true;
        }
    }
    // 2. Does defender have an immediate 5-win? If >1, attacker loses; if 1, attacker MUST play it!
    int def_win = -1, def_win_cnt = 0;
    for (int i = 0; i < CELLS; ++i) {
        if (board[i] == 0 && eval_cell_threat(board, i / BSIZE, i % BSIZE, defender) >= 1.0f) {
            def_win = i; def_win_cnt++;
            if (def_win_cnt > 1) return false;
        }
    }

    // Collect attacker four-making moves
    int cands[32];
    int nc = 0;
    if (def_win_cnt == 1) {
        float t = eval_cell_threat(board, def_win / BSIZE, def_win % BSIZE, attacker);
        if (t >= 0.55f) cands[nc++] = def_win;
        else return false;
    } else {
        for (int i = 0; i < CELLS && nc < 32; ++i) {
            if (board[i] != 0) continue;
            float t = eval_cell_threat(board, i / BSIZE, i % BSIZE, attacker);
            if (t >= 0.90f) { // Live 4 -> immediate unstoppable win if defender can't win now!
                best_move = i;
                return true;
            }
            if (t >= 0.55f) cands[nc++] = i;
        }
    }

    for (int k = 0; k < nc; ++k) {
        int mv = cands[k];
        board[mv] = attacker;
        // Find forced defense(s) where attacker now threatens 5
        int block = -1, block_cnt = 0;
        for (int i = 0; i < CELLS; ++i) {
            if (board[i] == 0 && eval_cell_threat(board, i / BSIZE, i % BSIZE, attacker) >= 1.0f) {
                block = i; block_cnt++;
                if (block_cnt > 1) break;
            }
        }
        bool won = false;
        if (block_cnt >= 2) {
            won = true;
        } else if (block_cnt == 1) {
            // Check if defender's forced block wins immediately for defender
            if (eval_cell_threat(board, block / BSIZE, block % BSIZE, defender) < 1.0f) {
                board[block] = defender;
                int dummy = -1;
                won = vcf_search(board, attacker, depth - 1, dummy, nodes);
                board[block] = 0;
            }
        }
        board[mv] = 0;
        if (won) {
            best_move = mv;
            return true;
        }
    }
    return false;
}

// ============================================================
// 4. Authentic AlphaZero / KataGo MCTS with PUCT (UCB)
// ============================================================
struct MCTSNode {
    int move = -1;
    int parent = -1;
    int first_child = -1;
    int num_children = 0;
    int visits = 0;
    float value_sum = 0.0f;
    float prior = 0.0f;
    float nn_value = 0.0f;
    int8_t terminal = 0; // 0: ongoing, 1: player-who-just-moved won, 2: draw
};

struct MCTSConfig {
    int sims = 200;
    float c_puct_init = 1.5f;
    float c_puct_base = 19652.0f;
    float fpu_reduction = 0.25f;
    float dirichlet_alpha = 0.25f;
    float dirichlet_eps = 0.25f;
    bool use_noise = false;
    bool use_vcf = true;
    int max_branch = 40; // Top-K candidate pruning by prior + tactical threats (speed boost without losing strength)
};

class MCTS {
public:
    std::vector<MCTSNode> tree;

    void search(const uint8_t* root_board, uint8_t root_player, int root_last_move,
                const NanoNet& net, NanoNet::Scratch& sc, const MCTSConfig& cfg,
                std::mt19937& rng, float* out_pi, int& out_best_move, float& out_root_val) {
        std::fill(out_pi, out_pi + CELLS, 0.0f);

        // 0. Check immediate 5-in-a-row win at root
        int imm_win = find_immediate_win(root_board, root_player);
        if (imm_win >= 0) {
            out_pi[imm_win] = 1.0f;
            out_best_move = imm_win;
            out_root_val = 1.0f;
            return;
        }
        // Check immediate must-block opponent 5-in-a-row
        uint8_t opp = (root_player == 1) ? 2 : 1;
        int imm_blk = find_immediate_win(root_board, opp);
        if (imm_blk >= 0) {
            out_pi[imm_blk] = 1.0f;
            out_best_move = imm_blk;
            // evaluate root value
            float dummy_p[CELLS];
            net.forward(root_board, root_player, root_last_move, dummy_p, out_root_val, sc);
            return;
        }
        // Optional VCF win check at root
        if (cfg.use_vcf) {
            uint8_t tmp[CELLS];
            std::memcpy(tmp, root_board, CELLS);
            int vcf_mv = -1, vcf_nodes = 180;
            if (vcf_search(tmp, root_player, 7, vcf_mv, vcf_nodes) && vcf_mv >= 0) {
                out_pi[vcf_mv] = 1.0f;
                out_best_move = vcf_mv;
                out_root_val = 0.98f;
                return;
            }
        }

        tree.clear();
        tree.reserve(cfg.sims * 16 + 256);
        tree.push_back(MCTSNode{root_last_move, -1, -1, 0, 0, 0.0f, 1.0f, 0.0f, 0});

        // Expand root
        float probs[CELLS];
        float root_v = 0.0f;
        net.forward(root_board, root_player, root_last_move, probs, root_v, sc);
        expand_node(0, root_board, root_player, probs, root_v, cfg.max_branch);

        // Add Root Dirichlet Noise (AlphaGo Zero)
        if (cfg.use_noise && tree[0].num_children > 1) {
            std::gamma_distribution<float> gamma(cfg.dirichlet_alpha, 1.0f);
            int fc = tree[0].first_child, nc = tree[0].num_children;
            std::vector<float> noise(nc);
            float nsum = 0.0f;
            for (int i = 0; i < nc; ++i) { noise[i] = gamma(rng); nsum += noise[i]; }
            if (nsum > 0.0f) {
                for (int i = 0; i < nc; ++i) {
                    tree[fc + i].prior = (1.0f - cfg.dirichlet_eps) * tree[fc + i].prior
                                       + cfg.dirichlet_eps * (noise[i] / nsum);
                }
            }
        }

        uint8_t board[CELLS];
        for (int sim = 0; sim < cfg.sims; ++sim) {
            std::memcpy(board, root_board, CELLS);
            int cur = 0;
            uint8_t player = root_player;
            int last_mv = root_last_move;

            // 1. Selection via PUCT (UCB)
            while (tree[cur].num_children > 0 && tree[cur].terminal == 0) {
                int fc = tree[cur].first_child;
                int nc = tree[cur].num_children;
                float sqrt_n = std::sqrt((float)std::max(1, tree[cur].visits));
                float cpuct = cfg.c_puct_init + std::log((tree[cur].visits + cfg.c_puct_base + 1.0f) / cfg.c_puct_base);

                // KataGo FPU reduction
                float visited_prior_sum = 0.0f;
                for (int i = 0; i < nc; ++i) {
                    if (tree[fc + i].visits > 0) visited_prior_sum += tree[fc + i].prior;
                }
                float fpu_val = tree[cur].nn_value - cfg.fpu_reduction * std::sqrt(visited_prior_sum);
                if (cur == 0 && cfg.use_noise) fpu_val = tree[cur].nn_value; // No FPU penalty at noisy root

                int best_c = fc;
                float best_ucb = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const auto& ch = tree[fc + i];
                    // Note: ch.value_sum is from child's player-to-move perspective, so parent's Q is -child_Q
                    float q = (ch.visits > 0) ? (-ch.value_sum / (float)ch.visits) : fpu_val;
                    float u = cpuct * ch.prior * sqrt_n / (1.0f + (float)ch.visits);
                    float ucb = q + u;
                    if (ucb > best_ucb) {
                        best_ucb = ucb;
                        best_c = fc + i;
                    }
                }
                cur = best_c;
                int mv = tree[cur].move;
                board[mv] = player;
                last_mv = mv;
                player = (player == 1) ? 2 : 1;
            }

            // 2. Evaluation & Expansion
            float leaf_value = 0.0f; // from `player` (node `cur`) perspective
            if (tree[cur].terminal == 1) {
                leaf_value = -1.0f; // Previous player made 5-in-a-row -> current player lost!
            } else if (tree[cur].terminal == 2) {
                leaf_value = 0.0f;
            } else {
                // Check if previous move won
                uint8_t prev_p = (player == 1) ? 2 : 1;
                if (last_mv >= 0 && check_win_at(board, last_mv, prev_p)) {
                    tree[cur].terminal = 1;
                    leaf_value = -1.0f;
                } else {
                    int empty_cnt = 0;
                    for (int i = 0; i < CELLS; ++i) if (board[i] == 0) empty_cnt++;
                    if (empty_cnt == 0) {
                        tree[cur].terminal = 2;
                        leaf_value = 0.0f;
                    } else {
                        // Fast tactical leaf check: if current player has immediate 5-win, exact value +1!
                        int leaf_win = find_immediate_win(board, player);
                        if (leaf_win >= 0) {
                            leaf_value = 0.99f;
                            float p_one[CELLS] = {0};
                            p_one[leaf_win] = 1.0f;
                            expand_node(cur, board, player, p_one, leaf_value, 1);
                        } else {
                            net.forward(board, player, last_mv, probs, leaf_value, sc);
                            expand_node(cur, board, player, probs, leaf_value, cfg.max_branch);
                        }
                    }
                }
            }

            // 3. Backpropagation
            float v = leaf_value;
            int node = cur;
            while (node >= 0) {
                tree[node].visits++;
                tree[node].value_sum += v;
                v = -v;
                node = tree[node].parent;
            }
        }

        // Extract policy visit distribution & best move
        int fc = tree[0].first_child, nc = tree[0].num_children;
        int total_v = 0, best_v = -1, best_mv = -1;
        for (int i = 0; i < nc; ++i) {
            int vis = tree[fc + i].visits;
            total_v += vis;
            if (vis > best_v) { best_v = vis; best_mv = tree[fc + i].move; }
        }
        if (total_v > 0) {
            for (int i = 0; i < nc; ++i) {
                out_pi[tree[fc + i].move] = (float)tree[fc + i].visits / (float)total_v;
            }
        } else if (nc > 0) {
            best_mv = tree[fc].move;
            out_pi[best_mv] = 1.0f;
        }
        out_best_move = best_mv;
        out_root_val = (tree[0].visits > 0) ? (tree[0].value_sum / (float)tree[0].visits) : root_v;
    }

private:
    void expand_node(int node_idx, const uint8_t* board, uint8_t player,
                     const float* probs, float nn_val, int max_branch) {
        tree[node_idx].nn_value = nn_val;
        uint8_t opp = (player == 1) ? 2 : 1;

        // If opponent has immediate 5-win, only blocking move(s) matter!
        int blk_list[8], nblk = 0;
        for (int i = 0; i < CELLS; ++i) {
            if (board[i] == 0 && eval_cell_threat(board, i / BSIZE, i % BSIZE, opp) >= 1.0f) {
                if (nblk < 8) blk_list[nblk++] = i;
            }
        }

        std::pair<float, int> cands[CELLS];
        int nc = 0;
        if (nblk > 0) {
            for (int k = 0; k < nblk; ++k) {
                int mv = blk_list[k];
                cands[nc++] = {probs[mv] + 1e-4f, mv};
            }
        } else {
            // Restrict to cells within distance 2 of any stone (or center if empty), plus high-prior moves
            bool any_stone = false;
            for (int i = 0; i < CELLS; ++i) if (board[i] != 0) { any_stone = true; break; }
            if (!any_stone) {
                // First move: center + near-center candidates
                for (int r = 5; r <= 9; ++r)
                    for (int c = 5; c <= 9; ++c)
                        cands[nc++] = {probs[r * BSIZE + c] + 1e-5f, r * BSIZE + c};
            } else {
                for (int i = 0; i < CELLS; ++i) {
                    if (board[i] != 0) continue;
                    int r = i / BSIZE, c = i % BSIZE;
                    bool near = false;
                    for (int dr = -2; dr <= 2 && !near; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= BSIZE) continue;
                        for (int dc = -2; dc <= 2; ++dc) {
                            int nc_c = c + dc;
                            if (nc_c >= 0 && nc_c < BSIZE && board[nr * BSIZE + nc_c] != 0) {
                                near = true; break;
                            }
                        }
                    }
                    if (near) cands[nc++] = {probs[i], i};
                }
            }
        }

        if (nc > max_branch) {
            std::nth_element(cands, cands + max_branch, cands + nc,
                [](const auto& a, const auto& b) { return a.first > b.first; });
            nc = max_branch;
        }
        float psum = 0.0f;
        for (int i = 0; i < nc; ++i) psum += cands[i].first;
        int fc = (int)tree.size();
        tree[node_idx].first_child = fc;
        tree[node_idx].num_children = nc;
        for (int i = 0; i < nc; ++i) {
            MCTSNode ch;
            ch.move = cands[i].second;
            ch.parent = node_idx;
            ch.prior = (psum > 0.0f) ? (cands[i].first / psum) : (1.0f / (float)nc);
            tree.push_back(ch);
        }
    }
};

// ============================================================
// 5. Strong Pattern+VCF Heuristic Bot (for Absolute Benchmark!)
// ============================================================
static int heuristic_best_move(const uint8_t* board, uint8_t player, std::mt19937& rng) {
    uint8_t opp = (player == 1) ? 2 : 1;
    int w = find_immediate_win(board, player);
    if (w >= 0) return w;
    int b = find_immediate_win(board, opp);
    if (b >= 0) return b;

    uint8_t tmp[CELLS];
    std::memcpy(tmp, board, CELLS);
    int vcf_mv = -1, vcf_nodes = 120;
    if (vcf_search(tmp, player, 6, vcf_mv, vcf_nodes) && vcf_mv >= 0) return vcf_mv;

    bool any_stone = false;
    for (int i = 0; i < CELLS; ++i) if (board[i] != 0) { any_stone = true; break; }
    if (!any_stone) return 7 * BSIZE + 7;

    float best_sc = -1e9f;
    int best_mv = -1;
    std::uniform_real_distribution<float> jitter(0.0f, 0.015f);
    for (int i = 0; i < CELLS; ++i) {
        if (board[i] != 0) continue;
        int r = i / BSIZE, c = i % BSIZE;
        bool near = false;
        for (int dr = -2; dr <= 2 && !near; ++dr) {
            int nr = r + dr; if (nr < 0 || nr >= BSIZE) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc_c = c + dc;
                if (nc_c >= 0 && nc_c < BSIZE && board[nr * BSIZE + nc_c] != 0) { near = true; break; }
            }
        }
        if (!near) continue;
        float atk = eval_cell_threat(board, r, c, player);
        float def = eval_cell_threat(board, r, c, opp);
        float center_bonus = 0.04f * (1.0f - (std::abs(r - 7) + std::abs(c - 7)) / 14.0f);
        float sc = atk * 1.15f + def * 1.02f + center_bonus + jitter(rng);
        if (atk >= 0.78f) sc += 2.0f;
        if (def >= 0.85f) sc += 1.6f;
        if (def >= 0.78f) sc += 1.1f;
        if (sc > best_sc) { best_sc = sc; best_mv = i; }
    }
    return best_mv;
}

// ============================================================
// 6. Opening Book Bank (26 Standard Renju + Folk Formations)
//    Format: sequence of (row, col) with H8 = (7, 7), row 0=top (15), row 14=bottom (1)
//    Wait: Standard (x=col 0..14 A..O, y=row 0..14 bottom-to-top or top-to-bottom symmetric via D4!)
// ============================================================
static int transform_cell(int cell, int sym) {
    int r = cell / BSIZE, c = cell % BSIZE;
    int rot = sym & 3;
    int flip = (sym >> 2) & 1;
    if (flip) c = BSIZE - 1 - c;
    for (int k = 0; k < rot; ++k) { int nr = c, nc = BSIZE - 1 - r; r = nr; c = nc; }
    return r * BSIZE + c;
}

static std::vector<std::vector<int>> load_openings(const std::string& path) {
    std::vector<std::vector<int>> ops;
    if (path.empty()) return ops;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::vector<int> seq;
        size_t pos = 0;
        while (pos < line.size()) {
            while (pos < line.size() && (line[pos] == ' ' || line[pos] == ',' || line[pos] == '\r')) pos++;
            if (pos >= line.size() || line[pos] == '#') break;
            int val = 0;
            bool ok = false;
            while (pos < line.size() && line[pos] >= '0' && line[pos] <= '9') {
                val = val * 10 + (line[pos] - '0'); pos++; ok = true;
            }
            if (ok && val >= 0 && val < CELLS) seq.push_back(val);
            else break;
        }
        if (!seq.empty()) ops.push_back(seq);
    }
    return ops;
}

// Binary training sample record (compact & fast to read in NumPy!)
#pragma pack(push, 1)
struct TrainSample {
    uint8_t board[CELLS];   // 225 bytes
    uint8_t player;         // 1 or 2
    int16_t last_move;      // -1 or 0..224
    int16_t opp_next_move;  // -1 or 0..224 (KataGo auxiliary target!)
    float value;            // game outcome z in {-1, 0, +1} from `player` perspective
    float pi[CELLS];        // 225 floats MCTS UCB visit distribution
    int8_t ownership[CELLS];// final board state from `player` perspective (+1 mine, -1 opp, 0 empty)
};
#pragma pack(pop)

// ============================================================
// 7. CLI Entry Points
// ============================================================
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  mcts_selfplay verify <model.bin>\n"
                  << "  mcts_selfplay selfplay <model.bin> <out_samples.bin> <num_games> <full_sims> <fast_sims> <openings.txt> <seed>\n"
                  << "  mcts_selfplay arena <model_a.bin> <model_b.bin> <num_games> <sims> <openings.txt> <seed>\n"
                  << "  mcts_selfplay vs_heuristic <model.bin> <num_games> <sims> <openings.txt> <seed>\n"
                  << "  mcts_selfplay featurize <in_boards.bin> <out_feats.bin>\n";
        return 1;
    }

    std::string cmd = argv[1];

    if (cmd == "verify") {
        NanoNet net;
        if (!net.load(argv[2])) { std::cerr << "Failed to load model\n"; return 1; }
        NanoNet::Scratch sc(net.in_ch, net.ch, net.mid, net.se_hid);
        uint8_t board[CELLS] = {0};
        // Kagetsu (Flower Moon) test position: H8(112)=B, H9(97)=W, I9(98)=B, I8(113)=W
        board[7 * 15 + 7] = 1;
        board[6 * 15 + 7] = 2;
        board[6 * 15 + 8] = 1;
        board[7 * 15 + 8] = 2;
        float probs[CELLS], val = 0.0f;
        net.forward(board, 1, 7 * 15 + 8, probs, val, sc);
        std::vector<std::pair<float, int>> top;
        for (int i = 0; i < CELLS; ++i) if (board[i] == 0) top.push_back({probs[i], i});
        std::sort(top.begin(), top.end(), std::greater<>());
        printf("VALUE=%.6f\n", val);
        for (int i = 0; i < 5; ++i) printf("TOP%d=%d:%.6f\n", i, top[i].second, top[i].first);
        // Benchmark 500 forward passes
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int k = 0; k < 500; ++k) net.forward(board, 1, 7 * 15 + 8, probs, val, sc);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("BENCH_SINGLE_THREAD=%.3f ms/eval (%.1f evals/s)\n", ms / 500.0, 500000.0 / ms);
        return 0;
    }

    if (cmd == "featurize") {
        // Fast batch feature extraction for Python SL training!
        // Input record: 225 uint8 board + 1 uint8 player + 2 int16 last_move = 228 bytes
        std::ifstream fin(argv[2], std::ios::binary);
        std::ofstream fout(argv[3], std::ios::binary);
        if (!fin || !fout) { std::cerr << "File error\n"; return 1; }
        fin.seekg(0, std::ios::end);
        size_t fsz = (size_t)fin.tellg();
        fin.seekg(0, std::ios::beg);
        size_t n = fsz / 228;
        std::vector<uint8_t> raw(n * 228);
        fin.read(reinterpret_cast<char*>(raw.data()), raw.size());
        std::vector<float> feats(n * IN_CH * CELLS);
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < (int64_t)n; ++i) {
            const uint8_t* rec = raw.data() + i * 228;
            uint8_t player = rec[CELLS];
            int16_t last_mv;
            std::memcpy(&last_mv, rec + CELLS + 1, 2);
            extract_features(rec, player, last_mv, feats.data() + i * IN_CH * CELLS);
        }
        fout.write(reinterpret_cast<const char*>(feats.data()), feats.size() * sizeof(float));
        printf("FEATURIZED %zu positions\n", n);
        return 0;
    }

    if (cmd == "selfplay") {
        NanoNet net;
        if (!net.load(argv[2])) { std::cerr << "Failed to load model\n"; return 1; }
        std::string out_path = argv[3];
        int num_games = std::atoi(argv[4]);
        int full_sims = std::atoi(argv[5]);
        int fast_sims = std::atoi(argv[6]);
        auto openings = load_openings(argv[7]);
        uint32_t base_seed = (uint32_t)std::atoi(argv[8]);

        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<TrainSample> all_samples;
        all_samples.reserve(num_games * 16);
        std::atomic<int> b_wins{0}, w_wins{0}, draws{0}, total_moves{0};

        #pragma omp parallel
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            std::mt19937 rng(base_seed + tid * 99991u + 13u);
            NanoNet::Scratch sc(net.in_ch, net.ch, net.mid, net.se_hid);
            MCTS mcts;
            std::vector<TrainSample> local_samples;

            #pragma omp for schedule(dynamic, 1)
            for (int g = 0; g < num_games; ++g) {
                uint8_t board[CELLS] = {0};
                uint8_t player = 1;
                int last_mv = -1;
                int ply = 0;

                // 65% start from diverse opening/formation book (with random D4 symmetry!), 35% free opening
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                if (!openings.empty() && u01(rng) < 0.65f) {
                    const auto& seq = openings[g % openings.size()];
                    int sym = rng() & 7;
                    for (int m : seq) {
                        int tm = transform_cell(m, sym);
                        if (board[tm] == 0) {
                            board[tm] = player;
                            last_mv = tm;
                            player = (player == 1) ? 2 : 1;
                            ply++;
                        }
                    }
                }

                struct StepRec {
                    uint8_t board[CELLS];
                    uint8_t player;
                    int16_t last_move;
                    int16_t chosen_move;
                    float pi[CELLS];
                    bool record_policy; // Playout Cap Randomization (KataGo!)
                };
                std::vector<StepRec> hist;
                hist.reserve(120);

                int winner = 0; // 1=Black, 2=White, 0=Draw
                while (ply < 180) {
                    // KataGo Playout Cap Randomization: 35% full MCTS (recorded), 65% fast MCTS
                    bool full_search = (u01(rng) < 0.35f) || (ply < 8);
                    MCTSConfig cfg;
                    cfg.sims = full_search ? full_sims : fast_sims;
                    cfg.use_noise = full_search;
                    cfg.use_vcf = true;
                    cfg.max_branch = full_search ? 36 : 24;

                    float pi[CELLS];
                    int best_mv = -1;
                    float root_v = 0.0f;
                    mcts.search(board, player, last_mv, net, sc, cfg, rng, pi, best_mv, root_v);

                    // Temperature sampling early (first 14 plies) for diverse exploration, argmax later
                    int chosen = best_mv;
                    if (ply < 14 && full_search) {
                        float temp = (ply < 8) ? 1.0f : 0.55f;
                        float wsum = 0.0f;
                        float wts[CELLS];
                        for (int i = 0; i < CELLS; ++i) {
                            wts[i] = (pi[i] > 0.0f) ? std::pow(pi[i], 1.0f / temp) : 0.0f;
                            wsum += wts[i];
                        }
                        if (wsum > 0.0f) {
                            float r = u01(rng) * wsum, acc = 0.0f;
                            for (int i = 0; i < CELLS; ++i) {
                                acc += wts[i];
                                if (acc >= r && board[i] == 0) { chosen = i; break; }
                            }
                        }
                    }

                    if (chosen < 0 || board[chosen] != 0) break;

                    StepRec sr;
                    std::memcpy(sr.board, board, CELLS);
                    sr.player = player;
                    sr.last_move = (int16_t)last_mv;
                    sr.chosen_move = (int16_t)chosen;
                    std::memcpy(sr.pi, pi, sizeof(pi));
                    sr.record_policy = full_search;
                    hist.push_back(sr);

                    board[chosen] = player;
                    last_mv = chosen;
                    ply++;
                    if (check_win_at(board, chosen, player)) {
                        winner = player;
                        break;
                    }
                    player = (player == 1) ? 2 : 1;
                }

                if (winner == 1) b_wins++;
                else if (winner == 2) w_wins++;
                else draws++;
                total_moves += (int)hist.size();

                // Save recorded steps with game outcome z, opponent next move, and final ownership!
                for (size_t i = 0; i < hist.size(); ++i) {
                    if (!hist[i].record_policy) continue;
                    TrainSample ts;
                    std::memcpy(ts.board, hist[i].board, CELLS);
                    ts.player = hist[i].player;
                    ts.last_move = hist[i].last_move;
                    ts.opp_next_move = (i + 1 < hist.size()) ? hist[i + 1].chosen_move : -1;
                    ts.value = (winner == 0) ? 0.0f : ((winner == hist[i].player) ? 1.0f : -1.0f);
                    std::memcpy(ts.pi, hist[i].pi, sizeof(ts.pi));
                    for (int k = 0; k < CELLS; ++k) {
                        if (board[k] == 0) ts.ownership[k] = 0;
                        else ts.ownership[k] = (board[k] == hist[i].player) ? 1 : -1;
                    }
                    local_samples.push_back(ts);
                }
            }

            #pragma omp critical
            {
                all_samples.insert(all_samples.end(), local_samples.begin(), local_samples.end());
            }
        }

        std::ofstream fout(out_path, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(all_samples.data()), all_samples.size() * sizeof(TrainSample));
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("SELFPLAY_DONE games=%d samples=%zu B=%d W=%d D=%d avg_ply=%.1f time=%.1fs\n",
               num_games, all_samples.size(), b_wins.load(), w_wins.load(), draws.load(),
               (double)total_moves.load() / std::max(1, num_games), sec);
        return 0;
    }

    if (cmd == "arena" || cmd == "vs_heuristic") {
        bool vs_h = (cmd == "vs_heuristic");
        NanoNet netA, netB;
        if (!netA.load(argv[2])) { std::cerr << "Failed to load model A\n"; return 1; }
        int argi = 3;
        if (!vs_h) {
            if (!netB.load(argv[argi++])) { std::cerr << "Failed to load model B\n"; return 1; }
        }
        int num_games = std::atoi(argv[argi++]);
        int sims = std::atoi(argv[argi++]);
        auto openings = load_openings(argv[argi++]);
        uint32_t base_seed = (uint32_t)std::atoi(argv[argi++]);

        std::atomic<int> a_wins{0}, b_wins{0}, draws{0};
        auto t0 = std::chrono::high_resolution_clock::now();

        #pragma omp parallel
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            std::mt19937 rng(base_seed + tid * 7919u + 7u);
            NanoNet::Scratch scA(netA.in_ch, netA.ch, netA.mid, netA.se_hid);
            NanoNet::Scratch scB(vs_h ? 6 : netB.in_ch, vs_h ? 40 : netB.ch,
                                 vs_h ? 56 : netB.mid, vs_h ? 16 : netB.se_hid);
            MCTS mcts;

            #pragma omp for schedule(dynamic, 1)
            for (int g = 0; g < num_games; ++g) {
                uint8_t board[CELLS] = {0};
                uint8_t player = 1;
                int last_mv = -1;
                int ply = 0;

                // Alternate colors on paired openings for fair evaluation!
                int a_color = (g % 2 == 0) ? 1 : 2;
                if (!openings.empty()) {
                    const auto& seq = openings[(g / 2) % openings.size()];
                    int sym = (g / 2) & 7;
                    for (int m : seq) {
                        int tm = transform_cell(m, sym);
                        if (board[tm] == 0) {
                            board[tm] = player;
                            last_mv = tm;
                            player = (player == 1) ? 2 : 1;
                            ply++;
                        }
                    }
                }

                MCTSConfig cfg;
                cfg.sims = sims;
                cfg.use_noise = false;
                cfg.use_vcf = true;
                cfg.max_branch = 36;

                int winner = 0;
                while (ply < 180) {
                    int mv = -1;
                    float pi[CELLS], rv = 0.0f;
                    if (player == a_color) {
                        mcts.search(board, player, last_mv, netA, scA, cfg, rng, pi, mv, rv);
                    } else if (vs_h) {
                        mv = heuristic_best_move(board, player, rng);
                    } else {
                        mcts.search(board, player, last_mv, netB, scB, cfg, rng, pi, mv, rv);
                    }
                    if (mv < 0 || board[mv] != 0) break;
                    board[mv] = player;
                    last_mv = mv;
                    ply++;
                    if (check_win_at(board, mv, player)) { winner = player; break; }
                    player = (player == 1) ? 2 : 1;
                }
                if (winner == a_color) a_wins++;
                else if (winner != 0) b_wins++;
                else draws++;
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double score = (a_wins.load() + 0.5 * draws.load()) / std::max(1, num_games);
        printf("%s_DONE games=%d A_win=%d B_win=%d draw=%d winrate=%.1f%% time=%.1fs\n",
               vs_h ? "VS_HEURISTIC" : "ARENA",
               num_games, a_wins.load(), b_wins.load(), draws.load(), score * 100.0, sec);
        return 0;
    }

    return 0;
}
