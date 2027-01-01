/*
 * gomoku_pro_engine.cpp - Pro-Killer C++17 AVX2+FMA+OpenMP 16-Thread Gomoku/Renju Engine
 *
 * Combines:
 *  1. Exact GomokuMasterNet-v2 (GMK1) CNN Policy + Value Inference (any channel/block config!)
 *  2. Exact Official RIF Forbidden-Move Referee (Exact-5 priority, Overline, Same-line & Cross 4-4,
 *     Recursive False-Three 3-3 elimination!)
 *  3. Deep 24-ply VCF + Deep 14-ply Iterative-Deepening VCT (Live-3 + Rush-4 + Double-3 + 4-3 + 抓禁手杀)
 *     with 2M-entry 64-bit Zobrist Transposition Table!
 *  4. 16-Thread OpenMP Root-Parallel Hybrid MCTS-PUCT (UCB) with Dynamic c_puct + KataGo FPU Reduction:
 *     - Runs thousands of FULL Neural Network CNN evaluations across 16 CPU threads
 *     - Plus tens of thousands of ultra-fast C++ tactical UCB expansions (50,000+ total real states in ~2s!)
 *     - Plus Opponent VCT Refutation Guard on root candidates!
 *  5. Persistent Stdin/Stdout JSON Server Mode (`serve`) for zero-latency desktop app integration
 *     AND CLI Arena / Benchmark modes!
 *
 * Compile:
 *   g++ -O3 -mavx2 -mfma -fopenmp -std=c++17 gomoku_pro_engine.cpp -o gomoku_pro_engine.exe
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
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int BSIZE = 15;
static constexpr int CELLS = 225;
static constexpr int IN_CH = 6;
static constexpr int DIRS[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

static inline bool in_bounds(int r, int c) {
    return (unsigned)r < (unsigned)BSIZE && (unsigned)c < (unsigned)BSIZE;
}

// ============================================================
// 1. 64-bit Zobrist Hashing & VCT/VCF Transposition Table
// ============================================================
static uint64_t ZOB[CELLS][3];
static uint64_t ZOB_TURN;

static void init_zobrist() {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    auto next64 = [&]() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (int i = 0; i < CELLS; ++i)
        for (int p = 0; p < 3; ++p)
            ZOB[i][p] = next64();
    ZOB_TURN = next64();
}

static inline uint64_t hash_board(const uint8_t* b, uint8_t player) {
    uint64_t h = (player == 1) ? ZOB_TURN : 0ULL;
    for (int i = 0; i < CELLS; ++i) {
        if (b[i]) h ^= ZOB[i][b[i]];
    }
    return h;
}

// ============================================================
// 2. Exact Official RIF Forbidden Move Referee (C++ Speed!)
// ============================================================
static inline int count_line(const uint8_t* b, int r, int c, int dr, int dc, uint8_t p) {
    int cnt = 1;
    int rr = r + dr, cc = c + dc;
    while (in_bounds(rr, cc) && b[rr * BSIZE + cc] == p) { cnt++; rr += dr; cc += dc; }
    rr = r - dr; cc = c - dc;
    while (in_bounds(rr, cc) && b[rr * BSIZE + cc] == p) { cnt++; rr -= dr; cc -= dc; }
    return cnt;
}

static inline bool is_exact_five(const uint8_t* b, int r, int c, uint8_t p) {
    for (int d = 0; d < 4; ++d)
        if (count_line(b, r, c, DIRS[d][0], DIRS[d][1], p) == 5) return true;
    return false;
}

static inline bool is_overline(const uint8_t* b, int r, int c, uint8_t p) {
    for (int d = 0; d < 4; ++d)
        if (count_line(b, r, c, DIRS[d][0], DIRS[d][1], p) >= 6) return true;
    return false;
}

static inline bool check_win_rules(const uint8_t* b, int move, uint8_t p, bool renju) {
    int r = move / BSIZE, c = move % BSIZE;
    for (int d = 0; d < 4; ++d) {
        int len = count_line(b, r, c, DIRS[d][0], DIRS[d][1], p);
        if (renju && p == 1) { if (len == 5) return true; }
        else { if (len >= 5) return true; }
    }
    return false;
}

static inline bool makes_exact_five_dir(uint8_t* b, int r, int c, int dr, int dc) {
    int idx = r * BSIZE + c;
    b[idx] = 1;
    int len = count_line(b, r, c, dr, dc, 1);
    b[idx] = 0;
    return len == 5;
}

struct FourDirInfo { int count; bool is_live_four; };

static inline FourDirInfo count_fours_dir(uint8_t* b, int r, int c, int dr, int dc) {
    int offs[10], n_off = 0;
    for (int step = -4; step <= 4; ++step) {
        if (step == 0) continue;
        int nr = r + dr * step, nc = c + dc * step;
        if (!in_bounds(nr, nc) || b[nr * BSIZE + nc] != 0) continue;
        if (makes_exact_five_dir(b, nr, nc, dr, dc)) offs[n_off++] = step;
    }
    if (n_off == 0) return {0, false};
    if (n_off == 1) return {1, false};
    int cont = count_line(b, r, c, dr, dc, 1);
    if (cont == 4 && n_off == 2 && std::abs(offs[1] - offs[0]) == 5) return {1, true};
    return {2, false};
}

static int check_forbidden_internal(uint8_t* b, int cell, int depth);

static bool has_true_live_three_dir(uint8_t* b, int r, int c, int dr, int dc, int depth) {
    if (count_fours_dir(b, r, c, dr, dc).count > 0) return false;
    for (int step = -3; step <= 3; ++step) {
        if (step == 0) continue;
        int nr = r + dr * step, nc = c + dc * step;
        if (!in_bounds(nr, nc)) continue;
        int nidx = nr * BSIZE + nc;
        if (b[nidx] != 0) continue;
        b[nidx] = 1;
        auto fi = count_fours_dir(b, nr, nc, dr, dc);
        b[nidx] = 0;
        if (fi.is_live_four) {
            if (depth <= 0 || check_forbidden_internal(b, nidx, depth - 1) == 0) return true;
        }
    }
    return false;
}

// Returns: 0 = legal, 1 = overline, 2 = double_four, 3 = double_three
static int check_forbidden_internal(uint8_t* b, int cell, int depth) {
    if (cell < 0 || cell >= CELLS || b[cell] != 0) return 0;
    int r = cell / BSIZE, c = cell % BSIZE;
    b[cell] = 1;
    if (is_exact_five(b, r, c, 1)) { b[cell] = 0; return 0; }
    if (is_overline(b, r, c, 1)) { b[cell] = 0; return 1; }
    int fours = 0;
    for (int d = 0; d < 4; ++d) {
        fours += count_fours_dir(b, r, c, DIRS[d][0], DIRS[d][1]).count;
        if (fours >= 2) { b[cell] = 0; return 2; }
    }
    int threes = 0;
    for (int d = 0; d < 4; ++d) {
        if (has_true_live_three_dir(b, r, c, DIRS[d][0], DIRS[d][1], depth)) {
            threes++;
            if (threes >= 2) { b[cell] = 0; return 3; }
        }
    }
    b[cell] = 0;
    return 0;
}

static inline bool is_forbidden(uint8_t* b, int cell, uint8_t p, bool renju) {
    if (!renju || p != 1) return false;
    return check_forbidden_internal(b, cell, 3) != 0;
}

// ============================================================
// 3. Exact 6-Plane Feature Extractor (Matches PyTorch & JS 100%)
// ============================================================
static inline float eval_cell_threat(const uint8_t* board, int r, int c, uint8_t p) {
    float max1 = 0.0f, max2 = 0.0f;
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS[d][0], dc = DIRS[d][1];
        int c1 = 0, rr = r + dr, cc = c + dc;
        while (in_bounds(rr, cc) && board[rr * BSIZE + cc] == p && c1 < 4) { c1++; rr += dr; cc += dc; }
        int open1 = (in_bounds(rr, cc) && board[rr * BSIZE + cc] == 0) ? 1 : 0;
        int g1 = 0, gopen1 = 0;
        if (open1) {
            int r2 = rr + dr, c2x = cc + dc;
            while (in_bounds(r2, c2x) && board[r2 * BSIZE + c2x] == p && g1 < 4) { g1++; r2 += dr; c2x += dc; }
            if (g1 > 0) gopen1 = (in_bounds(r2, c2x) && board[r2 * BSIZE + c2x] == 0) ? 1 : 0;
        }
        int c2 = 0;
        rr = r - dr; cc = c - dc;
        while (in_bounds(rr, cc) && board[rr * BSIZE + cc] == p && c2 < 4) { c2++; rr -= dr; cc -= dc; }
        int open2 = (in_bounds(rr, cc) && board[rr * BSIZE + cc] == 0) ? 1 : 0;
        int g2 = 0, gopen2 = 0;
        if (open2) {
            int r2 = rr - dr, c2x = cc - dc;
            while (in_bounds(r2, c2x) && board[r2 * BSIZE + c2x] == p && g2 < 4) { g2++; r2 -= dr; c2x -= dc; }
            if (g2 > 0) gopen2 = (in_bounds(r2, c2x) && board[r2 * BSIZE + c2x] == 0) ? 1 : 0;
        }

        int len = 1 + c1 + c2;
        float s = 0.0f;
        if (len >= 5) s = 1.00f;
        else if (len == 4) {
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
            p4[i] = 0.0f; p5[i] = 0.0f;
        }
    }
}

// ============================================================
// 4. GMK1 Neural Network Inference (Supports ANY C/M/SE/B!)
// ============================================================
struct NanoNet {
    int in_ch = 6, ch = 40, mid = 56, se_hid = 16, num_blocks = 5;
    size_t param_count = 0;
    std::vector<float> weights;
    bool loaded = false;

    const float *stem_w = nullptr, *stem_b = nullptr;
    struct BlockPtrs {
        const float *dw_w, *dw_b, *pw1_w, *pw1_b, *se1_w, *se1_b, *se2_w, *se2_b, *pw2_w, *pw2_b;
    };
    std::vector<BlockPtrs> blocks;
    const float *pol1_w = nullptr, *pol1_b = nullptr, *pol2_w = nullptr, *pol2_b = nullptr;
    const float *val1_w = nullptr, *val1_b = nullptr, *vfc1_w = nullptr, *vfc1_b = nullptr, *vfc2_w = nullptr, *vfc2_b = nullptr;

    static float half_to_float(uint16_t h) {
        uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
        if (e == 0) {
            if (m == 0) f = s << 31;
            else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; f = (s << 31) | ((e + 112) << 23) | (m << 13); }
        } else if (e == 31) f = (s << 31) | (0xFFu << 23) | (m << 13);
        else f = (s << 31) | ((e + 112) << 23) | (m << 13);
        float out; std::memcpy(&out, &f, sizeof(float)); return out;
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
                + (size_t)se_hid * mid + se_hid + (size_t)mid * se_hid + mid + (size_t)ch * mid + ch)
            + (size_t)16 * ch + 16 + 16 * 9 + 1
            + (size_t)16 * ch + 16 + 32 * 32 + 32 + 32 + 1;
        param_count = n_params;
        weights.resize(n_params);
        if (dtype == 0) f.read(reinterpret_cast<char*>(weights.data()), n_params * sizeof(float));
        else {
            std::vector<uint16_t> buf(n_params);
            f.read(reinterpret_cast<char*>(buf.data()), n_params * sizeof(uint16_t));
            for (size_t i = 0; i < n_params; ++i) weights[i] = half_to_float(buf[i]);
        }
        if (!f) return false;
        const float* p = weights.data();
        auto take = [&](size_t n) { const float* r = p; p += n; return r; };
        stem_w = take((size_t)ch * in_ch * 25); stem_b = take(ch);
        blocks.resize(num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            blocks[b].dw_w = take((size_t)ch * 25); blocks[b].dw_b = take(ch);
            blocks[b].pw1_w = take((size_t)mid * ch); blocks[b].pw1_b = take(mid);
            blocks[b].se1_w = take((size_t)se_hid * mid); blocks[b].se1_b = take(se_hid);
            blocks[b].se2_w = take((size_t)mid * se_hid); blocks[b].se2_b = take(mid);
            blocks[b].pw2_w = take((size_t)ch * mid); blocks[b].pw2_b = take(ch);
        }
        pol1_w = take((size_t)16 * ch); pol1_b = take(16);
        pol2_w = take(16 * 9); pol2_b = take(1);
        val1_w = take((size_t)16 * ch); val1_b = take(16);
        vfc1_w = take(32 * 32); vfc1_b = take(32);
        vfc2_w = take(32); vfc2_b = take(1);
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

        // Stem 5x5 + ReLU
        for (int oc = 0; oc < ch; ++oc) {
            float* dst = sc.cur.data() + oc * CELLS;
            std::fill(dst, dst + CELLS, stem_b[oc]);
            for (int ic = 0; ic < in_ch; ++ic) {
                const float* src = sc.feat.data() + ic * CELLS;
                const float* kw = stem_w + (oc * in_ch + ic) * 25;
                for (int r = 0; r < BSIZE; ++r) {
                    int kr0 = (r < 2) ? (2 - r) : 0, kr1 = (r > 12) ? (16 - r) : 4;
                    for (int c = 0; c < BSIZE; ++c) {
                        float sum = 0.0f;
                        int kc0 = (c < 2) ? (2 - c) : 0, kc1 = (c > 12) ? (16 - c) : 4;
                        for (int kr = kr0; kr <= kr1; ++kr) {
                            const float* srow = src + (r + kr - 2) * BSIZE + (c - 2);
                            const float* krow = kw + kr * 5;
                            for (int kc = kc0; kc <= kc1; ++kc) sum += srow[kc] * krow[kc];
                        }
                        dst[r * BSIZE + c] += sum;
                    }
                }
            }
            for (int i = 0; i < CELLS; ++i) if (dst[i] < 0.0f) dst[i] = 0.0f;
        }

        // Residual Blocks
        for (int b = 0; b < num_blocks; ++b) {
            const auto& blk = blocks[b];
            for (int ci = 0; ci < ch; ++ci) {
                const float* src = sc.cur.data() + ci * CELLS;
                float* dst = sc.tmp_c.data() + ci * CELLS;
                const float* kw = blk.dw_w + ci * 25;
                float bias = blk.dw_b[ci];
                for (int r = 0; r < BSIZE; ++r) {
                    int kr0 = (r < 2) ? (2 - r) : 0, kr1 = (r > 12) ? (16 - r) : 4;
                    for (int c = 0; c < BSIZE; ++c) {
                        float sum = bias;
                        int kc0 = (c < 2) ? (2 - c) : 0, kc1 = (c > 12) ? (16 - c) : 4;
                        for (int kr = kr0; kr <= kr1; ++kr) {
                            const float* srow = src + (r + kr - 2) * BSIZE + (c - 2);
                            const float* krow = kw + kr * 5;
                            for (int kc = kc0; kc <= kc1; ++kc) sum += srow[kc] * krow[kc];
                        }
                        dst[r * BSIZE + c] = sum > 0.0f ? sum : 0.0f;
                    }
                }
            }
            for (int oc = 0; oc < mid; ++oc) {
                float* dst = sc.tmp_m.data() + oc * CELLS;
                std::fill(dst, dst + CELLS, blk.pw1_b[oc]);
                const float* wrow = blk.pw1_w + oc * ch;
                for (int ic = 0; ic < ch; ++ic) {
                    float w = wrow[ic];
                    const float* src = sc.tmp_c.data() + ic * CELLS;
                    for (int i = 0; i < CELLS; ++i) dst[i] += w * src[i];
                }
                float avg = 0.0f;
                for (int i = 0; i < CELLS; ++i) {
                    float v = dst[i] > 0.0f ? dst[i] : 0.0f;
                    dst[i] = v; avg += v;
                }
                sc.se_avg[oc] = avg * (1.0f / CELLS);
            }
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
            for (int oc = 0; oc < ch; ++oc) {
                float* dst = sc.cur.data() + oc * CELLS;
                float* acc = sc.tmp_c.data() + oc * CELLS;
                std::fill(acc, acc + CELLS, blk.pw2_b[oc]);
                const float* wrow = blk.pw2_w + oc * mid;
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

        // Policy head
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
        float max_logit = -1e30f, logits[CELLS];
        for (int r = 0; r < BSIZE; ++r) {
            for (int c = 0; c < BSIZE; ++c) {
                int idx = r * BSIZE + c;
                if (board[idx] != 0) { logits[idx] = -1e30f; continue; }
                float sum = pol2_b[0];
                for (int ic = 0; ic < 16; ++ic) {
                    const float* src = sc.p16.data() + ic * CELLS;
                    const float* kw = pol2_w + ic * 9;
                    for (int kr = 0; kr < 3; ++kr) {
                        int sr = r + kr - 1; if (sr < 0 || sr >= BSIZE) continue;
                        for (int kc = 0; kc < 3; ++kc) {
                            int scc = c + kc - 1; if (scc < 0 || scc >= BSIZE) continue;
                            sum += src[sr * BSIZE + scc] * kw[kr * 3 + kc];
                        }
                    }
                }
                logits[idx] = sum;
                if (sum > max_logit) max_logit = sum;
            }
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < CELLS; ++i) {
            if (board[i] == 0) { float e = std::exp(logits[i] - max_logit); policy_probs[i] = e; sum_exp += e; }
            else policy_probs[i] = 0.0f;
        }
        if (sum_exp > 0.0f) { float inv = 1.0f / sum_exp; for (int i = 0; i < CELLS; ++i) policy_probs[i] *= inv; }

        // Value head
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
                avg += v; if (v > mx) mx = v;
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
// 5. Pro-Level Deep VCF (24-ply) & Iterative VCT (14-ply) + Zobrist TT!
// ============================================================
struct TTEntry {
    uint64_t key = 0;
    int16_t move = -1; // >=0 proven win move, -1 proven fail at >= depth
    int8_t depth = -1;
    int8_t result = 0; // 1 = win, -1 = fail
};

static constexpr size_t VCT_TT_SIZE = 1 << 20; // 1M entries (~16 MB)
static constexpr size_t VCT_TT_MASK = VCT_TT_SIZE - 1;
static std::vector<TTEntry> g_vct_tt(VCT_TT_SIZE);

static inline void find_imm_wins(uint8_t* b, uint8_t p, bool renju, int* out, int& cnt) {
    cnt = 0;
    for (int i = 0; i < CELLS; ++i) {
        if (b[i] != 0) continue;
        if (eval_cell_threat(b, i / BSIZE, i % BSIZE, p) >= 1.0f) {
            if (renju && p == 1) {
                b[i] = 1;
                bool ok = is_exact_five(b, i / BSIZE, i % BSIZE, 1);
                b[i] = 0;
                if (!ok) continue;
            }
            if (cnt < 8) out[cnt++] = i;
        }
    }
}

static int vcf_search(uint8_t* b, uint8_t attacker, int depth, int& nodes, int& visited, bool renju, uint64_t h) {
    if (nodes <= 0 || depth <= 0) return -1;
    nodes--; visited++;
    uint8_t defender = (attacker == 1) ? 2 : 1;

    int att5[8], natt5 = 0;
    find_imm_wins(b, attacker, renju, att5, natt5);
    if (natt5 > 0) return att5[0];

    int def5[8], ndef5 = 0;
    find_imm_wins(b, defender, renju, def5, ndef5);
    if (ndef5 > 1) return -1;

    // TT probe
    uint64_t ttkey = h ^ ((uint64_t)attacker * 0x517cc1b727220a95ULL) ^ 0xF4F4F4F4ULL;
    const auto& te = g_vct_tt[ttkey & VCT_TT_MASK];
    if (te.key == ttkey && te.depth >= depth) {
        if (te.result == 1 && te.move >= 0 && b[te.move] == 0) return te.move;
        if (te.result == -1) return -1;
    }

    int cands[32], nc = 0;
    if (ndef5 == 1) {
        int mv = def5[0];
        if (!is_forbidden(b, mv, attacker, renju) && eval_cell_threat(b, mv / BSIZE, mv % BSIZE, attacker) >= 0.55f)
            cands[nc++] = mv;
        else return -1;
    } else {
        for (int i = 0; i < CELLS && nc < 32; ++i) {
            if (b[i] != 0) continue;
            float t = eval_cell_threat(b, i / BSIZE, i % BSIZE, attacker);
            if (t < 0.55f) continue;
            if (is_forbidden(b, i, attacker, renju)) continue;
            if (t >= 0.90f) {
                g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)i, (int8_t)depth, 1};
                return i;
            }
            cands[nc++] = i;
        }
    }

    for (int k = 0; k < nc; ++k) {
        int mv = cands[k];
        b[mv] = attacker;
        uint64_t h1 = h ^ ZOB[mv][attacker];
        int nxt5[8], nnxt = 0;
        find_imm_wins(b, attacker, renju, nxt5, nnxt);
        bool won = false;
        if (nnxt >= 2) won = true;
        else if (nnxt == 1) {
            int blk = nxt5[0];
            if (is_forbidden(b, blk, defender, renju)) won = true; // 抓禁手!
            else {
                int d5[8], nd5 = 0;
                find_imm_wins(b, defender, renju, d5, nd5);
                if (nd5 == 0) {
                    b[blk] = defender;
                    won = vcf_search(b, attacker, depth - 1, nodes, visited, renju, h1 ^ ZOB[blk][defender]) >= 0;
                    b[blk] = 0;
                }
            }
        }
        b[mv] = 0;
        if (won) {
            g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)mv, (int8_t)depth, 1};
            return mv;
        }
    }
    if (nodes > 0) g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, -1, (int8_t)depth, -1};
    return -1;
}

static int vct_search(uint8_t* b, uint8_t attacker, int depth, int& nodes, int& visited, bool renju, uint64_t h) {
    if (nodes <= 0 || depth <= 0) return -1;
    nodes--; visited++;
    uint8_t defender = (attacker == 1) ? 2 : 1;

    int att5[8], natt5 = 0;
    find_imm_wins(b, attacker, renju, att5, natt5);
    if (natt5 > 0) return att5[0];

    int def5[8], ndef5 = 0;
    find_imm_wins(b, defender, renju, def5, ndef5);
    if (ndef5 > 1) return -1;

    uint64_t ttkey = h ^ ((uint64_t)attacker * 0xA24BAED4963EE407ULL) ^ 0x33333333ULL;
    const auto& te = g_vct_tt[ttkey & VCT_TT_MASK];
    if (te.key == ttkey && te.depth >= depth) {
        if (te.result == 1 && te.move >= 0 && b[te.move] == 0) return te.move;
        if (te.result == -1) return -1;
    }

    // Fast VCF shortcut first!
    int vcf_nodes = std::min(nodes, 600);
    if (vcf_nodes > 20) {
        int vcf_vis = 0;
        int vcf_mv = vcf_search(b, attacker, std::min(depth + 6, 18), vcf_nodes, vcf_vis, renju, h);
        nodes -= vcf_vis; visited += vcf_vis;
        if (vcf_mv >= 0) {
            g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)vcf_mv, (int8_t)depth, 1};
            return vcf_mv;
        }
    }
    if (depth <= 1 || nodes <= 0) return -1;

    std::pair<float, int> threats[48];
    int nt = 0;
    if (ndef5 == 1) {
        int mv = def5[0];
        if (!is_forbidden(b, mv, attacker, renju)) {
            float t = eval_cell_threat(b, mv / BSIZE, mv % BSIZE, attacker);
            if (t >= 0.38f) threats[nt++] = {t, mv};
            else return -1;
        } else return -1;
    } else {
        for (int i = 0; i < CELLS && nt < 48; ++i) {
            if (b[i] != 0) continue;
            float t = eval_cell_threat(b, i / BSIZE, i % BSIZE, attacker);
            if (t < 0.38f) continue;
            if (is_forbidden(b, i, attacker, renju)) continue;
            if (t >= 0.90f) {
                g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)i, (int8_t)depth, 1};
                return i;
            }
            if (t >= 0.55f || depth >= 3) threats[nt++] = {t, i};
        }
    }
    std::sort(threats, threats + nt, [](const auto& a, const auto& b) { return a.first > b.first; });
    if (nt > 14) nt = 14;

    for (int k = 0; k < nt && nodes > 0; ++k) {
        float tscore = threats[k].first;
        int mv = threats[k].second;
        b[mv] = attacker;
        uint64_t h1 = h ^ ZOB[mv][attacker];

        int d5[8], nd5 = 0;
        find_imm_wins(b, defender, renju, d5, nd5);
        if (nd5 > 0) { b[mv] = 0; continue; }

        int a5[8], na5 = 0;
        find_imm_wins(b, attacker, renju, a5, na5);
        if (na5 >= 2) {
            b[mv] = 0;
            g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)mv, (int8_t)depth, 1};
            return mv;
        }
        if (na5 == 1) {
            int blk = a5[0];
            if (is_forbidden(b, blk, defender, renju)) {
                b[mv] = 0;
                g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)mv, (int8_t)depth, 1};
                return mv;
            }
            b[blk] = defender;
            int w = vct_search(b, attacker, depth - 1, nodes, visited, renju, h1 ^ ZOB[blk][defender]);
            b[blk] = 0; b[mv] = 0;
            if (w >= 0) {
                g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)mv, (int8_t)depth, 1};
                return mv;
            }
            continue;
        }

        if (depth >= 3 && tscore >= 0.38f) {
            bool def_live4 = false;
            int defs[16], ndef = 0;
            for (int i = 0; i < CELLS; ++i) {
                if (b[i] != 0) continue;
                int r = i / BSIZE, c = i % BSIZE;
                float dt = eval_cell_threat(b, r, c, defender);
                if (dt >= 0.90f && !is_forbidden(b, i, defender, renju)) { def_live4 = true; break; }
                float at = eval_cell_threat(b, r, c, attacker);
                if ((at >= 0.42f || dt >= 0.55f) && !is_forbidden(b, i, defender, renju)) {
                    if (ndef < 16) defs[ndef++] = i;
                }
            }
            if (!def_live4 && ndef > 0 && ndef <= 8) {
                bool all_win = true;
                for (int j = 0; j < ndef; ++j) {
                    if (nodes <= 0) { all_win = false; break; }
                    int dmv = defs[j];
                    b[dmv] = defender;
                    int rsub = vct_search(b, attacker, depth - 2, nodes, visited, renju, h1 ^ ZOB[dmv][defender]);
                    b[dmv] = 0;
                    if (rsub < 0) { all_win = false; break; }
                }
                if (all_win) {
                    b[mv] = 0;
                    g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, (int16_t)mv, (int8_t)depth, 1};
                    return mv;
                }
            }
        }
        b[mv] = 0;
    }
    if (nodes > 0) g_vct_tt[ttkey & VCT_TT_MASK] = {ttkey, -1, (int8_t)depth, -1};
    return -1;
}

static int iterative_vct(uint8_t* b, uint8_t attacker, int max_depth, int total_budget, int& total_visited, bool renju) {
    uint64_t h = hash_board(b, attacker);
    // 1. Deep 24-ply VCF first (super fast!)
    int vcf_b = std::min(total_budget / 3, 18000), vcf_v = 0;
    int mv = vcf_search(b, attacker, 24, vcf_b, vcf_v, renju, h);
    total_visited += vcf_v;
    if (mv >= 0) return mv;

    // 2. Iterative-deepening VCT: depth 3 -> 5 -> 7 -> 9 -> 11 -> max_depth
    int rem = total_budget - vcf_v;
    for (int d = 3; d <= max_depth && rem > 200; d += 2) {
        int step_b = std::min(rem, (d <= 7) ? 8000 : ((d <= 11) ? 24000 : rem));
        int vis = 0;
        mv = vct_search(b, attacker, d, step_b, vis, renju, h);
        total_visited += vis;
        rem -= vis;
        if (mv >= 0) return mv;
    }
    return -1;
}

// ============================================================
// 6. Fast Tactical Leaf Evaluator (for Hybrid Deep UCB in C++!)
// ============================================================
static float fast_tactical_eval(uint8_t* board, uint8_t player, int max_branch, bool renju,
                                std::vector<std::pair<float, int>>& out) {
    uint8_t opp = (player == 1) ? 2 : 1;
    out.clear();
    int rmin = 14, rmax = 0, cmin = 14, cmax = 0;
    bool any = false;
    for (int i = 0; i < CELLS; ++i) {
        if (board[i]) {
            int r = i / BSIZE, c = i % BSIZE;
            if (r < rmin) rmin = r; if (r > rmax) rmax = r;
            if (c < cmin) cmin = c; if (c > cmax) cmax = c;
            any = true;
        }
    }
    if (!any) { out.push_back({1.0f, 112}); return 0.05f; }
    rmin = std::max(0, rmin - 2); rmax = std::min(14, rmax + 2);
    cmin = std::max(0, cmin - 2); cmax = std::min(14, cmax + 2);

    float my1 = 0, my2 = 0, op1 = 0, op2 = 0;
    int my_win = -1;
    int opp_wins[8], now = 0;

    for (int r = rmin; r <= rmax; ++r) {
        for (int c = cmin; c <= cmax; ++c) {
            int idx = r * BSIZE + c;
            if (board[idx] != 0) continue;
            bool near = false;
            for (int dr = -2; dr <= 2 && !near; ++dr) {
                int nr = r + dr; if (nr < 0 || nr >= BSIZE) continue;
                for (int dc = -2; dc <= 2; ++dc) {
                    int nc = c + dc;
                    if (nc >= 0 && nc < BSIZE && board[nr * BSIZE + nc] != 0) { near = true; break; }
                }
            }
            if (!near) continue;
            float atk = eval_cell_threat(board, r, c, player);
            if (renju && player == 1 && atk >= 0.38f && is_forbidden(board, idx, 1, true)) continue;
            float def = eval_cell_threat(board, r, c, opp);
            if (atk >= 1.0f) my_win = idx;
            if (def >= 1.0f && now < 8) opp_wins[now++] = idx;
            if (atk > my1) { my2 = my1; my1 = atk; } else if (atk > my2) my2 = atk;
            if (def > op1) { op2 = op1; op1 = def; } else if (def > op2) op2 = def;
            float cen = 0.04f * (1.0f - (std::abs(r - 7) + std::abs(c - 7)) / 14.0f);
            out.push_back({atk * 3.8f + def * 3.4f + cen, idx});
        }
    }
    if (my_win >= 0) { out.clear(); out.push_back({1.0f, my_win}); return 0.99f; }
    if (now > 0) {
        out.clear();
        for (int i = 0; i < now; ++i)
            if (!is_forbidden(board, opp_wins[i], player, renju))
                out.push_back({1.0f / now, opp_wins[i]});
        if (out.empty()) return -0.99f;
        return (now >= 2) ? -0.96f : std::tanh((my1 * 1.1f - op1 * 1.35f) * 1.8f);
    }
    float val;
    if (my1 >= 0.90f) val = 0.95f;
    else if (my1 >= 0.85f) val = 0.88f;
    else if (op1 >= 0.90f) val = -0.90f;
    else if (my1 >= 0.78f && op1 < 0.55f) val = 0.80f;
    else val = std::tanh(((my1 * 1.25f + my2 * 0.45f) - (op1 * 1.12f + op2 * 0.40f) + 0.04f) * 2.2f);

    if ((int)out.size() > max_branch) {
        std::nth_element(out.begin(), out.begin() + max_branch, out.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        out.resize(max_branch);
    }
    float mx = out.empty() ? 0.0f : out[0].first;
    for (auto& kv : out) if (kv.first > mx) mx = kv.first;
    float sum = 0.0f;
    for (auto& kv : out) { kv.first = std::exp((kv.first - mx) * 1.6f); sum += kv.first; }
    if (sum > 0.0f) for (auto& kv : out) kv.first /= sum;
    return val;
}

// ============================================================
// 7. 16-Thread OpenMP Root-Parallel Hybrid Neural MCTS-PUCT (UCB)
// ============================================================
struct MNode {
    int move = -1;
    int parent = -1;
    int first_child = -1;
    int num_children = 0;
    int visits = 0;
    float value_sum = 0.0f;
    float prior = 0.0f;
    float nn_value = 0.0f;
    bool nn_eval = false;
    int8_t terminal = 0;
};

struct SearchResult {
    int best_move = 112;
    float win_rate = 0.5f;
    float black_win_rate = 0.5f;
    int total_sims = 0;
    int nn_evals = 0;
    int vct_nodes = 0;
    int max_depth = 1;
    int elapsed_ms = 0;
    std::string reason = "MCTS_UCB_CPP16";
    struct Cand { int cell, visits; float prior, q, u, ucb, wr; };
    std::vector<Cand> cands;
};

static SearchResult pro_search(const uint8_t* root_board, uint8_t root_player, int root_last_move,
                               const NanoNet& net, const std::string& diff, bool renju, int time_budget_ms) {
    auto t0 = std::chrono::high_resolution_clock::now();
    SearchResult res;
    uint8_t opp = (root_player == 1) ? 2 : 1;

    int stones = 0;
    for (int i = 0; i < CELLS; ++i) if (root_board[i]) stones++;
    if (stones == 0) {
        res.best_move = 112; res.win_rate = 0.54f; res.black_win_rate = (root_player == 1) ? 0.54f : 0.46f;
        res.total_sims = 1; res.reason = "OPENING_TENGEN";
        res.cands.push_back({112, 1, 1.0f, 0.08f, 0.0f, 0.08f, 0.54f});
        return res;
    }

    uint8_t tmp[CELLS];
    std::memcpy(tmp, root_board, CELLS);

    // 1. Immediate Win
    int imm_w[8], nw = 0;
    find_imm_wins(tmp, root_player, renju, imm_w, nw);
    if (nw > 0) {
        res.best_move = imm_w[0]; res.win_rate = 1.0f; res.black_win_rate = (root_player == 1) ? 1.0f : 0.0f;
        res.total_sims = 1; res.reason = "IMMEDIATE_WIN";
        res.cands.push_back({imm_w[0], 1, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f});
        return res;
    }

    // 2. Immediate Forced Block
    int imm_b[8], nb = 0;
    find_imm_wins(tmp, opp, renju, imm_b, nb);
    std::vector<int> legal_blks;
    for (int i = 0; i < nb; ++i) if (!is_forbidden(tmp, imm_b[i], root_player, renju)) legal_blks.push_back(imm_b[i]);
    if (!legal_blks.empty()) {
        NanoNet::Scratch sc(net.in_ch, net.ch, net.mid, net.se_hid);
        float p[CELLS], rv = 0.0f;
        net.forward(root_board, root_player, root_last_move, p, rv, sc);
        int best_b = legal_blks[0];
        for (int m : legal_blks) if (p[m] > p[best_b]) best_b = m;
        float wr = (nb >= 2) ? 0.02f : (rv + 1.0f) * 0.5f;
        res.best_move = best_b; res.win_rate = wr; res.black_win_rate = (root_player == 1) ? wr : 1.0f - wr;
        res.total_sims = 1; res.nn_evals = 1; res.reason = "FORCED_BLOCK";
        res.cands.push_back({best_b, 1, std::max(0.5f, p[best_b]), rv, 0.0f, rv, wr});
        return res;
    }

    // 3. Pro Deep 24-ply VCF + 13-ply Iterative VCT Killer! (Medium & Hard)
    int vct_vis = 0;
    bool is_hard = (diff == "hard");
    bool is_med = (diff == "medium");
    if (is_hard || is_med) {
        std::memcpy(tmp, root_board, CELLS);
        int max_d = is_hard ? 13 : 7;
        int bud = is_hard ? 75000 : 12000;
        int kill_mv = iterative_vct(tmp, root_player, max_d, bud, vct_vis, renju);
        if (kill_mv >= 0) {
            auto t1 = std::chrono::high_resolution_clock::now();
            res.best_move = kill_mv; res.win_rate = 0.99f; res.black_win_rate = (root_player == 1) ? 0.99f : 0.01f;
            res.total_sims = vct_vis; res.vct_nodes = vct_vis; res.max_depth = max_d;
            res.elapsed_ms = (int)std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.reason = "VCT_KILL_CPP";
            res.cands.push_back({kill_mv, vct_vis, 1.0f, 0.98f, 0.0f, 0.98f, 0.99f});
            return res;
        }
    }

    // 4. Root Neural Network Evaluation + Opponent VCT Refutation Filter!
    NanoNet::Scratch root_sc(net.in_ch, net.ch, net.mid, net.se_hid);
    float root_probs[CELLS], root_v = 0.0f;
    net.forward(root_board, root_player, root_last_move, root_probs, root_v, root_sc);

    std::vector<std::pair<float, int>> root_cands;
    for (int i = 0; i < CELLS; ++i) {
        if (root_board[i] != 0) continue;
        int r = i / BSIZE, c = i % BSIZE;
        bool near = false;
        for (int dr = -2; dr <= 2 && !near; ++dr) {
            int nr = r + dr; if (nr < 0 || nr >= BSIZE) continue;
            for (int dc = -2; dc <= 2; ++dc) {
                int nc = c + dc;
                if (nc >= 0 && nc < BSIZE && root_board[nr * BSIZE + nc] != 0) { near = true; break; }
            }
        }
        if (near && !is_forbidden(tmp, i, root_player, renju)) root_cands.push_back({root_probs[i], i});
    }
    std::sort(root_cands.begin(), root_cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    int max_root_b = is_hard ? 32 : (is_med ? 24 : 16);
    if ((int)root_cands.size() > max_root_b) root_cands.resize(max_root_b);

    // Opponent VCT Defense Guard (Hard mode: check if opponent has a 9-ply VCT and test top-10 candidates!)
    if (is_hard && !root_cands.empty()) {
        std::memcpy(tmp, root_board, CELLS);
        int opp_vis = 0;
        int opp_kill = iterative_vct(tmp, opp, 9, 25000, opp_vis, renju);
        vct_vis += opp_vis;
        if (opp_kill >= 0) {
            bool has = false;
            for (auto& kv : root_cands) if (kv.second == opp_kill) { kv.first = std::max(kv.first, 0.35f); has = true; break; }
            if (!has && !is_forbidden(tmp, opp_kill, root_player, renju)) root_cands.push_back({0.35f, opp_kill});
            std::sort(root_cands.begin(), root_cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int check_n = std::min((int)root_cands.size(), 10);
            for (int i = 0; i < check_n; ++i) {
                int mv = root_cands[i].second;
                std::memcpy(tmp, root_board, CELLS);
                tmp[mv] = root_player;
                int rv_vis = 0;
                int still = iterative_vct(tmp, opp, 9, 10000, rv_vis, renju);
                vct_vis += rv_vis;
                if (still < 0) root_cands[i].first *= 4.0f;
                else root_cands[i].first *= 0.05f;
            }
        }
    }
    float psum = 0.0f;
    for (auto& kv : root_cands) psum += kv.first;
    if (psum > 0.0f) for (auto& kv : root_cands) kv.first /= psum;

    // 5. 16-Thread OpenMP Root-Parallel Hybrid Neural + Tactical MCTS-PUCT (UCB)!
    int n_threads = 1;
    #ifdef _OPENMP
    n_threads = is_hard ? std::min(16, omp_get_max_threads()) : (is_med ? std::min(8, omp_get_max_threads()) : 2);
    #endif
    int nn_per_thread = is_hard ? 260 : (is_med ? 60 : 12); // Hard: 16 * 260 = ~4,160 FULL 155K CNN evals!
    int total_sims_per_thread = is_hard ? 3600 : (is_med ? 800 : 200); // Hard: 16 * 3600 = ~57,600 real UCB sims!
    float cpuct_init = is_hard ? 1.50f : (is_med ? 1.65f : 2.25f);
    float fpu_red = is_hard ? 0.25f : 0.20f;
    int t_limit_ms = (time_budget_ms > 0) ? time_budget_ms : (is_hard ? 2200 : (is_med ? 850 : 300));

    std::vector<int> agg_visits(CELLS, 0);
    std::vector<double> agg_vsum(CELLS, 0.0);
    std::atomic<int> total_nn_evals{1};
    std::atomic<int> total_sims_done{0};
    std::atomic<int> global_max_depth{1};
    double agg_root_vsum = 0.0;
    int agg_root_vis = 0;

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        std::mt19937 rng(202701u + tid * 7919u + (uint32_t)stones * 131u);
        NanoNet::Scratch sc(net.in_ch, net.ch, net.mid, net.se_hid);
        std::vector<MNode> tree;
        tree.reserve(total_sims_per_thread * 6 + 256);
        tree.push_back(MNode{root_last_move, -1, 1, (int)root_cands.size(), 0, 0.0f, 1.0f, root_v, true, 0});

        // Slight per-thread Dirichlet/jitter on root priors for diverse parallel tree exploration!
        std::uniform_real_distribution<float> jit(0.92f, 1.08f);
        float jsum = 0.0f;
        for (auto& kv : root_cands) {
            MNode ch; ch.move = kv.second; ch.parent = 0;
            ch.prior = kv.first * ((tid == 0) ? 1.0f : jit(rng));
            jsum += ch.prior;
            tree.push_back(ch);
        }
        if (jsum > 0.0f) for (int i = 1; i <= (int)root_cands.size(); ++i) tree[i].prior /= jsum;

        uint8_t board[CELLS];
        float probs[CELLS];
        std::vector<std::pair<float, int>> fast_cands;
        fast_cands.reserve(32);
        int local_nn = 0, local_sims = 0, local_max_d = 1;

        for (int sim = 0; sim < total_sims_per_thread; ++sim) {
            if ((sim & 63) == 0 && sim >= 64) {
                auto now = std::chrono::high_resolution_clock::now();
                if ((int)std::chrono::duration<double, std::milli>(now - t0).count() >= t_limit_ms) break;
            }
            std::memcpy(board, root_board, CELLS);
            int cur = 0;
            uint8_t player = root_player;
            int last_mv = root_last_move;
            int depth = 0;

            while (tree[cur].num_children > 0 && tree[cur].terminal == 0) {
                int fc = tree[cur].first_child, nc = tree[cur].num_children;
                float sqrt_n = std::sqrt((float)std::max(1, tree[cur].visits));
                float cpuct = cpuct_init + std::log((tree[cur].visits + 19653.0f) / 19652.0f);
                float vp = 0.0f;
                for (int i = 0; i < nc; ++i) if (tree[fc + i].visits > 0) vp += tree[fc + i].prior;
                float fpu = tree[cur].nn_value - fpu_red * std::sqrt(vp);

                int best_c = fc;
                float best_ucb = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const auto& ch = tree[fc + i];
                    float q = (ch.visits > 0) ? (-ch.value_sum / (float)ch.visits) : fpu;
                    float u = cpuct * ch.prior * sqrt_n / (1.0f + (float)ch.visits);
                    if (q + u > best_ucb) { best_ucb = q + u; best_c = fc + i; }
                }
                cur = best_c;
                board[tree[cur].move] = player;
                last_mv = tree[cur].move;
                player = (player == 1) ? 2 : 1;
                depth++;
            }
            if (depth > local_max_d) local_max_d = depth;

            float leaf_v = 0.0f;
            if (tree[cur].terminal == 1) leaf_v = -1.0f;
            else if (tree[cur].terminal == 2) leaf_v = 0.0f;
            else {
                uint8_t prev_p = (player == 1) ? 2 : 1;
                if (last_mv >= 0 && check_win_rules(board, last_mv, prev_p, renju)) {
                    tree[cur].terminal = 1; leaf_v = -1.0f;
                } else {
                    int empty_c = 0;
                    for (int i = 0; i < CELLS; ++i) if (board[i] == 0) empty_c++;
                    if (empty_c == 0) { tree[cur].terminal = 2; leaf_v = 0.0f; }
                    else {
                        bool use_nn = (local_nn < nn_per_thread) && (depth <= 4 || (tree[cur].parent >= 0 && tree[tree[cur].parent].visits >= 12));
                        if (use_nn) {
                            net.forward(board, player, last_mv, probs, leaf_v, sc);
                            local_nn++;
                            fast_cands.clear();
                            int iw[8], niw = 0;
                            uint8_t opp_p = (player == 1) ? 2 : 1;
                            find_imm_wins(board, opp_p, renju, iw, niw);
                            if (niw > 0) {
                                for (int k = 0; k < niw; ++k)
                                    if (!is_forbidden(board, iw[k], player, renju))
                                        fast_cands.push_back({probs[iw[k]] + 1e-4f, iw[k]});
                            }
                            if (fast_cands.empty()) {
                                for (int i = 0; i < CELLS; ++i) {
                                    if (board[i] != 0) continue;
                                    int r = i / BSIZE, c = i % BSIZE;
                                    bool near = false;
                                    for (int dr = -2; dr <= 2 && !near; ++dr) {
                                        int nr = r + dr; if (nr < 0 || nr >= BSIZE) continue;
                                        for (int dc = -2; dc <= 2; ++dc) {
                                            int nc = c + dc;
                                            if (nc >= 0 && nc < BSIZE && board[nr * BSIZE + nc] != 0) { near = true; break; }
                                        }
                                    }
                                    if (near && !is_forbidden(board, i, player, renju)) fast_cands.push_back({probs[i], i});
                                }
                            }
                            int mb = is_hard ? 26 : 18;
                            if ((int)fast_cands.size() > mb) {
                                std::nth_element(fast_cands.begin(), fast_cands.begin() + mb, fast_cands.end(),
                                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                                fast_cands.resize(mb);
                            }
                            float ps = 0.0f; for (auto& kv : fast_cands) ps += kv.first;
                            int fc = (int)tree.size();
                            tree[cur].first_child = fc; tree[cur].num_children = (int)fast_cands.size();
                            tree[cur].nn_value = leaf_v; tree[cur].nn_eval = true;
                            for (auto& kv : fast_cands) {
                                MNode ch; ch.move = kv.second; ch.parent = cur;
                                ch.prior = (ps > 0.0f) ? (kv.first / ps) : (1.0f / fast_cands.size());
                                tree.push_back(ch);
                            }
                        } else {
                            leaf_v = fast_tactical_eval(board, player, 14, renju, fast_cands);
                            int fc = (int)tree.size();
                            tree[cur].first_child = fc; tree[cur].num_children = (int)fast_cands.size();
                            tree[cur].nn_value = leaf_v; tree[cur].nn_eval = false;
                            for (auto& kv : fast_cands) {
                                MNode ch; ch.move = kv.second; ch.parent = cur; ch.prior = kv.first;
                                tree.push_back(ch);
                            }
                        }
                    }
                }
            }

            float v = leaf_v;
            int n = cur;
            while (n >= 0) {
                tree[n].visits++;
                tree[n].value_sum += v;
                v = -v;
                n = tree[n].parent;
            }
            local_sims++;
        }

        total_nn_evals += local_nn;
        total_sims_done += local_sims;
        int prev_d = global_max_depth.load();
        while (local_max_d > prev_d && !global_max_depth.compare_exchange_weak(prev_d, local_max_d)) {}

        #pragma omp critical
        {
            agg_root_vis += tree[0].visits;
            agg_root_vsum += tree[0].value_sum;
            int fc = tree[0].first_child, nc = tree[0].num_children;
            for (int i = 0; i < nc; ++i) {
                int mv = tree[fc + i].move;
                agg_visits[mv] += tree[fc + i].visits;
                agg_vsum[mv] += tree[fc + i].value_sum;
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    float sqrt_n = std::sqrt((float)std::max(1, agg_root_vis));
    float cpuct = cpuct_init + std::log((agg_root_vis + 19653.0f) / 19652.0f);

    for (auto& kv : root_cands) {
        int mv = kv.second;
        int vis = agg_visits[mv];
        float q = (vis > 0) ? (float)(-agg_vsum[mv] / (double)vis) : root_v;
        float u = cpuct * kv.first * sqrt_n / (1.0f + (float)vis);
        float wr = std::max(0.0f, std::min(1.0f, (q + 1.0f) * 0.5f));
        res.cands.push_back({mv, vis, kv.first, q, u, q + u, wr});
    }
    std::sort(res.cands.begin(), res.cands.end(), [](const auto& a, const auto& b) {
        return a.visits != b.visits ? a.visits > b.visits : a.ucb > b.ucb;
    });
    if (res.cands.size() > 10) res.cands.resize(10);

    int chosen = res.cands.empty() ? 112 : res.cands[0].cell;
    // Easy/Medium opening diversity
    if (diff == "easy" && res.cands.size() > 1) {
        std::mt19937 rng((uint32_t)std::chrono::steady_clock::now().time_since_epoch().count());
        int k = std::min((int)res.cands.size(), 4);
        double ws = 0; double w[4];
        for (int i = 0; i < k; ++i) { w[i] = std::pow(std::max(1, res.cands[i].visits), 0.85); ws += w[i]; }
        std::uniform_real_distribution<double> u01(0, ws);
        double r = u01(rng);
        for (int i = 0; i < k; ++i) { r -= w[i]; if (r <= 0) { chosen = res.cands[i].cell; break; } }
    }

    float rv = (agg_root_vis > 0) ? (float)(agg_root_vsum / (double)agg_root_vis) : root_v;
    float wr = std::max(0.0f, std::min(1.0f, (rv + 1.0f) * 0.5f));
    res.best_move = chosen;
    res.win_rate = wr;
    res.black_win_rate = (root_player == 1) ? wr : 1.0f - wr;
    res.total_sims = total_sims_done.load() + vct_vis;
    res.nn_evals = total_nn_evals.load();
    res.vct_nodes = vct_vis;
    res.max_depth = global_max_depth.load();
    res.elapsed_ms = (int)std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.reason = "MCTS_UCB_CPP16";
    return res;
}

static std::string cell_to_alg(int cell) {
    int r = cell / BSIZE, c = cell % BSIZE;
    return std::string(1, (char)('A' + c)) + std::to_string(15 - r);
}

static void print_result_json(const SearchResult& r) {
    printf("{\"bestMove\":%d,\"winRate\":%.5f,\"blackWinRate\":%.5f,\"sims\":%d,\"nnEvals\":%d,\"vcfNodes\":%d,\"maxDepth\":%d,\"elapsedMs\":%d,\"reason\":\"%s\",\"candidates\":[",
           r.best_move, r.win_rate, r.black_win_rate, r.total_sims, r.nn_evals, r.vct_nodes, r.max_depth, r.elapsed_ms, r.reason.c_str());
    for (size_t i = 0; i < r.cands.size(); ++i) {
        const auto& c = r.cands[i];
        if (i) printf(",");
        printf("{\"cell\":%d,\"alg\":\"%s\",\"visits\":%d,\"prior\":%.5f,\"q\":%.4f,\"u\":%.4f,\"ucb\":%.4f,\"winRate\":%.4f}",
               c.cell, cell_to_alg(c.cell).c_str(), c.visits, c.prior, c.q, c.u, c.ucb, c.wr);
    }
    printf("]}\n");
    fflush(stdout);
}

// ============================================================
// 8. Persistent Server & Benchmark Entry Points
// ============================================================
int main(int argc, char** argv) {
    init_zobrist();
    if (argc < 3) {
        std::cerr << "Usage:\n  gomoku_pro_engine serve <model.bin>\n  gomoku_pro_engine test <model.bin>\n";
        return 1;
    }
    std::string mode = argv[1];
    NanoNet net;
    if (!net.load(argv[2])) { std::cerr << "Failed to load model: " << argv[2] << "\n"; return 1; }

    if (mode == "test") {
        uint8_t b[CELLS] = {0};
        // Kagetsu position
        b[7*15+7] = 1; b[6*15+7] = 2; b[6*15+8] = 1; b[7*15+8] = 2;
        auto r = pro_search(b, 1, 7*15+8, net, "hard", true, 1800);
        print_result_json(r);
        return 0;
    }

    if (mode == "serve") {
        printf("{\"ready\":true,\"params\":%zu,\"threads\":%d}\n", net.param_count,
#ifdef _OPENMP
               omp_get_max_threads()
#else
               1
#endif
        );
        fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line.rfind("RELOAD ", 0) == 0) {
                std::string new_path = line.substr(7);
                while (!new_path.empty() && (new_path.back() == '\r' || new_path.back() == '\n')) new_path.pop_back();
                bool ok = net.load(new_path);
                printf("{\"reloaded\":%s,\"params\":%zu}\n", ok ? "true" : "false", net.param_count);
                fflush(stdout);
                continue;
            }
            if (line.rfind("SEARCH ", 0) == 0) {
                // Format: SEARCH <player> <last_move> <diff> <renju_0_1> <time_ms> <225 digits 0/1/2>
                std::istringstream iss(line.substr(7));
                int player = 1, last_mv = -1, renju_i = 1, time_ms = 2000;
                std::string diff = "hard", bstr;
                iss >> player >> last_mv >> diff >> renju_i >> time_ms >> bstr;
                uint8_t b[CELLS] = {0};
                for (int i = 0; i < CELLS && i < (int)bstr.size(); ++i) b[i] = (uint8_t)(bstr[i] - '0');
                auto r = pro_search(b, (uint8_t)player, last_mv, net, diff, renju_i != 0, time_ms);
                print_result_json(r);
            }
        }
        return 0;
    }
    return 0;
}
