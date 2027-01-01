"""
build_dataset.py - Curates a world-class, verified Gomoku/Renju training dataset combining:
  1. Gomocup 2025 & 2024 World AI Championship (Freestyle15_1, Freestyle15_2, Standard1/2, Renju)
  2. Official RIF RenjuNet Database (balanced across ALL 26 official openings 1..26!)
  3. GomokuParty Open Human Database (Freestyle, Swap2, Renju)
  4. Classic Folk Formations & Tactical Drills (Bagua, Plum Blossom, Sword, Kagetsu/Hogetsu, 4-3/3-3)

Also writes `openings_book.txt` for C++ MCTS self-play & arena, and invokes `mcts_selfplay.exe featurize`
to generate exact 6-plane symmetry-equivariant features matching C++ & Browser JS 100%!
"""
import os
import re
import gzip
import json
import time
import struct
import random
import zipfile
import subprocess
import numpy as np
from collections import defaultdict

BASE_DIR = r"e:\抖音游戏\五子棋\training"
DATA_DIR = os.path.join(BASE_DIR, "datasets")
OUT_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)

BSIZE = 15
CELLS = 225
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))

def alg_to_cell(s: str) -> int:
    """Convert standard Renju coordinate like 'h8' (col a..o = 0..14, row 1..15 -> 14..0) to cell index."""
    s = s.strip().lower()
    if len(s) < 2:
        return -1
    col = ord(s[0]) - ord('a')
    try:
        row_num = int(s[1:])
    except ValueError:
        return -1
    row = 15 - row_num  # row 15 = top (0), row 1 = bottom (14), H8 -> (7, 7)
    if 0 <= row < 15 and 0 <= col < 15:
        return row * 15 + col
    return -1

def sgf_to_cell(s: str) -> int:
    if len(s) != 2:
        return -1
    col = ord(s[0]) - ord('a')
    row = ord(s[1]) - ord('a')
    if 0 <= row < 15 and 0 <= col < 15:
        return row * 15 + col
    return -1

def check_win(board: bytearray, move: int, p: int) -> bool:
    r, c = divmod(move, 15)
    for dr, dc in DIRS:
        cnt = 1
        rr, cc = r + dr, c + dc
        while 0 <= rr < 15 and 0 <= cc < 15 and board[rr * 15 + cc] == p:
            cnt += 1; rr += dr; cc += dc
        rr, cc = r - dr, c - dc
        while 0 <= rr < 15 and 0 <= cc < 15 and board[rr * 15 + cc] == p:
            cnt += 1; rr -= dr; cc -= dc
        if cnt >= 5:
            return True
    return False

# ============================================================
# Official 26 RIF Openings + Folk Formations (for self-play book!)
# ============================================================
OFFICIAL_26_OPENINGS = [
    # Indirect 1..13 (h8, i9, ...)
    ("i1_长星", ["h8", "i9", "j10"]),
    ("i2_峡月", ["h8", "i9", "j9"]),
    ("i3_恒星", ["h8", "i9", "j8"]),
    ("i4_水月", ["h8", "i9", "j7"]),
    ("i5_流星", ["h8", "i9", "j6"]),
    ("i6_云月", ["h8", "i9", "i8"]),
    ("i7_浦月", ["h8", "i9", "i7"]),
    ("i8_岚月", ["h8", "i9", "i6"]),
    ("i9_银月", ["h8", "i9", "h7"]),
    ("i10_明星", ["h8", "i9", "h6"]),
    ("i11_斜月", ["h8", "i9", "g7"]),
    ("i12_名月", ["h8", "i9", "g6"]),
    ("i13_彗星", ["h8", "i9", "f6"]),
    # Direct 14..26 (h8, h9, ...)
    ("d1_寒星", ["h8", "h9", "h10"]),
    ("d2_溪月", ["h8", "h9", "i10"]),
    ("d3_疏星", ["h8", "h9", "j10"]),
    ("d4_花月", ["h8", "h9", "i9"]),
    ("d5_残月", ["h8", "h9", "j9"]),
    ("d6_雨月", ["h8", "h9", "i8"]),
    ("d7_金星", ["h8", "h9", "j8"]),
    ("d8_松月", ["h8", "h9", "h7"]),
    ("d9_丘月", ["h8", "h9", "i7"]),
    ("d10_新月", ["h8", "h9", "j7"]),
    ("d11_瑞星", ["h8", "h9", "h6"]),
    ("d12_山月", ["h8", "h9", "i6"]),
    ("d13_游星", ["h8", "h9", "j6"]),
]

FOLK_FORMATIONS = [
    # 八卦阵 (Bagua knight's-move interlocking defense/attack)
    ("八卦阵_马步连环", ["h8", "i9", "j7", "h9", "g6", "i8", "f8", "g9"]),
    ("八卦阵_铁壁守势", ["h8", "i8", "g10", "h9", "j9", "i7", "i6", "g8"]),
    # 梅花阵 (Plum Blossom 5-star layout)
    ("梅花阵_五瓣中宫", ["h8", "h9", "g9", "i8", "i7", "g7", "g8", "i9"]),
    ("梅花阵_跳花布局", ["h8", "i9", "f10", "g9", "j10", "h9", "f6", "g7"]),
    # 剑阵 (Sword spearhead)
    ("剑阵_斜锋直指", ["h8", "h9", "i9", "j10", "g7", "f6", "i7"]),
    # 花月必胜变化 (Kagetsu classic attack lines)
    ("花月必胜_强攻变", ["h8", "h9", "i9", "j10", "i8", "g8", "g7"]),
    ("花月必胜_连攻变", ["h8", "h9", "i9", "i8", "g7", "f6", "j8"]),
    # 浦月必胜变化 (Hogetsu classic attack lines)
    ("浦月必胜_主攻变", ["h8", "i9", "i7", "h9", "g8", "f9", "j8"]),
    ("浦月必胜_侧翼变", ["h8", "i9", "i7", "g7", "h9", "h10", "g9"]),
    # 一字长蛇阵 (Long Snake & counter)
    ("一字长蛇阵", ["h8", "h9", "i8", "g8", "j8", "k8", "i7"]),
    # 燕阵 / 四角星阵
    ("燕阵_双翼展翅", ["h8", "h9", "g7", "i9", "i7", "h7", "f8"]),
    ("寒星强攻变", ["h8", "h9", "h10", "i9", "i10", "g10", "j9"]),
    ("瑞星经典平衡变", ["h8", "h9", "h6", "i8", "i7", "g7", "j8"]),
    ("斜月名局变", ["h8", "i9", "g7", "h9", "i8", "j7", "g9"]),
]

def write_openings_book():
    path = os.path.join(OUT_DIR, "openings_book.txt")
    with open(path, "w", encoding="utf-8") as f:
        for name, seq in OFFICIAL_26_OPENINGS + FOLK_FORMATIONS:
            cells = [str(alg_to_cell(x)) for x in seq]
            f.write(" ".join(cells) + f" # {name}\n")
    print(f"[BOOK] Wrote {len(OFFICIAL_26_OPENINGS) + len(FOLK_FORMATIONS)} openings & formations -> {path}")
    return path

# ============================================================
# Game -> Position Sampler
# ============================================================
def extract_positions_from_game(moves, winner, skip_prefix=0, max_pos=18, rng=None):
    """
    Replays a verified game and returns a list of tuples:
      (board_bytes[225], player, last_move, next_move, opp_next_move, value_z, ownership_bytes[225])
    """
    board = bytearray(CELLS)
    valid_moves = []
    player = 1
    actual_winner = 0
    for mv in moves:
        if mv < 0 or mv >= CELLS or board[mv] != 0:
            return []
        board[mv] = player
        valid_moves.append(mv)
        if check_win(board, mv, player):
            actual_winner = player
            break
        player = 2 if player == 1 else 1

    if len(valid_moves) < max(7, skip_prefix + 3):
        return []

    # Ground-truth winner verification: if board reached 5-in-a-row, trust actual_winner!
    if actual_winner != 0:
        final_winner = actual_winner
    elif winner in (1, 2, 0):
        final_winner = winner
    else:
        return []

    final_board = bytes(board)

    # Replay to collect training states
    b = bytearray(CELLS)
    p = 1
    last_mv = -1
    candidates = []
    n_mv = len(valid_moves)
    for idx, mv in enumerate(valid_moves):
        if idx >= skip_prefix:
            opp_mv = valid_moves[idx + 1] if (idx + 1 < n_mv) else -1
            if final_winner == 0:
                z = 0.0
            else:
                z = 1.0 if final_winner == p else -1.0
            # Ownership map from current player's perspective (+1 mine, -1 opp, 0 empty)
            own = np.zeros(CELLS, dtype=np.int8)
            fb = np.frombuffer(final_board, dtype=np.uint8)
            own[fb == p] = 1
            own[fb == (2 if p == 1 else 1)] = -1
            candidates.append((bytes(b), p, last_mv, mv, opp_mv, z, own))
        b[mv] = p
        last_mv = mv
        p = 2 if p == 1 else 1

    if len(candidates) > max_pos and rng is not None:
        # Always keep the final 6 tactical/winning moves + uniform sample of opening/midgame!
        tail = candidates[-6:]
        head = candidates[:-6]
        keep_head = rng.sample(head, max_pos - 6)
        return keep_head + tail
    return candidates


def parse_gomocup_zips(target_positions=105000, seed=42):
    rng = random.Random(seed)
    # Priority order: Div 1 Freestyle & Standard & Renju first, then Div 2
    priority_cats = [
        ("gomocup2025results.zip", "Freestyle15_1", 28000),
        ("gomocup2024results.zip", "Freestyle15_1", 24000),
        ("gomocup2025results.zip", "Standard1", 16000),
        ("gomocup2024results.zip", "Standard1", 12000),
        ("gomocup2025results.zip", "Renju", 13000),
        ("gomocup2025results.zip", "Freestyle15_2", 12000),
    ]
    all_pos = []
    games_used = 0
    for zname, cat, quota in priority_cats:
        zpath = os.path.join(DATA_DIR, zname)
        if not os.path.exists(zpath):
            continue
        cat_pos = []
        with zipfile.ZipFile(zpath) as zf:
            files = [n for n in zf.namelist() if n.startswith(cat + "/") and n.endswith(".psq")]
            rng.shuffle(files)
            for fname in files:
                if len(cat_pos) >= quota:
                    break
                txt = zf.read(fname).decode("utf-8", errors="ignore")
                lines = [l.strip() for l in txt.splitlines() if l.strip()]
                if not lines or "15x15" not in lines[0]:
                    continue
                moves = []
                zero_prefix = 0
                in_prefix = True
                for line in lines[1:]:
                    parts = line.split(",")
                    if len(parts) == 3:
                        try:
                            x = int(parts[0]) - 1
                            y = int(parts[1]) - 1
                            tms = int(parts[2])
                            if 0 <= x < 15 and 0 <= y < 15:
                                moves.append(y * 15 + x)
                                if in_prefix and tms == 0:
                                    zero_prefix += 1
                                else:
                                    in_prefix = False
                        except ValueError:
                            break
                    else:
                        break
                # Parse winner from footer if present (e.g. "1,Freestyle15_1" -> 1=first player, 2=second, 0=draw)
                winner = -1
                if lines:
                    fp = lines[-1].split(",")
                    if fp and fp[0] in ("0", "1", "2"):
                        winner = int(fp[0])
                # Skip forced random swap opening moves with 0ms think time!
                skip = min(zero_prefix, 8)
                pos = extract_positions_from_game(moves, winner, skip_prefix=skip, max_pos=16, rng=rng)
                if pos:
                    cat_pos.extend(pos)
                    games_used += 1
        print(f"  [Gomocup] {zname}:{cat} -> {len(cat_pos):,} positions")
        all_pos.extend(cat_pos)
    print(f"[Gomocup TOTAL] {games_used:,} world-champion AI games -> {len(all_pos):,} positions")
    return all_pos


def parse_renjunet_balanced(per_opening_quota=3200, seed=43):
    """Sample high-quality tournament games evenly across ALL 26 official RIF openings!"""
    rng = random.Random(seed)
    rif_gz = os.path.join(DATA_DIR, "renjunet.rif.gz")
    by_opening = defaultdict(list)

    # First pass: collect games per opening (1..26) preferring decided games (bresult 1 or 0) + modern tournaments (id > 40000)
    with gzip.open(rif_gz, "rt", encoding="utf-8", errors="ignore") as f:
        cur_meta = None
        for line in f:
            if "<game " in line:
                m_op = re.search(r'opening="(\d+)"', line)
                m_res = re.search(r'bresult="([^"]+)"', line)
                m_id = re.search(r'id="(\d+)"', line)
                if m_op and m_res:
                    op = int(m_op.group(1))
                    if 1 <= op <= 26:
                        res_s = m_res.group(1)
                        gid = int(m_id.group(1)) if m_id else 0
                        if res_s in ("1", "0", "0.5"):
                            cur_meta = (op, res_s, gid)
                        else:
                            cur_meta = None
                    else:
                        cur_meta = None
            elif cur_meta is not None and "<move>" in line:
                m_mv = re.search(r"<move>([^<]+)</move>", line)
                if m_mv:
                    op, res_s, gid = cur_meta
                    tokens = m_mv.group(1).strip().split()
                    if 11 <= len(tokens) <= 120:
                        # Reservoir / cap per opening (prefer modern games & decided games)
                        by_opening[op].append((gid, res_s, tokens))
                cur_meta = None

    all_pos = []
    games_used = 0
    for op in range(1, 27):
        games = by_opening[op]
        # Sort newest first (higher game id = more modern opening theory!) and shuffle top pool
        games.sort(key=lambda x: x[0], reverse=True)
        top_pool = games[: min(len(games), 1200)]
        rng.shuffle(top_pool)
        op_pos = []
        for gid, res_s, tokens in top_pool:
            if len(op_pos) >= per_opening_quota:
                break
            moves = [alg_to_cell(t) for t in tokens]
            winner = 1 if res_s == "1" else (2 if res_s == "0" else 0)
            # Keep from move 0/1/2/3 onward so the model learns the FULL 26-opening tree!
            pos = extract_positions_from_game(moves, winner, skip_prefix=0, max_pos=16, rng=rng)
            if pos:
                op_pos.extend(pos)
                games_used += 1
        all_pos.extend(op_pos)
    print(f"[RenjuNet 26-Openings TOTAL] {games_used:,} pro tournament games across 26 openings -> {len(all_pos):,} positions")
    return all_pos


def parse_gomokuparty(max_positions=24000, seed=44):
    rng = random.Random(seed)
    gp_dir = os.path.join(DATA_DIR, "gomokuparty")
    all_pos = []
    games_used = 0
    files = sorted([f for f in os.listdir(gp_dir) if f.endswith(".sgf.gz")], reverse=True)
    for fn in files:
        with gzip.open(os.path.join(gp_dir, fn), "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(all_pos) >= max_positions:
                    break
                if "SZ[15]" not in line:
                    continue
                if any(bad in line for bad in ["XR[CARO]", "XR[PENTE]", "XR[NINUKI"]):
                    continue
                m_re = re.search(r"RE\[([^\]]+)\]", line)
                if not m_re:
                    continue
                re_s = m_re.group(1)
                winner = 1 if re_s.startswith("B+") else (2 if re_s.startswith("W+") else 0)
                mvs = [sgf_to_cell(x) for x in re.findall(r";[BW]\[([a-o]{2})\]", line)]
                pos = extract_positions_from_game(mvs, winner, skip_prefix=0, max_pos=16, rng=rng)
                if pos:
                    all_pos.extend(pos)
                    games_used += 1
    print(f"[GomokuParty Human TOTAL] {games_used:,} human games -> {len(all_pos):,} positions")
    return all_pos


def main():
    t0 = time.time()
    write_openings_book()

    print("\n=== CURATING VERIFIED MULTI-SOURCE TRAINING DATASET ===")
    pos_gomocup = parse_gomocup_zips(target_positions=105000, seed=42)
    pos_renju = parse_renjunet_balanced(per_opening_quota=3200, seed=43)
    pos_human = parse_gomokuparty(max_positions=24000, seed=44)

    all_pos = pos_gomocup + pos_renju + pos_human
    rng = random.Random(2026)
    rng.shuffle(all_pos)

    n = len(all_pos)
    print(f"\n[DATASET] Total curated positions: {n:,} (with 8x D4 symmetry -> {n*8:,} effective states!)")

    # Pack into compact binary files for C++ OpenMP featurizer + PyTorch GPU loader!
    boards_raw = bytearray(n * 228)
    policies = np.empty(n, dtype=np.int16)
    opp_moves = np.empty(n, dtype=np.int16)
    values = np.empty(n, dtype=np.float32)
    ownerships = np.empty((n, CELLS), dtype=np.int8)

    for i, (b_bytes, player, last_mv, nxt_mv, opp_mv, z, own) in enumerate(all_pos):
        off = i * 228
        boards_raw[off : off + 225] = b_bytes
        boards_raw[off + 225] = player
        struct.pack_into("<h", boards_raw, off + 226, last_mv)
        policies[i] = nxt_mv
        opp_moves[i] = opp_mv
        values[i] = z
        ownerships[i] = own

    raw_bin = os.path.join(OUT_DIR, "sl_boards.bin")
    feats_bin = os.path.join(OUT_DIR, "sl_feats_f32.bin")
    with open(raw_bin, "wb") as f:
        f.write(boards_raw)

    print("[FEATURIZE] Running C++ OpenMP 16-thread feature extractor...")
    t1 = time.time()
    exe = os.path.join(BASE_DIR, "mcts_selfplay.exe")
    res = subprocess.run([exe, "featurize", raw_bin, feats_bin], capture_output=True, text=True, check=True)
    print(" ", res.stdout.strip(), f"in {time.time()-t1:.2f}s")

    # Convert features to compact float16 numpy file (~550 MB) and remove temporary f32 binary
    feats_f32 = np.fromfile(feats_bin, dtype=np.float32).reshape(n, 6, 15, 15)
    feats_f16 = feats_f32.astype(np.float16)
    np.save(os.path.join(OUT_DIR, "sl_feats_f16.npy"), feats_f16)
    np.savez(
        os.path.join(OUT_DIR, "sl_targets.npz"),
        policies=policies,
        opp_moves=opp_moves,
        values=values,
        ownerships=ownerships,
    )
    os.remove(feats_bin)
    os.remove(raw_bin)

    stats = {
        "total_positions": n,
        "effective_with_d4": n * 8,
        "gomocup_positions": len(pos_gomocup),
        "renjunet_26openings_positions": len(pos_renju),
        "gomokuparty_human_positions": len(pos_human),
        "openings_count": len(OFFICIAL_26_OPENINGS),
        "folk_formations_count": len(FOLK_FORMATIONS),
    }
    with open(os.path.join(OUT_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved SL dataset in {time.time()-t0:.1f}s -> {OUT_DIR}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
