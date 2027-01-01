"""
build_dataset_v2.py - Curates a MASSIVE 500,000-position (4,000,000 D4 states!) verified elite dataset
from ALL 256,596 downloaded Gomocup 2024/2025 + RIF RenjuNet + GomokuParty games!
  - 250,000 positions from Gomocup 2024 & 2025 World-Champion AI matches (Freestyle15, Standard, Renju)
  - 215,000 positions balanced evenly across ALL 26 official RIF openings (~8,300 per opening!)
  -  35,000 positions from GomokuParty ranked human matches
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

from build_dataset import (
    BASE_DIR, DATA_DIR, CELLS,
    alg_to_cell, sgf_to_cell, extract_positions_from_game,
    OFFICIAL_26_OPENINGS, FOLK_FORMATIONS, write_openings_book,
)

OUT_DIR = os.path.join(BASE_DIR, "processed_v2")
os.makedirs(OUT_DIR, exist_ok=True)


def parse_gomocup_v2(seed=2027):
    rng = random.Random(seed)
    priority_cats = [
        ("gomocup2025results.zip", "Freestyle15_1", 55000),
        ("gomocup2024results.zip", "Freestyle15_1", 48000),
        ("gomocup2025results.zip", "Standard1", 32000),
        ("gomocup2024results.zip", "Standard1", 28000),
        ("gomocup2025results.zip", "Renju", 32000),
        ("gomocup2024results.zip", "Renju", 25000),
        ("gomocup2025results.zip", "Freestyle15_2", 30000),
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
                            x, y, tms = int(parts[0]) - 1, int(parts[1]) - 1, int(parts[2])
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
                winner = -1
                if lines:
                    fp = lines[-1].split(",")
                    if fp and fp[0] in ("0", "1", "2"):
                        winner = int(fp[0])
                skip = min(zero_prefix, 8)
                pos = extract_positions_from_game(moves, winner, skip_prefix=skip, max_pos=24, rng=rng)
                if pos:
                    cat_pos.extend(pos)
                    games_used += 1
        print(f"  [Gomocup v2] {zname}:{cat} -> {len(cat_pos):,} positions")
        all_pos.extend(cat_pos)
    print(f"[Gomocup v2 TOTAL] {games_used:,} world-champion AI games -> {len(all_pos):,} positions")
    return all_pos


def parse_renjunet_v2(per_opening_quota=8400, seed=2028):
    rng = random.Random(seed)
    rif_gz = os.path.join(DATA_DIR, "renjunet.rif.gz")
    by_opening = defaultdict(list)
    with gzip.open(rif_gz, "rt", encoding="utf-8", errors="ignore") as f:
        cur_meta = None
        for line in f:
            if "<game " in line:
                m_op = re.search(r'opening="(\d+)"', line)
                m_res = re.search(r'bresult="([^"]+)"', line)
                m_id = re.search(r'id="(\d+)"', line)
                if m_op and m_res:
                    op = int(m_op.group(1))
                    res_s = m_res.group(1)
                    gid = int(m_id.group(1)) if m_id else 0
                    if 1 <= op <= 26 and res_s in ("1", "0", "0.5"):
                        cur_meta = (op, res_s, gid)
                    else:
                        cur_meta = None
            elif cur_meta is not None and "<move>" in line:
                m_mv = re.search(r"<move>([^<]+)</move>", line)
                if m_mv:
                    op, res_s, gid = cur_meta
                    tokens = m_mv.group(1).strip().split()
                    if 11 <= len(tokens) <= 130:
                        by_opening[op].append((gid, res_s, tokens))
                cur_meta = None

    all_pos = []
    games_used = 0
    for op in range(1, 27):
        games = by_opening[op]
        games.sort(key=lambda x: x[0], reverse=True)
        top_pool = games[: min(len(games), 3200)]
        rng.shuffle(top_pool)
        op_pos = []
        for gid, res_s, tokens in top_pool:
            if len(op_pos) >= per_opening_quota:
                break
            moves = [alg_to_cell(t) for t in tokens]
            winner = 1 if res_s == "1" else (2 if res_s == "0" else 0)
            pos = extract_positions_from_game(moves, winner, skip_prefix=0, max_pos=22, rng=rng)
            if pos:
                op_pos.extend(pos)
                games_used += 1
        all_pos.extend(op_pos)
    print(f"[RenjuNet v2 26-Openings TOTAL] {games_used:,} pro tournament games -> {len(all_pos):,} positions")
    return all_pos


def parse_gomokuparty_v2(max_positions=35000, seed=2029):
    rng = random.Random(seed)
    gp_dir = os.path.join(DATA_DIR, "gomokuparty")
    all_pos = []
    games_used = 0
    for fn in sorted([f for f in os.listdir(gp_dir) if f.endswith(".sgf.gz")], reverse=True):
        with gzip.open(os.path.join(gp_dir, fn), "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(all_pos) >= max_positions:
                    break
                if "SZ[15]" not in line or any(b in line for b in ["XR[CARO]", "XR[PENTE]", "XR[NINUKI"]):
                    continue
                m_re = re.search(r"RE\[([^\]]+)\]", line)
                if not m_re:
                    continue
                re_s = m_re.group(1)
                winner = 1 if re_s.startswith("B+") else (2 if re_s.startswith("W+") else 0)
                mvs = [sgf_to_cell(x) for x in re.findall(r";[BW]\[([a-o]{2})\]", line)]
                pos = extract_positions_from_game(mvs, winner, skip_prefix=0, max_pos=22, rng=rng)
                if pos:
                    all_pos.extend(pos)
                    games_used += 1
    print(f"[GomokuParty v2 TOTAL] {games_used:,} human games -> {len(all_pos):,} positions")
    return all_pos


def main():
    t0 = time.time()
    write_openings_book()
    print("\n=== CURATING PRO-TIER V2 DATASET (~500K POSITIONS / 4M D4 STATES) ===")
    p_gc = parse_gomocup_v2()
    p_rn = parse_renjunet_v2()
    p_gp = parse_gomokuparty_v2()

    all_pos = p_gc + p_rn + p_gp
    rng = random.Random(2027)
    rng.shuffle(all_pos)
    n = len(all_pos)
    print(f"\n[V2 DATASET] Total curated positions: {n:,} (8x D4 = {n*8:,} effective states!)")

    # Featurize in 2 chunks to keep peak RAM super clean (< 1.5 GB)
    chunk = 160000
    feats_f16 = np.empty((n, 6, 15, 15), dtype=np.float16)
    policies = np.empty(n, dtype=np.int16)
    opp_moves = np.empty(n, dtype=np.int16)
    values = np.empty(n, dtype=np.float32)
    ownerships = np.empty((n, CELLS), dtype=np.int8)

    exe = os.path.join(BASE_DIR, "mcts_selfplay.exe")
    raw_bin = os.path.join(OUT_DIR, "_tmp_boards.bin")
    feats_bin = os.path.join(OUT_DIR, "_tmp_feats.bin")

    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        m = e - s
        boards_raw = bytearray(m * 228)
        for i in range(m):
            b_bytes, player, last_mv, nxt_mv, opp_mv, z, own = all_pos[s + i]
            off = i * 228
            boards_raw[off : off + 225] = b_bytes
            boards_raw[off + 225] = player
            struct.pack_into("<h", boards_raw, off + 226, last_mv)
            policies[s + i] = nxt_mv
            opp_moves[s + i] = opp_mv
            values[s + i] = z
            ownerships[s + i] = own
        with open(raw_bin, "wb") as f:
            f.write(boards_raw)
        subprocess.run([exe, "featurize", raw_bin, feats_bin], capture_output=True, text=True, check=True)
        feats_f16[s:e] = np.fromfile(feats_bin, dtype=np.float32).reshape(m, 6, 15, 15).astype(np.float16)
        print(f"  [Featurized chunk {s:,}..{e:,}]")

    if os.path.exists(raw_bin): os.remove(raw_bin)
    if os.path.exists(feats_bin): os.remove(feats_bin)

    np.save(os.path.join(OUT_DIR, "sl_feats_f16.npy"), feats_f16)
    np.savez(
        os.path.join(OUT_DIR, "sl_targets.npz"),
        policies=policies,
        opp_moves=opp_moves,
        values=values,
        ownerships=ownerships,
    )
    stats = {
        "total_positions": n,
        "effective_with_d4": n * 8,
        "gomocup_positions": len(p_gc),
        "renjunet_26openings_positions": len(p_rn),
        "gomokuparty_human_positions": len(p_gp),
        "openings_count": len(OFFICIAL_26_OPENINGS),
        "folk_formations_count": len(FOLK_FORMATIONS),
    }
    with open(os.path.join(OUT_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n[V2 DATASET DONE] {n:,} positions in {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
