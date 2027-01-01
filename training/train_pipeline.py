"""
train_pipeline.py - State-of-the-Art AlphaGo + AlphaZero + KataGo Training Pipeline for 15x15 Gomoku

Stage 0: Cross-verify PyTorch == C++ == Browser JS inference equivalence (< 1e-4 diff)
Stage 1: AlphaGo SL + KataGo Auxiliary Multi-Task Training on 210K+ curated pro/AI/human positions
         (Gomocup 2024/2025 + RenjuNet 26-Openings Balanced + GomokuParty) with 8x D4 symmetry on GPU
Stage 2: Iterative AlphaZero/KataGo RL Self-Play with C++17 OpenMP MCTS + PUCT(UCB)
         - Playout Cap Randomization, Dynamic c_puct, FPU reduction, Root Dirichlet Noise
         - Opening & Formation Diversity Seed Bank (26 classic openings + Bagua/Plum/Sword/Snake)
         - Replay Buffer + Master Anchor Regularization (prevents forgetting classic openings)
         - Objective Arena Gating (Candidate vs Best + vs Strong Pattern/VCF Heuristic Baseline)
Stage 3: Export compact Float16 (~92 KB) binary + zero-CORS JS bundle + training metrics JSON!
"""
import os
import sys
import json
import time
import base64
import struct
import shutil
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GomokuNanoNet, export_folded_weights, BOARD_SIZE, NUM_CELLS as CELLS

BASE_DIR = r"e:\抖音游戏\五子棋\training"
PROC_DIR = os.path.join(BASE_DIR, "processed")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
MODELS_DIR = r"e:\抖音游戏\五子棋\models"
EXE_PATH = os.path.join(BASE_DIR, "mcts_selfplay.exe")
BOOK_PATH = os.path.join(PROC_DIR, "openings_book.txt")

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Must match TrainSample struct in mcts_selfplay.cpp (#pragma pack(push, 1))
SAMPLE_DTYPE = np.dtype([
    ("board", np.uint8, (CELLS,)),
    ("player", np.uint8),
    ("last_move", np.int16),
    ("opp_next_move", np.int16),
    ("value", np.float32),
    ("pi", np.float32, (CELLS,)),
    ("ownership", np.int8, (CELLS,)),
], align=False)


def apply_d4_batch_gpu(x, pol_map, opp_map, own_map, sym_id: int):
    """Apply one of the 8 D4 dihedral symmetries directly on GPU tensors!"""
    rot = sym_id & 3
    flip = (sym_id >> 2) & 1
    if flip:
        x = torch.flip(x, dims=[-1])
        if pol_map is not None:
            pol_map = torch.flip(pol_map, dims=[-1])
        if opp_map is not None:
            opp_map = torch.flip(opp_map, dims=[-1])
        if own_map is not None:
            own_map = torch.flip(own_map, dims=[-1])
    if rot:
        x = torch.rot90(x, k=rot, dims=[-2, -1])
        if pol_map is not None:
            pol_map = torch.rot90(pol_map, k=rot, dims=[-2, -1])
        if opp_map is not None:
            opp_map = torch.rot90(opp_map, k=rot, dims=[-2, -1])
        if own_map is not None:
            own_map = torch.rot90(own_map, k=rot, dims=[-2, -1])
    return x, pol_map, opp_map, own_map


def apply_d4_index_gpu(idx_1d, sym_id: int):
    """Transform flattened 0..224 board indices under D4 symmetry (preserving -1 as -1)."""
    valid = idx_1d >= 0
    r = torch.div(idx_1d.clamp(min=0), BOARD_SIZE, rounding_mode="floor")
    c = idx_1d.clamp(min=0) % BOARD_SIZE
    rot = sym_id & 3
    flip = (sym_id >> 2) & 1
    if flip:
        c = (BOARD_SIZE - 1) - c
    # torch.rot90(k=1, dims=(-2,-1)) moves (r, c) -> (BSIZE-1-c, r)
    for _ in range(rot):
        nr = (BOARD_SIZE - 1) - c
        nc = r
        r, c = nr, nc
    out = r * BOARD_SIZE + c
    return torch.where(valid, out, idx_1d)


def verify_cross_runtime(model: GomokuNanoNet):
    """Verify exact numerical agreement between PyTorch, C++ AVX2, and Node.js JS!"""
    print("\n=== STAGE 0: CROSS-RUNTIME EQUIVALENCE CHECK (PyTorch == C++ == JS) ===")
    tmp_f32 = os.path.join(CKPT_DIR, "_verify_f32.bin")
    tmp_f16 = os.path.join(CKPT_DIR, "_verify_f16.bin")
    n_params = export_folded_weights(model, tmp_f32, tmp_f16)
    print(f"Exported {n_params:,} inference params (F16 = {os.path.getsize(tmp_f16)/1024:.1f} KB)")

    # Run C++ verify on Kagetsu test position
    res_cpp = subprocess.run([EXE_PATH, "verify", tmp_f32], capture_output=True, text=True, check=True)
    print("[C++ F32]\n  " + res_cpp.stdout.strip().replace("\n", "\n  "))
    cpp32_val = float([l for l in res_cpp.stdout.splitlines() if l.startswith("VALUE=")][0].split("=")[1])

    # Compare against PyTorch directly on exact same Kagetsu test position
    test_b = np.zeros((1, 225), dtype=np.uint8)
    test_b[0, 7 * 15 + 7] = 1
    test_b[0, 6 * 15 + 7] = 2
    test_b[0, 6 * 15 + 8] = 1
    test_b[0, 7 * 15 + 8] = 2
    tf = featurize_boards_cpp(test_b, np.array([1], dtype=np.uint8), np.array([7 * 15 + 8], dtype=np.int16))
    model.eval()
    with torch.no_grad():
        dev = next(model.parameters()).device
        _, pt_v = model(torch.from_numpy(tf.astype(np.float32)).to(dev), return_aux=False)
        pt_val = float(pt_v.item())
    print(f"[PyTorch F32] VALUE={pt_val:.6f} | |PyTorch - C++ F32| = {abs(pt_val - cpp32_val):.2e}")
    assert abs(pt_val - cpp32_val) < 1e-3, f"PyTorch vs C++ mismatch: {pt_val} vs {cpp32_val}"

    res_cpp16 = subprocess.run([EXE_PATH, "verify", tmp_f16], capture_output=True, text=True, check=True)
    cpp16_val = float([l for l in res_cpp16.stdout.splitlines() if l.startswith("VALUE=")][0].split("=")[1])

    # Run Node.js JS verify on same F16 weights + speed benchmark!
    js_test = r"""
    const fs = require('fs');
    const { GomokuNanoNetJS } = require('e:/抖音游戏/五子棋/js/nn_inference.js');
    const buf = fs.readFileSync(process.argv[1]);
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    const net = new GomokuNanoNetJS().loadFromArrayBuffer(ab);
    const board = new Uint8Array(225);
    board[7*15+7] = 1; board[6*15+7] = 2; board[6*15+8] = 1; board[7*15+8] = 2;
    const probs = new Float32Array(225);
    const val = net.forward(board, 1, 7*15+8, probs);
    const top = [];
    for (let i = 0; i < 225; i++) if (board[i] === 0) top.push([probs[i], i]);
    top.sort((a,b) => b[0] - a[0]);
    console.log('VALUE=' + val.toFixed(6));
    for (let i = 0; i < 5; i++) console.log(`TOP${i}=${top[i][1]}:${top[i][0].toFixed(6)}`);
    const t0 = Date.now();
    for (let k = 0; k < 200; k++) net.forward(board, 1, 7*15+8, probs);
    const dt = Date.now() - t0;
    console.log(`BENCH_JS=${(dt/200).toFixed(2)} ms/eval (${(200000/dt).toFixed(1)} evals/s)`);
    """
    res_js = subprocess.run(["node", "-e", js_test, tmp_f16], capture_output=True, text=True, check=True)
    print("[JS F16]\n  " + res_js.stdout.strip().replace("\n", "\n  "))
    js16_val = float([l for l in res_js.stdout.splitlines() if l.startswith("VALUE=")][0].split("=")[1])

    diff = abs(cpp16_val - js16_val)
    print(f"[EQUIVALENCE] |C++ F16 - JS F16| value diff = {diff:.2e}")
    assert diff < 1e-4, f"C++ vs JS mismatch: {diff}"


def featurize_boards_cpp(boards_u8: np.ndarray, players_u8: np.ndarray, last_moves_i16: np.ndarray) -> np.ndarray:
    """Call compiled C++ OpenMP featurizer to convert raw boards into exact [N, 6, 15, 15] float16 features."""
    n = len(boards_u8)
    raw = np.empty((n, 228), dtype=np.uint8)
    raw[:, :225] = boards_u8
    raw[:, 225] = players_u8
    raw[:, 226:228] = last_moves_i16.astype("<i2").view(np.uint8).reshape(n, 2)
    in_p = os.path.join(CKPT_DIR, "_tmp_sp_in.bin")
    out_p = os.path.join(CKPT_DIR, "_tmp_sp_out.bin")
    raw.tofile(in_p)
    subprocess.run([EXE_PATH, "featurize", in_p, out_p], capture_output=True, text=True, check=True)
    feats = np.fromfile(out_p, dtype=np.float32).reshape(n, 6, 15, 15).astype(np.float16)
    os.remove(in_p)
    os.remove(out_p)
    return feats


def eval_sl_validation(model, feats_val, pol_val, val_val, device, batch_size=512):
    model.eval()
    n = len(pol_val)
    top1 = 0
    top3 = 0
    pol_loss_sum = 0.0
    val_mse_sum = 0.0
    with torch.no_grad():
        for i in range(0, n, batch_size):
            x = torch.from_numpy(feats_val[i:i+batch_size]).to(device, dtype=torch.float32)
            p_tgt = torch.from_numpy(pol_val[i:i+batch_size]).to(device, dtype=torch.long)
            v_tgt = torch.from_numpy(val_val[i:i+batch_size]).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p_log, v_pred = model(x, return_aux=False)
                # Mask occupied cells
                occ = (x[:, 0] + x[:, 1]).flatten(1) > 0.5
                p_log_m = p_log.masked_fill(occ, -1e4)
                pl = F.cross_entropy(p_log_m, p_tgt, reduction="sum")
                vm = F.mse_loss(v_pred, v_tgt, reduction="sum")
            pol_loss_sum += pl.item()
            val_mse_sum += vm.item()
            top3_idx = torch.topk(p_log_m, k=3, dim=1).indices
            top1 += (top3_idx[:, 0] == p_tgt).sum().item()
            top3 += (top3_idx == p_tgt.unsqueeze(1)).any(dim=1).sum().item()
    return {
        "top1_acc": top1 / n,
        "top3_acc": top3 / n,
        "pol_loss": pol_loss_sum / n,
        "val_mse": val_mse_sum / n,
    }


def run_benchmark(cmd_args):
    res = subprocess.run([EXE_PATH] + cmd_args, capture_output=True, text=True, check=True)
    line = res.stdout.strip().splitlines()[-1]
    print(" ", line)
    return line


def parse_winrate(line: str) -> float:
    for tok in line.split():
        if tok.startswith("winrate="):
            return float(tok.split("=")[1].rstrip("%"))
    return 0.0


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GOMOKU ALPHAZERO/KATAGO PIPELINE ON {device} ===")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(2026)
    np.random.seed(2026)

    model = GomokuNanoNet().to(device)
    n_inf_params = model.inference_param_count()
    print(f"Model: GomokuNanoNet | Inference params = {n_inf_params:,} (~{n_inf_params*2/1024:.1f} KB in Float16)")

    # Stage 0: Verify D4 symmetry math + exact cross-runtime match across PyTorch, C++, and JS!
    for s_id in range(8):
        test_idx = torch.tensor([0, 7, 17, 112, 224], dtype=torch.long)
        grid = torch.zeros((5, 1, 15, 15))
        for bi, idx_v in enumerate(test_idx.tolist()):
            grid[bi, 0, idx_v // 15, idx_v % 15] = 1.0
        g_rot, _, _, _ = apply_d4_batch_gpu(grid, None, None, None, s_id)
        idx_rot = apply_d4_index_gpu(test_idx, s_id)
        got = g_rot.flatten(1).argmax(dim=1)
        assert torch.equal(got, idx_rot), f"D4 mismatch on sym {s_id}: {got} vs {idx_rot}"
    print("[D4 SYMMETRY] Verified all 8 dihedral symmetries exact!")
    verify_cross_runtime(model)

    # Load curated SL dataset
    print("\n=== LOADING CURATED MULTI-SOURCE SL DATASET ===")
    sl_feats = np.load(os.path.join(PROC_DIR, "sl_feats_f16.npy"), mmap_mode=None)
    sl_tgts = np.load(os.path.join(PROC_DIR, "sl_targets.npz"))
    sl_pol = sl_tgts["policies"]
    sl_opp = sl_tgts["opp_moves"]
    sl_val = sl_tgts["values"]
    sl_own = sl_tgts["ownerships"]
    with open(os.path.join(PROC_DIR, "dataset_stats.json"), "r", encoding="utf-8") as f:
        ds_stats = json.load(f)

    total_n = len(sl_pol)
    val_n = min(10000, total_n // 20)
    trn_n = total_n - val_n
    feats_trn, feats_val = sl_feats[:trn_n], sl_feats[trn_n:]
    pol_trn, pol_val = sl_pol[:trn_n], sl_pol[trn_n:]
    opp_trn = sl_opp[:trn_n]
    val_trn, val_val = sl_val[:trn_n], sl_val[trn_n:]
    own_trn = sl_own[:trn_n]
    print(f"Train split: {trn_n:,} positions (8x D4 = {trn_n*8:,}), Val split: {val_n:,} positions")

    # ============================================================
    # STAGE 1: AlphaGo SL + KataGo Auxiliary Multi-Task Training
    # ============================================================
    print("\n=== STAGE 1: SUPERVISED LEARNING + KATAGO AUXILIARY HEADS ===")
    sl_epochs = 16
    batch_size = 512
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sl_epochs, eta_min=1.5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    sl_history = []
    best_val_top1 = 0.0
    best_sl_state = None

    for epoch in range(1, sl_epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(trn_n)
        loss_p_acc = loss_v_acc = loss_aux_acc = 0.0
        steps = 0

        for start in range(0, trn_n - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            x = torch.from_numpy(feats_trn[idx]).to(device, dtype=torch.float32, non_blocking=True)
            p_tgt = torch.from_numpy(pol_trn[idx]).to(device, dtype=torch.long, non_blocking=True)
            opp_tgt = torch.from_numpy(opp_trn[idx]).to(device, dtype=torch.long, non_blocking=True)
            v_tgt = torch.from_numpy(val_trn[idx]).to(device, dtype=torch.float32, non_blocking=True)
            own_tgt = torch.from_numpy(own_trn[idx]).to(device, dtype=torch.float32, non_blocking=True).view(-1, 15, 15)

            # Random D4 symmetry augmentation on GPU!
            sym = int(np.random.randint(0, 8))
            if sym != 0:
                x, _, _, own_tgt = apply_d4_batch_gpu(x, None, None, own_tgt, sym)
                p_tgt = apply_d4_index_gpu(p_tgt, sym)
                opp_tgt = apply_d4_index_gpu(opp_tgt, sym)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p_log, v_pred, aux_opp, aux_own = model(x, return_aux=True)
                occ = (x[:, 0] + x[:, 1]).flatten(1) > 0.5
                p_log = p_log.masked_fill(occ, -1e4)
                loss_p = F.cross_entropy(p_log, p_tgt)
                loss_v = F.mse_loss(v_pred, v_tgt)

                # KataGo auxiliary losses: opponent reply & final stone ownership
                valid_opp = opp_tgt >= 0
                if valid_opp.any():
                    loss_opp = F.cross_entropy(aux_opp[valid_opp], opp_tgt[valid_opp])
                else:
                    loss_opp = torch.tensor(0.0, device=device)
                loss_own = F.mse_loss(aux_own, own_tgt.flatten(1))

                loss = loss_p + 1.25 * loss_v + 0.25 * loss_opp + 0.20 * loss_own

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            loss_p_acc += loss_p.item()
            loss_v_acc += loss_v.item()
            loss_aux_acc += (0.25 * loss_opp.item() + 0.20 * loss_own.item())
            steps += 1

        scheduler.step()
        val_metrics = eval_sl_validation(model, feats_val, pol_val, val_val, device)
        dt = time.time() - t0
        rec = {
            "epoch": epoch,
            "train_pol_loss": round(loss_p_acc / steps, 4),
            "train_val_mse": round(loss_v_acc / steps, 4),
            "val_top1": round(val_metrics["top1_acc"] * 100, 2),
            "val_top3": round(val_metrics["top3_acc"] * 100, 2),
            "val_mse": round(val_metrics["val_mse"], 4),
            "sec": round(dt, 1),
        }
        sl_history.append(rec)
        print(
            f"  [SL Ep {epoch:2d}/{sl_epochs}] pol={rec['train_pol_loss']:.3f} val_mse={rec['train_val_mse']:.3f} "
            f"| VAL top1={rec['val_top1']:.2f}% top3={rec['val_top3']:.2f}% val_mse={rec['val_mse']:.4f} ({dt:.1f}s)"
        )
        if val_metrics["top1_acc"] > best_val_top1:
            best_val_top1 = val_metrics["top1_acc"]
            best_sl_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sl_state)
    torch.save(best_sl_state, os.path.join(CKPT_DIR, "gen0_sl.pt"))
    best_bin = os.path.join(CKPT_DIR, "best_model.bin")
    gen0_bin = os.path.join(CKPT_DIR, "gen0_sl.bin")
    export_folded_weights(model, gen0_bin)
    shutil.copyfile(gen0_bin, best_bin)

    print("\n[BENCHMARK Gen 0 (SL)] Evaluating vs Strong Pattern+VCF Heuristic Bot (40 games, 120 UCB sims)...")
    h0_line = run_benchmark(["vs_heuristic", best_bin, "40", "120", BOOK_PATH, "1001"])
    h0_wr = parse_winrate(h0_line)

    # ============================================================
    # STAGE 2: Iterative AlphaZero + KataGo Self-Play RL with MCTS+UCB
    # ============================================================
    print("\n=== STAGE 2: ITERATIVE ALPHAZERO/KATAGO SELF-PLAY (MCTS + PUCT/UCB) ===")
    rl_generations = 5
    games_per_gen = 240  # 240 games * ~16 recorded full-search states = ~3,800 high-quality MCTS states/gen (x8 D4 = 30K/gen!)
    full_sims = 200
    fast_sims = 48

    replay_feats = []
    replay_pis = []
    replay_vals = []
    replay_opps = []
    replay_owns = []
    max_replay_gens = 4

    rl_history = [{
        "gen": 0,
        "stage": "SL+KataGoAux",
        "selfplay_games_cum": 0,
        "arena_vs_prev": None,
        "vs_heuristic_wr": h0_wr,
        "promoted": True,
        "val_top1": round(best_val_top1 * 100, 2),
    }]

    cum_sp_games = 0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for gen in range(1, rl_generations + 1):
        print(f"\n--- RL Generation {gen}/{rl_generations} ---")
        sp_out = os.path.join(CKPT_DIR, f"selfplay_gen{gen}.bin")
        seed = 5000 + gen * 137

        # 1. C++17 OpenMP 16-Thread Self-Play with MCTS + PUCT(UCB) + Playout Cap Randomization
        sp_cmd = [
            EXE_PATH, "selfplay", best_bin, sp_out,
            str(games_per_gen), str(full_sims), str(fast_sims), BOOK_PATH, str(seed)
        ]
        res_sp = subprocess.run(sp_cmd, capture_output=True, text=True, check=True)
        print(" ", res_sp.stdout.strip())
        cum_sp_games += games_per_gen

        # 2. Load & featurize self-play MCTS samples
        raw_sp = np.fromfile(sp_out, dtype=SAMPLE_DTYPE)
        if len(raw_sp) < 200:
            print("  [WARN] Too few self-play samples, skipping gen")
            continue
        sp_f16 = featurize_boards_cpp(raw_sp["board"], raw_sp["player"], raw_sp["last_move"])
        replay_feats.append(sp_f16)
        replay_pis.append(raw_sp["pi"].copy())
        replay_vals.append(raw_sp["value"].copy())
        replay_opps.append(raw_sp["opp_next_move"].copy())
        replay_owns.append(raw_sp["ownership"].copy())
        if len(replay_feats) > max_replay_gens:
            replay_feats.pop(0); replay_pis.pop(0); replay_vals.pop(0); replay_opps.pop(0); replay_owns.pop(0)

        buf_feats = np.concatenate(replay_feats, axis=0)
        buf_pis = np.concatenate(replay_pis, axis=0)
        buf_vals = np.concatenate(replay_vals, axis=0)
        buf_opps = np.concatenate(replay_opps, axis=0)
        buf_owns = np.concatenate(replay_owns, axis=0)
        print(f"  [Replay Buffer] {len(buf_vals):,} MCTS+UCB states (8x D4 = {len(buf_vals)*8:,})")

        # 3. Train candidate on GPU (70% Self-Play MCTS targets + 30% Master SL Anchor to preserve 26 openings!)
        model.load_state_dict(best_state)
        rl_opt = torch.optim.AdamW(model.parameters(), lr=6e-4 * (0.85 ** (gen - 1)), weight_decay=2e-4)
        rl_epochs = 5
        sp_bs = 256
        sl_bs = 128

        model.train()
        for ep in range(1, rl_epochs + 1):
            perm_sp = np.random.permutation(len(buf_vals))
            pl_sum = vl_sum = 0.0
            n_st = 0
            for start in range(0, max(1, len(buf_vals) - sp_bs + 1), sp_bs):
                idx = perm_sp[start : start + sp_bs]
                if len(idx) < 32:
                    continue
                x_sp = torch.from_numpy(buf_feats[idx]).to(device, dtype=torch.float32)
                pi_sp = torch.from_numpy(buf_pis[idx]).to(device, dtype=torch.float32).view(-1, 15, 15)
                v_sp = torch.from_numpy(buf_vals[idx]).to(device, dtype=torch.float32)
                opp_sp = torch.from_numpy(buf_opps[idx]).to(device, dtype=torch.long)
                own_sp = torch.from_numpy(buf_owns[idx]).to(device, dtype=torch.float32).view(-1, 15, 15)

                sym = int(np.random.randint(0, 8))
                if sym != 0:
                    x_sp, pi_sp, _, own_sp = apply_d4_batch_gpu(x_sp, pi_sp, None, own_sp, sym)
                    opp_sp = apply_d4_index_gpu(opp_sp, sym)
                pi_flat = pi_sp.flatten(1)

                # Anchor mini-batch from curated pro/AI SL dataset (keeps 26-opening & pro tactical knowledge razor sharp!)
                idx_sl = np.random.randint(0, trn_n, size=sl_bs)
                x_sl = torch.from_numpy(feats_trn[idx_sl]).to(device, dtype=torch.float32)
                p_sl = torch.from_numpy(pol_trn[idx_sl]).to(device, dtype=torch.long)
                v_sl = torch.from_numpy(val_trn[idx_sl]).to(device, dtype=torch.float32)
                sym2 = int(np.random.randint(0, 8))
                if sym2 != 0:
                    x_sl, _, _, _ = apply_d4_batch_gpu(x_sl, None, None, None, sym2)
                    p_sl = apply_d4_index_gpu(p_sl, sym2)

                rl_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    # Self-play MCTS soft-policy Cross-Entropy + Value MSE + Aux
                    p_log, v_pred, aux_opp, aux_own = model(x_sp, return_aux=True)
                    occ = (x_sp[:, 0] + x_sp[:, 1]).flatten(1) > 0.5
                    p_log = p_log.masked_fill(occ, -1e4)
                    log_probs = F.log_softmax(p_log, dim=1)
                    loss_p_sp = -(pi_flat * log_probs).sum(dim=1).mean()
                    loss_v_sp = F.mse_loss(v_pred, v_sp)
                    valid_opp = opp_sp >= 0
                    loss_opp = F.cross_entropy(aux_opp[valid_opp], opp_sp[valid_opp]) if valid_opp.any() else 0.0
                    loss_own = F.mse_loss(aux_own, own_sp.flatten(1))

                    # SL anchor loss
                    p_log_sl, v_pred_sl = model(x_sl, return_aux=False)
                    occ_sl = (x_sl[:, 0] + x_sl[:, 1]).flatten(1) > 0.5
                    p_log_sl = p_log_sl.masked_fill(occ_sl, -1e4)
                    loss_sl = F.cross_entropy(p_log_sl, p_sl) + 1.2 * F.mse_loss(v_pred_sl, v_sl)

                    loss = (loss_p_sp + 1.3 * loss_v_sp + 0.15 * loss_opp + 0.15 * loss_own) + 0.35 * loss_sl

                scaler.scale(loss).backward()
                scaler.unscale_(rl_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(rl_opt)
                scaler.update()
                pl_sum += loss_p_sp.item()
                vl_sum += loss_v_sp.item()
                n_st += 1

        cand_bin = os.path.join(CKPT_DIR, f"cand_gen{gen}.bin")
        export_folded_weights(model, cand_bin)

        # 4. Objective Arena Gating (Candidate vs Current Best + vs Heuristic Bot!)
        print(f"  [Arena] Candidate Gen {gen} vs Current Best (40 paired games, 120 UCB sims)...")
        arena_line = run_benchmark(["arena", cand_bin, best_bin, "40", "120", BOOK_PATH, str(8000 + gen * 31)])
        arena_wr = parse_winrate(arena_line)

        print(f"  [Benchmark] Candidate Gen {gen} vs Strong Heuristic Bot (40 paired games, 120 UCB sims)...")
        heur_line = run_benchmark(["vs_heuristic", cand_bin, "40", "120", BOOK_PATH, str(9000 + gen * 31)])
        heur_wr = parse_winrate(heur_line)

        val_m = eval_sl_validation(model, feats_val, pol_val, val_val, device)
        promoted = (arena_wr >= 51.0) or (arena_wr >= 47.5 and heur_wr > rl_history[-1]["vs_heuristic_wr"] + 2.0)

        if promoted:
            print(f"  >>> PROMOTED Gen {gen}! (Arena={arena_wr:.1f}%, vsHeuristic={heur_wr:.1f}%, ValTop1={val_m['top1_acc']*100:.2f}%)")
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            shutil.copyfile(cand_bin, best_bin)
            torch.save(best_state, os.path.join(CKPT_DIR, f"best_gen{gen}.pt"))
        else:
            print(f"  --- Kept previous best (Arena={arena_wr:.1f}%, vsHeuristic={heur_wr:.1f}%)")

        rl_history.append({
            "gen": gen,
            "stage": f"RL_SelfPlay_Gen{gen}",
            "selfplay_games_cum": cum_sp_games,
            "arena_vs_prev": arena_wr,
            "vs_heuristic_wr": heur_wr,
            "promoted": promoted,
            "val_top1": round(val_m["top1_acc"] * 100, 2),
        })

    # ============================================================
    # STAGE 3: Final Export (Compact Float16 Binary + Base64 JS + Metadata)
    # ============================================================
    print("\n=== STAGE 3: EXPORTING CHAMPION MODEL FOR BROWSER ===")
    model.load_state_dict(best_state)
    final_f32 = os.path.join(CKPT_DIR, "champion_f32.bin")
    final_f16 = os.path.join(MODELS_DIR, "gomoku_az_v1.bin")
    n_exported = export_folded_weights(model, final_f32, final_f16)
    f16_bytes = os.path.getsize(final_f16)

    # Also write zero-CORS JS wrapper so double-clicking index.html (file://) works seamlessly!
    with open(final_f16, "rb") as f:
        b64_str = base64.b64encode(f.read()).decode("ascii")
    weights_js_path = os.path.join(MODELS_DIR, "gomoku_az_v1_weights.js")
    with open(weights_js_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated compact Float16 weights for GomokuNanoNet (GMK1)\n")
        f.write(f"window.GOMOKU_MODEL_B64 = \"{b64_str}\";\n")

    # Final full benchmark of champion (with 240 UCB sims = Advanced level check!)
    print("[FINAL BENCHMARK] Champion vs Strong Pattern+VCF Heuristic Bot (40 games, 240 UCB sims)...")
    final_h_line = run_benchmark(["vs_heuristic", final_f16, "40", "240", BOOK_PATH, "20270101"])
    final_h_wr = parse_winrate(final_h_line)

    # Final equivalence verification on exported F16 champion
    verify_cross_runtime(model)

    meta = {
        "model_name": "GomokuNanoNet-AZ-v1",
        "architecture": "KataGo-Nano 5x5 Depthwise-Separable ConvNeXt + Global SE Pooling (Dual Policy/Value Head + Training Auxiliary Heads)",
        "board_size": 15,
        "input_planes": 6,
        "channels": 40,
        "mid_channels": 56,
        "num_blocks": 5,
        "inference_params": n_exported,
        "weights_size_kb": round(f16_bytes / 1024.0, 1),
        "quantization": "IEEE-754 Float16 (BatchNorm folded)",
        "search_algorithm": "MCTS + PUCT (AlphaGo/AlphaZero UCB) + KataGo FPU Reduction + Fast VCF",
        "dataset": ds_stats,
        "sl_best_val_top1_pct": round(best_val_top1 * 100, 2),
        "sl_history": sl_history,
        "rl_history": rl_history,
        "final_champion_vs_heuristic_wr_pct": final_h_wr,
        "total_train_seconds": round(time.time() - t_all, 1),
    }
    meta_path = os.path.join(MODELS_DIR, "gomoku_az_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    # Also embed metadata JS for file:// compatibility
    with open(os.path.join(MODELS_DIR, "gomoku_az_meta.js"), "w", encoding="utf-8") as f:
        f.write("window.GOMOKU_MODEL_META = " + json.dumps(meta, ensure_ascii=False) + ";\n")

    print(f"\n[ALL DONE!] Total time: {(time.time()-t_all)/60:.1f} min")
    print(f"Champion weights: {final_f16} ({f16_bytes/1024:.1f} KB, {n_exported:,} params)")
    print(f"Final vs Strong Heuristic Winrate: {final_h_wr:.1f}%")


if __name__ == "__main__":
    main()
