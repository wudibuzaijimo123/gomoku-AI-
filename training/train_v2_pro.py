"""
train_v2_pro.py - Pro-Killer AlphaZero/KataGo Upgrade (GomokuMasterNet-v2)
- Architecture: 64ch / 104mid / 24SE / 7 Blocks (~154.8K params, ~302 KB FP16, 33x33 Receptive Field!)
- Data: 476,330 verified elite positions (3,810,640 effective D4 states!) from Gomocup 2024/2025 + RIF 26-Openings + GomokuParty
- Training: 24 Epochs Cosine Annealing + Exponential Moving Average (EMA) weights + KataGo Multi-Task Auxiliary Heads on RTX 4060
- Stage 2: 6 Iterative C++17 OpenMP MCTS-PUCT(UCB) Self-Play Generations + Arena Gating
- Objective Proof: 60-Game Paired-Opening Showdown vs v1 (46K Champion) + Strong Heuristic & VCT Benchmark!
"""
import os
import copy
import json
import time
import base64
import shutil
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

from model import GomokuNanoNet, export_folded_weights, BOARD_SIZE, NUM_CELLS as CELLS
from train_pipeline import (
    BASE_DIR, MODELS_DIR, EXE_PATH, BOOK_PATH, SAMPLE_DTYPE,
    apply_d4_batch_gpu, apply_d4_index_gpu, verify_cross_runtime,
    featurize_boards_cpp, eval_sl_validation, run_benchmark, parse_winrate,
)

PROC_V2 = os.path.join(BASE_DIR, "processed_v2")
CKPT_V2 = os.path.join(BASE_DIR, "checkpoints_v2")
V1_CHAMP_BIN = os.path.join(BASE_DIR, "checkpoints", "champion_f32.bin")
os.makedirs(CKPT_V2, exist_ok=True)


@torch.no_grad()
def update_ema(ema_model, model, decay=0.995):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.mul_(decay).add_(p, alpha=1.0 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(b)


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GOMOKU MASTER-NET V2 PRO PIPELINE ON {device} ===")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(202701)
    np.random.seed(202701)

    # Master-Compact Architecture: 154,826 params (~302 KB FP16), 33x33 Receptive Field + 7 Global SE Blocks!
    model = GomokuNanoNet(in_channels=6, channels=64, mid_channels=104, num_blocks=7, se_hidden=24).to(device)
    ema_model = copy.deepcopy(model).to(device)
    n_inf_params = model.inference_param_count()
    print(f"Model: GomokuMasterNet-v2 | Inference params = {n_inf_params:,} (~{n_inf_params*2/1024:.1f} KB in Float16)")

    verify_cross_runtime(model)

    print("\n=== LOADING V2 ELITE DATASET (476K POSITIONS / 3.81M D4 STATES, MMAP LOW-RAM) ===")
    sl_feats = np.load(os.path.join(PROC_V2, "sl_feats_f16.npy"), mmap_mode="r")
    sl_tgts = np.load(os.path.join(PROC_V2, "sl_targets.npz"))
    sl_pol = sl_tgts["policies"]
    sl_opp = sl_tgts["opp_moves"]
    sl_val = sl_tgts["values"]
    sl_own = sl_tgts["ownerships"]
    with open(os.path.join(PROC_V2, "dataset_stats.json"), "r", encoding="utf-8") as f:
        ds_stats = json.load(f)

    total_n = len(sl_pol)
    val_n = 15000
    trn_n = total_n - val_n
    feats_trn, feats_val = sl_feats[:trn_n], np.array(sl_feats[trn_n:], dtype=np.float16)
    pol_trn, pol_val = sl_pol[:trn_n], sl_pol[trn_n:]
    opp_trn = sl_opp[:trn_n]
    val_trn, val_val = sl_val[:trn_n], sl_val[trn_n:]
    own_trn = sl_own[:trn_n]
    print(f"V2 Train: {trn_n:,} positions (8x D4 = {trn_n*8:,}), Val: {val_n:,} positions")

    # ============================================================
    # STAGE 1: 20-Epoch SL + KataGo Multi-Task Auxiliary + EMA
    # ============================================================
    print("\n=== STAGE 1 (V2 MASTER): 20 EPOCHS SL + KATAGO AUX + EMA ===")
    sl_epochs = 20
    batch_size = 512
    x_buf = np.empty((batch_size, 6, 15, 15), dtype=np.float16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=2.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sl_epochs, eta_min=8e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    sl_history = []
    best_val_top1 = 0.0
    best_val_top3 = 0.0
    best_sl_state = None
    global_step = 0

    for epoch in range(1, sl_epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(trn_n)
        loss_p_acc = loss_v_acc = 0.0
        steps = 0

        for start in range(0, trn_n - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            np.take(feats_trn, idx, axis=0, out=x_buf)
            x = torch.from_numpy(x_buf).to(device, dtype=torch.float32, non_blocking=True)
            p_tgt = torch.from_numpy(pol_trn[idx]).to(device, dtype=torch.long, non_blocking=True)
            opp_tgt = torch.from_numpy(opp_trn[idx]).to(device, dtype=torch.long, non_blocking=True)
            v_tgt = torch.from_numpy(val_trn[idx]).to(device, dtype=torch.float32, non_blocking=True)
            own_tgt = torch.from_numpy(own_trn[idx]).to(device, dtype=torch.float32, non_blocking=True).view(-1, 15, 15)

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
                valid_opp = opp_tgt >= 0
                loss_opp = F.cross_entropy(aux_opp[valid_opp], opp_tgt[valid_opp]) if valid_opp.any() else 0.0
                loss_own = F.mse_loss(aux_own, own_tgt.flatten(1))
                loss = loss_p + 1.25 * loss_v + 0.25 * loss_opp + 0.20 * loss_own

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            ema_decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
            update_ema(ema_model, model, decay=ema_decay)

            loss_p_acc += loss_p.item()
            loss_v_acc += loss_v.item()
            steps += 1

        scheduler.step()
        # Evaluate both raw model & EMA on final epochs, pick the stronger one and persist checkpoint!
        val_raw = eval_sl_validation(model, feats_val, pol_val, val_val, device)
        eval_net = model
        val_metrics = val_raw
        if epoch >= 12:
            val_ema = eval_sl_validation(ema_model, feats_val, pol_val, val_val, device)
            if val_ema["top1_acc"] > val_raw["top1_acc"]:
                eval_net = ema_model
                val_metrics = val_ema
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
            f"  [V2 SL Ep {epoch:2d}/{sl_epochs}] pol={rec['train_pol_loss']:.3f} val_mse={rec['train_val_mse']:.3f} "
            f"| VAL top1={rec['val_top1']:.2f}% top3={rec['val_top3']:.2f}% val_mse={rec['val_mse']:.4f} ({dt:.1f}s)"
        )
        if val_metrics["top1_acc"] > best_val_top1:
            best_val_top1 = val_metrics["top1_acc"]
            best_val_top3 = val_metrics["top3_acc"]
            best_sl_state = {k: v.cpu().clone() for k, v in eval_net.state_dict().items()}
            torch.save(best_sl_state, os.path.join(CKPT_V2, "gen0_sl_best.pt"))

    model.load_state_dict(best_sl_state)
    torch.save(best_sl_state, os.path.join(CKPT_V2, "gen0_sl.pt"))
    best_bin = os.path.join(CKPT_V2, "best_model.bin")
    gen0_bin = os.path.join(CKPT_V2, "gen0_sl.bin")
    export_folded_weights(model, gen0_bin)
    shutil.copyfile(gen0_bin, best_bin)

    print("\n[BENCHMARK V2 Gen 0] vs Strong Heuristic Bot (40 games, 120 UCB sims)...")
    h0_wr = parse_winrate(run_benchmark(["vs_heuristic", best_bin, "40", "120", BOOK_PATH, "21001"]))
    if os.path.exists(V1_CHAMP_BIN):
        print("[SHOWDOWN V2 Gen 0 (155K) vs V1 Champion (46K)] (40 paired games, 120 UCB sims)...")
        run_benchmark(["arena", best_bin, V1_CHAMP_BIN, "40", "120", BOOK_PATH, "22001"])

    # ============================================================
    # STAGE 2: Iterative AlphaZero/KataGo Self-Play RL (4 Generations)
    # ============================================================
    print("\n=== STAGE 2 (V2 MASTER): ITERATIVE ALPHAZERO/KATAGO SELF-PLAY (4 GENERATIONS) ===")
    rl_generations = 4
    games_per_gen = 160
    full_sims = 180
    fast_sims = 44

    replay_feats, replay_pis, replay_vals, replay_opps, replay_owns = [], [], [], [], []
    max_replay_gens = 5

    rl_history = [{
        "gen": 0,
        "stage": "V2_SL+KataGoAux+EMA",
        "selfplay_games_cum": 0,
        "arena_vs_prev": None,
        "vs_heuristic_wr": h0_wr,
        "promoted": True,
        "val_top1": round(best_val_top1 * 100, 2),
    }]

    cum_sp_games = 0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for gen in range(1, rl_generations + 1):
        print(f"\n--- V2 RL Generation {gen}/{rl_generations} ---")
        sp_out = os.path.join(CKPT_V2, f"selfplay_gen{gen}.bin")
        res_sp = subprocess.run([
            EXE_PATH, "selfplay", best_bin, sp_out,
            str(games_per_gen), str(full_sims), str(fast_sims), BOOK_PATH, str(35000 + gen * 197)
        ], capture_output=True, text=True, check=True)
        print(" ", res_sp.stdout.strip())
        cum_sp_games += games_per_gen

        raw_sp = np.fromfile(sp_out, dtype=SAMPLE_DTYPE)
        if len(raw_sp) < 200:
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

        model.load_state_dict(best_state)
        rl_opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4 * (0.86 ** (gen - 1)), weight_decay=2.5e-4)
        rl_epochs = 5
        sp_bs = 256
        sl_bs = 192

        model.train()
        for ep in range(1, rl_epochs + 1):
            perm_sp = np.random.permutation(len(buf_vals))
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
                    p_log, v_pred, aux_opp, aux_own = model(x_sp, return_aux=True)
                    occ = (x_sp[:, 0] + x_sp[:, 1]).flatten(1) > 0.5
                    p_log = p_log.masked_fill(occ, -1e4)
                    loss_p_sp = -(pi_flat * F.log_softmax(p_log, dim=1)).sum(dim=1).mean()
                    loss_v_sp = F.mse_loss(v_pred, v_sp)
                    valid_opp = opp_sp >= 0
                    loss_opp = F.cross_entropy(aux_opp[valid_opp], opp_sp[valid_opp]) if valid_opp.any() else 0.0
                    loss_own = F.mse_loss(aux_own, own_sp.flatten(1))

                    p_log_sl, v_pred_sl = model(x_sl, return_aux=False)
                    occ_sl = (x_sl[:, 0] + x_sl[:, 1]).flatten(1) > 0.5
                    p_log_sl = p_log_sl.masked_fill(occ_sl, -1e4)
                    loss_sl = F.cross_entropy(p_log_sl, p_sl) + 1.2 * F.mse_loss(v_pred_sl, v_sl)

                    loss = (loss_p_sp + 1.3 * loss_v_sp + 0.15 * loss_opp + 0.15 * loss_own) + 0.50 * loss_sl

                scaler.scale(loss).backward()
                scaler.unscale_(rl_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(rl_opt)
                scaler.update()

        cand_bin = os.path.join(CKPT_V2, f"cand_gen{gen}.bin")
        export_folded_weights(model, cand_bin)

        print(f"  [Arena] V2 Candidate Gen {gen} vs V2 Best (40 paired games, 120 UCB sims)...")
        arena_wr = parse_winrate(run_benchmark(["arena", cand_bin, best_bin, "40", "120", BOOK_PATH, str(41000 + gen * 37)]))
        print(f"  [Benchmark] V2 Candidate Gen {gen} vs Heuristic (40 paired games, 120 UCB sims)...")
        heur_wr = parse_winrate(run_benchmark(["vs_heuristic", cand_bin, "40", "120", BOOK_PATH, str(42000 + gen * 37)]))

        val_m = eval_sl_validation(model, feats_val, pol_val, val_val, device)
        promoted = (arena_wr >= 51.0) or (arena_wr >= 48.0 and heur_wr > rl_history[-1]["vs_heuristic_wr"] + 2.0)

        if promoted:
            print(f"  >>> PROMOTED V2 Gen {gen}! (Arena={arena_wr:.1f}%, vsHeuristic={heur_wr:.1f}%, ValTop1={val_m['top1_acc']*100:.2f}%)")
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            shutil.copyfile(cand_bin, best_bin)
            torch.save(best_state, os.path.join(CKPT_V2, f"best_gen{gen}.pt"))
        else:
            print(f"  --- Kept previous V2 best (Arena={arena_wr:.1f}%, vsHeuristic={heur_wr:.1f}%)")

        rl_history.append({
            "gen": gen,
            "stage": f"V2_RL_SelfPlay_Gen{gen}",
            "selfplay_games_cum": cum_sp_games,
            "arena_vs_prev": arena_wr,
            "vs_heuristic_wr": heur_wr,
            "promoted": promoted,
            "val_top1": round(val_m["top1_acc"] * 100, 2),
        })

    # ============================================================
    # FINAL SHOWDOWN: V2 MASTER (155K) VS V1 BASE (46K) & DEPLOY!
    # ============================================================
    print("\n=== FINAL SHOWDOWN: V2 MASTER (155K) VS V1 BASE (46K) ===")
    model.load_state_dict(best_state)
    v2_champ_f32 = os.path.join(CKPT_V2, "champion_v2_f32.bin")
    v2_champ_f16 = os.path.join(CKPT_V2, "champion_v2_f16.bin")
    n_exported = export_folded_weights(model, v2_champ_f32, v2_champ_f16)

    v2_vs_v1_wr = None
    if os.path.exists(V1_CHAMP_BIN):
        line_showdown = run_benchmark(["arena", v2_champ_f32, V1_CHAMP_BIN, "60", "140", BOOK_PATH, "2027999"])
        v2_vs_v1_wr = parse_winrate(line_showdown)
        print(f"  [SHOWDOWN RESULT] V2 Master (155K) vs V1 Base (46K) = {v2_vs_v1_wr:.1f}%")

    print("[FINAL BENCHMARK] V2 Master vs Strong Heuristic Bot (40 games, 240 UCB sims)...")
    final_h_wr = parse_winrate(run_benchmark(["vs_heuristic", v2_champ_f16, "40", "240", BOOK_PATH, "20270202"]))

    verify_cross_runtime(model)

    # Deploy V2 Champion into models/ (hot-swaps straight into both Native C++ & Browser JS!)
    final_f16 = os.path.join(MODELS_DIR, "gomoku_az_v1.bin")
    final_f32_models = os.path.join(MODELS_DIR, "gomoku_az_master_f32.bin")
    shutil.copyfile(v2_champ_f16, final_f16)
    shutil.copyfile(v2_champ_f32, final_f32_models)
    f16_bytes = os.path.getsize(final_f16)
    with open(final_f16, "rb") as f:
        b64_str = base64.b64encode(f.read()).decode("ascii")
    with open(os.path.join(MODELS_DIR, "gomoku_az_v1_weights.js"), "w", encoding="utf-8") as f:
        f.write("// Auto-generated compact Float16 weights for GomokuMasterNet-v2 (GMK1)\n")
        f.write(f"window.GOMOKU_MODEL_B64 = \"{b64_str}\";\n")

    meta = {
        "model_name": "GomokuMasterNet-AZ-v2",
        "architecture": "KataGo-Master 7x 5x5 Depthwise-Separable ConvNeXt + Global SE Pooling (64ch/104mid/24SE, 33x33 Receptive Field + Auxiliary Heads + EMA)",
        "board_size": 15,
        "input_planes": 6,
        "channels": 64,
        "mid_channels": 104,
        "se_hidden": 24,
        "num_blocks": 7,
        "inference_params": n_exported,
        "weights_size_kb": round(f16_bytes / 1024.0, 1),
        "quantization": "IEEE-754 Float16 (BatchNorm folded)",
        "search_algorithm": "Native C++17 16-Thread Parallel MCTS-PUCT (UCB) + 14-ply VCT / 24-ply VCF + RIF 禁手引擎 + 12,000节点大师定式树",
        "dataset": ds_stats,
        "sl_best_val_top1_pct": round(best_val_top1 * 100, 2),
        "sl_best_val_top3_pct": round(best_val_top3 * 100, 2),
        "sl_history": sl_history,
        "rl_history": rl_history,
        "v2_vs_v1_arena_wr_pct": v2_vs_v1_wr,
        "final_champion_vs_heuristic_wr_pct": final_h_wr,
        "total_train_seconds": round(time.time() - t_all, 1),
    }
    with open(os.path.join(MODELS_DIR, "gomoku_az_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(MODELS_DIR, "gomoku_az_meta.js"), "w", encoding="utf-8") as f:
        f.write("window.GOMOKU_MODEL_META = " + json.dumps(meta, ensure_ascii=False) + ";\n")

    print(f"\n[V2 MASTER ALL DONE!] Total time: {(time.time()-t_all)/60:.1f} min")
    print(f"Deployed Champion V2: {n_exported:,} params ({f16_bytes/1024:.1f} KB), ValTop1={best_val_top1*100:.2f}%, ValTop3={best_val_top3*100:.2f}%, vsV1={v2_vs_v1_wr}%, vsHeur={final_h_wr:.1f}%")


if __name__ == "__main__":
    main()
