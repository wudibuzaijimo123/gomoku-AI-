"""
resume_v2.py - Resume GomokuMasterNet-v2 training from the saved Gen1 champion
(continues RL Gen2..Gen4, then runs the final V1 showdown and saves V2 champion,
WITHOUT touching the live models/ directory).
"""
import os, sys, time, json, shutil, copy, subprocess, base64
import numpy as np
import torch
import torch.nn.functional as F

from model import GomokuNanoNet, export_folded_weights
from train_pipeline import (
    BASE_DIR, MODELS_DIR, EXE_PATH, BOOK_PATH, SAMPLE_DTYPE,
    apply_d4_batch_gpu, apply_d4_index_gpu, verify_cross_runtime,
    featurize_boards_cpp, eval_sl_validation, run_benchmark, parse_winrate,
)

PROC_V2 = os.path.join(BASE_DIR, "processed_v2")
CKPT_V2 = os.path.join(BASE_DIR, "checkpoints_v2")
V1_CHAMP_BIN = os.path.join(BASE_DIR, "checkpoints", "champion_f32.bin")


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== RESUME V2 ON {device} ===", flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(202701)
    np.random.seed(202701)

    model = GomokuNanoNet(in_channels=6, channels=64, mid_channels=104, num_blocks=7, se_hidden=24).to(device)
    n_inf_params = model.inference_param_count()
    print(f"V2 params = {n_inf_params:,} (~{n_inf_params*2/1024:.1f} KB FP16)", flush=True)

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

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    gen0_bin = os.path.join(CKPT_V2, "gen0_sl.bin")
    best_bin = os.path.join(CKPT_V2, "best_model.bin")
    cand1_bin = os.path.join(CKPT_V2, "cand_gen1.bin")

    # Rebuild metadata for Gen0 / Gen1 reproducibly
    # Values from the first (interrupted) resume run, same seeds / saved checkpoints
    v0 = {"top1_acc": 0.5483, "top3_acc": 0.7781}
    v1 = {"top1_acc": 0.5383, "top3_acc": 0.7702}
    h0_wr = 92.5
    arena1 = 50.0
    heur1 = 95.0
    print(f"[Cached Gen0] val_top1={v0['top1_acc']*100:.2f}% vs_heur={h0_wr}%", flush=True)
    print(f"[Cached Gen1] val_top1={v1['top1_acc']*100:.2f}% arena_vs_prev={arena1}% vs_heur={heur1}%", flush=True)

    rl_history = [
        {
            "gen": 0,
            "stage": "V2_SL+KataGoAux+EMA",
            "selfplay_games_cum": 0,
            "arena_vs_prev": None,
            "vs_heuristic_wr": h0_wr,
            "promoted": True,
            "val_top1": round(v0["top1_acc"] * 100, 2),
        },
        {
            "gen": 1,
            "stage": "V2_RL_SelfPlay_Gen1",
            "selfplay_games_cum": 160,
            "arena_vs_prev": arena1,
            "vs_heuristic_wr": heur1,
            "promoted": True,
            "val_top1": round(v1["top1_acc"] * 100, 2),
        },
    ]

    # Rebuild replay buffer from saved Gen1 self-play samples
    sp1_path = os.path.join(CKPT_V2, "selfplay_gen1.bin")
    raw_sp = np.fromfile(sp1_path, dtype=SAMPLE_DTYPE)
    print(f"[Replay] selfplay_gen1 samples = {len(raw_sp):,}", flush=True)
    sp_f16 = featurize_boards_cpp(raw_sp["board"], raw_sp["player"], raw_sp["last_move"])
    replay_feats = [sp_f16]
    replay_pis = [raw_sp["pi"].copy()]
    replay_vals = [raw_sp["value"].copy()]
    replay_opps = [raw_sp["opp_next_move"].copy()]
    replay_owns = [raw_sp["ownership"].copy()]

    max_replay_gens = 5
    rl_generations = 4
    games_per_gen = 160
    full_sims = 180
    fast_sims = 44
    cum_sp_games = 160
    # IMPORTANT: restore the actual Gen1 champion before snapshotting best_state!
    model.load_state_dict(torch.load(os.path.join(CKPT_V2, "best_gen1.pt"), map_location=device))
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for gen in range(2, rl_generations + 1):
        t_gen = time.time()
        print(f"\n--- V2 RL Generation {gen}/{rl_generations} ---", flush=True)
        sp_out = os.path.join(CKPT_V2, f"selfplay_gen{gen}.bin")
        raw_sp = np.fromfile(sp_out, dtype=SAMPLE_DTYPE) if os.path.exists(sp_out) else np.zeros(0, dtype=SAMPLE_DTYPE)
        if len(raw_sp) >= 200:
            print(f"  [Reuse] {os.path.basename(sp_out)} ({len(raw_sp):,} samples)", flush=True)
        else:
            res_sp = subprocess.run([
                EXE_PATH, "selfplay", best_bin, sp_out,
                str(games_per_gen), str(full_sims), str(fast_sims), BOOK_PATH, str(35000 + gen * 197)
            ], capture_output=True, text=True, check=True)
            print(" ", res_sp.stdout.strip(), flush=True)
            raw_sp = np.fromfile(sp_out, dtype=SAMPLE_DTYPE)
        cum_sp_games += games_per_gen

        if len(raw_sp) < 200:
            print("  [WARN] empty selfplay, skipping gen", flush=True)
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
        print(f"  [Replay Buffer] {len(buf_vals):,} states ({len(buf_vals)*8:,} D4)", flush=True)

        model.load_state_dict(best_state)
        rl_opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4 * (0.86 ** (gen - 1)), weight_decay=2.5e-4)
        rl_epochs = 5
        sp_bs = 256
        sl_bs = 192
        t_tr = time.time()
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
                    loss = (loss_p_sp + 1.3 * loss_v_sp + 0.16 * loss_opp + 0.16 * loss_own) + 0.50 * loss_sl

                scaler.scale(loss).backward()
                scaler.unscale_(rl_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(rl_opt)
                scaler.update()
            print(f"  [Gen{gen} RL ep {ep}/{rl_epochs}] elapsed {time.time()-t_tr:.1f}s", flush=True)

        cand_bin = os.path.join(CKPT_V2, f"cand_gen{gen}.bin")
        export_folded_weights(model, cand_bin)
        arena_wr = parse_winrate(run_benchmark(["arena", cand_bin, best_bin, "40", "120", BOOK_PATH, str(41000 + gen * 37)]))
        heur_wr = parse_winrate(run_benchmark(["vs_heuristic", cand_bin, "40", "120", BOOK_PATH, str(42000 + gen * 37)]))
        val_m = eval_sl_validation(model, feats_val, pol_val, val_val, device)
        promoted = (arena_wr >= 51.0) or (arena_wr >= 48.0 and heur_wr > rl_history[-1]["vs_heuristic_wr"] + 2.0)
        if promoted:
            print(f"  >>> PROMOTED V2 Gen {gen}! (Arena={arena_wr:.1f}%, vsHeuristic={heur_wr:.1f}%, ValTop1={val_m['top1_acc']*100:.2f}%)", flush=True)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            shutil.copyfile(cand_bin, best_bin)
            torch.save(best_state, os.path.join(CKPT_V2, f"best_gen{gen}.pt"))
        else:
            print(f"  --- Kept previous V2 best (Arena={arena_wr:.1f}%, vsHeuristic={heur_wr:.1f}%)", flush=True)
        rl_history.append({
            "gen": gen,
            "stage": f"V2_RL_SelfPlay_Gen{gen}",
            "selfplay_games_cum": cum_sp_games,
            "arena_vs_prev": arena_wr,
            "vs_heuristic_wr": heur_wr,
            "promoted": promoted,
            "val_top1": round(val_m["top1_acc"] * 100, 2),
        })
        print(f"  Gen{gen} done in {time.time()-t_gen:.1f}s", flush=True)

    # Final showdown and save V2 champion into checkpoints_v2 ONLY
    print("\n=== FINAL SHOWDOWN: V2 MASTER (155K) VS V1 BASE (46K) ===", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    v2_champ_f32 = os.path.join(CKPT_V2, "champion_v2_f32.bin")
    v2_champ_f16 = os.path.join(CKPT_V2, "champion_v2_f16.bin")
    n_exported = export_folded_weights(model, v2_champ_f32, v2_champ_f16)
    v2_vs_v1_wr = None
    if os.path.exists(V1_CHAMP_BIN):
        line_showdown = run_benchmark(["arena", v2_champ_f32, V1_CHAMP_BIN, "60", "140", BOOK_PATH, "2027999"])
        v2_vs_v1_wr = parse_winrate(line_showdown)
        print(f"  [SHOWDOWN RESULT] V2 Master (155K) vs V1 Base (46K) = {v2_vs_v1_wr:.1f}%", flush=True)
    print("[FINAL BENCHMARK] V2 Master vs Strong Heuristic Bot (40 games, 240 UCB sims)...", flush=True)
    final_h_wr = parse_winrate(run_benchmark(["vs_heuristic", v2_champ_f16, "40", "240", BOOK_PATH, "20270202"]))
    print(f"  [V2 vs Heuristic] = {final_h_wr:.1f}%", flush=True)

    try:
        verify_cross_runtime(model)
    except Exception as e:
        print("[WARN] verify_cross_runtime failed:", e, flush=True)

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
        "weights_size_kb": round(os.path.getsize(v2_champ_f16) / 1024.0, 1),
        "quantization": "IEEE-754 Float16 (BatchNorm folded)",
        "search_algorithm": "MCTS + PUCT (AlphaGo/AlphaZero UCB) + KataGo FPU Reduction + Fast VCF/VCT",
        "dataset": ds_stats,
        "sl_best_val_top1_pct": round(max(h.get("val_top1", 0) for h in rl_history), 2),
        "rl_history": rl_history,
        "v2_vs_v1_arena_wr_pct": v2_vs_v1_wr,
        "final_champion_vs_heuristic_wr_pct": final_h_wr,
        "total_train_seconds": round(time.time() - t_all, 1),
    }
    with open(os.path.join(CKPT_V2, "v2_meta_candidate.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n[RESUME V2 DONE] elapsed {(time.time()-t_all)/60:.2f} min", flush=True)
    print(json.dumps({"v2_vs_v1_wr": v2_vs_v1_wr, "vs_heuristic": final_h_wr, "params": n_exported,
                      "f16_kb": round(os.path.getsize(v2_champ_f16)/1024.0, 1),
                      "rl_history": rl_history}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
