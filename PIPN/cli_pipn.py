# cli_pipn.py
# CLI minimale per PIPN: make-stats, train, test
#
# Esempi:
#   python cli_pipn.py make-stats --train-list splits/fold_1/train.txt --out stats_fold1.json
#   python cli_pipn.py train --train-list splits/fold_1/train.txt --val-list splits/fold_1/val.txt \
#       --stats stats_fold1.json --epochs 200 --lr 1e-3 --checkpoint best_fold1.pt
#   python cli_pipn.py test --test-list splits/fold_1/test.txt --stats stats_fold1.json \
#       --checkpoint best_fold1.pt
#
# Requisiti: torch, numpy, pandas

import os
import json
import time
import argparse
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_pipn import DatasetPIPN
from model_pipn import PIPN
from losses_pipn import total_loss

# -----------------------------
# Utils di base
# -----------------------------
def load_list(txt_path: str) -> List[str]:
    with open(txt_path, "r") as f:
        lines = [l.strip() for l in f.readlines()]
    # filtra vuoti/commenti
    return [p for p in lines if p and not p.startswith("#")]

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def device_auto():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def collate_single(batch_list):
    # Il DatasetPIPN ritorna UN dict per scena. batch_size=1 → prendi il primo.
    return batch_list[0]

# -----------------------------
# Stats (μ,σ) sui punti validi (ok==1)
# -----------------------------
def _xy_to_indices(x: np.ndarray, y: np.ndarray, nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray]:
    ix = np.minimum((np.clip(x,0,1) * (nx - 1)).astype(np.int64), nx - 1)
    iy = np.minimum((np.clip(y,0,1) * (ny - 1)).astype(np.int64), ny - 1)
    return iy, ix

def cmd_make_stats(args):
    train_list = load_list(args.train_list)
    if len(train_list) == 0:
        raise ValueError("Train list vuota.")

    sums = np.zeros(4, dtype=np.float64)
    sums2 = np.zeros(4, dtype=np.float64)
    count = 0

    for scene_dir in train_list:
        # meta
        with open(os.path.join(scene_dir, "meta.json"), "r") as f:
            meta = json.load(f)
        nx, ny = int(meta["grid"]["nx"]), int(meta["grid"]["ny"])

        # features -> ok
        feat = np.load(os.path.join(scene_dir, "features.npz"))
        ok = feat["ok"].astype(bool)  # (ny,nx)

        # internal.csv
        df = pd.read_csv(os.path.join(scene_dir, "internal.csv"), header=[0,1])

        x = df[("C","x")].to_numpy(dtype=np.float32)
        y = df[("C","y")].to_numpy(dtype=np.float32)

        Ux = df[("U","x")].to_numpy(dtype=np.float64)
        Uy = df[("U","y")].to_numpy(dtype=np.float64)
        p  = df[("p"," ")].to_numpy(dtype=np.float64)
        C  = df[("Conc"," ")].to_numpy(dtype=np.float64)

        iy, ix = _xy_to_indices(x, y, nx, ny)
        valid = ok[iy, ix]

        # target validi
        T = np.stack([Ux[valid], Uy[valid], p[valid], C[valid]], axis=1)  # (Nv,4)

        sums  += T.sum(axis=0)
        sums2 += (T*T).sum(axis=0)
        count += T.shape[0]

    mean = (sums / max(count, 1)).astype(np.float64)
    var  = (sums2 / max(count, 1)) - mean*mean
    var  = np.clip(var, 1e-12, None)
    std  = np.sqrt(var)

    out = {
        "target_names": ["Ux","Uy","p","C"],
        "count": int(count),
        "mean": mean.tolist(),
        "std":  std.tolist()
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[make-stats] Salvato {args.out} con count={count} "
          f"mean={mean} std={std}")

# -----------------------------
# Training
# -----------------------------
def evaluate_on_loader(model, loader, device, lambdas, include_phys=True, feat_has_normals=True):
    model.eval()
    tot = {"loss":0.0,"L_sup":0.0,"L_div":0.0,"L_bc":0.0,"L_smooth":0.0}
    nscenes = 0
    with torch.no_grad():
        for batch in loader:
            # move
            O_xy   = batch["O_xy"].to(device)
            O_feat = batch["O_feat"].to(device)
            O_y    = batch["O_y"].to(device)
            Q_xy   = batch["Q_xy"].to(device)
            Q_feat = batch["Q_feat"].to(device)
            tgt    = batch["Q_y"].to(device)
            masks  = {k:v.to(device) for k,v in batch["masks"].items()}

            # nessun grad per eval -> niente divergence/smooth con autograd
            pred_Q, _ = model(O_xy, O_feat, O_y, Q_xy, Q_feat)
            # --- sanitize: evita NaN/Inf nelle metriche ---
            pred_Q = torch.nan_to_num(pred_Q, nan=0.0, posinf=1e6, neginf=-1e6)
            tgt    = torch.nan_to_num(tgt,    nan=0.0, posinf=1e6, neginf=-1e6)


            # MSE/MAE per componente (std-space)
            Ux_pred, Uy_pred, p_pred, C_pred = pred_Q[:,0], pred_Q[:,1], pred_Q[:,2], pred_Q[:,3]
            Ux_tgt,  Uy_tgt,  p_tgt,  C_tgt  = tgt[:,0],  tgt[:,1],  tgt[:,2],  tgt[:,3]

            mse_comp = torch.stack([
                torch.nn.functional.mse_loss(Ux_pred, Ux_tgt),
                torch.nn.functional.mse_loss(Uy_pred, Uy_tgt),
                torch.nn.functional.mse_loss(p_pred,  p_tgt),
                torch.nn.functional.mse_loss(C_pred,  C_tgt)
            ], dim=0)

            mae_comp = torch.stack([
                torch.nn.functional.l1_loss(Ux_pred, Ux_tgt),
                torch.nn.functional.l1_loss(Uy_pred, Uy_tgt),
                torch.nn.functional.l1_loss(p_pred,  p_tgt),
                torch.nn.functional.l1_loss(C_pred,  C_tgt)
            ], dim=0)

            # imposta un dict stile total_loss per uniformità
            d = {
                "loss": torch.tensor(0.0, device=device),
                "L_sup": mse_comp.sum().detach(),        # totale MSE come somma delle 4
                "L_div": torch.tensor(0.0, device=device),
                "L_bc":  torch.tensor(0.0, device=device),
                "L_smooth": torch.tensor(0.0, device=device),
                # aggiunta info per stampa/CSV
                "MSE_comp": mse_comp.detach(),           # tensor(4,)
                "MAE_comp": mae_comp.detach()            # tensor(4,)
            }

            # facoltativamente: se vuoi includere termini fisici anche in val, ri-calcola con grad
            if include_phys:
                with torch.enable_grad():  # <--- aggiungi questa riga
                    Q_xy.requires_grad_(True)
                    pred_Q2, _ = model(O_xy, O_feat, O_y, Q_xy, Q_feat)
                    # --- sanitize anche qui prima di total_loss ---
                    pred_Q2 = torch.nan_to_num(pred_Q2, nan=0.0, posinf=1e6, neginf=-1e6)
                    tgt     = torch.nan_to_num(tgt,     nan=0.0, posinf=1e6, neginf=-1e6)
                    Fdim = Q_feat.shape[1]
                    normal_idx = (Fdim-2, Fdim-1) if feat_has_normals else None
                    nx, ny = batch["info"]["nx"], batch["info"]["ny"]
                    deriv_scale = (nx-1, ny-1)
                    d = total_loss(pred_Q2, tgt, Q_xy, Q_feat, masks,
                                normal_idx=normal_idx, lambdas=lambdas,
                                deriv_scale=deriv_scale, smooth_subset_ratio=0.5)

            for k in tot:
                tot[k] += float(d[k].item())
            nscenes += 1
    for k in tot: tot[k] /= max(nscenes,1)
    return tot

def cmd_train(args):
    set_seed(args.seed)
    device = device_auto()
    print(f"[train] device: {device}")

    train_list = load_list(args.train_list)
    val_list   = load_list(args.val_list) if args.val_list else []
    assert len(train_list) > 0, "Train list vuota."

    # Dataset/DataLoader
    ds_kwargs = dict(
        n_obs=args.n_obs, n_q=args.n_query,
        obs_nearwall_frac=args.obs_nearwall_frac,
        q_nearwall_frac=args.q_nearwall_frac,
        stats_path=args.stats,
        feature_keys=args.feature_keys.split(","),
        include_region_onehot=not args.no_region_onehot,
        include_wall_normals=not args.no_wall_normals,
        exclude_source=args.exclude_source,
        exclude_source_margin=args.exclude_source_margin,
        seed=args.seed
    )
    train_ds = DatasetPIPN(train_list, **ds_kwargs)
    val_ds = DatasetPIPN(val_list, **ds_kwargs) if len(val_list)>0 else None

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=args.workers,
                              collate_fn=collate_single, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers,
                            collate_fn=collate_single, pin_memory=False) if val_ds else None

    # Model (feat_dim = dimensione di Q_feat)
    # per robustezza, prendiamo un batch dal train_loader per stimare F
    tmp = next(iter(train_loader))
    Fdim = tmp["Q_feat"].shape[1]
    model = PIPN(
        feat_dim=Fdim,
        z_dim=args.z_dim,
        enc_hidden=[int(x) for x in args.enc_hidden.split(",")],
        head_hidden=[int(x) for x in args.head_hidden.split(",")],
        activation=args.activation,
        pooling=args.pooling,
        enc_dropout=args.enc_dropout,
        head_dropout=args.head_dropout,
        layer_norm=args.layer_norm
    ).to(device)
    print(f"[train] PIPN params: {model.count_parameters():,}")

    # Optimizer & scheduler
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    elif args.scheduler == "step":
        sched = torch.optim.lr_scheduler.StepLR(optim, step_size=max(1,args.step_size), gamma=args.gamma)
    else:
        sched = None

    lambdas = {
        "u": args.lambda_u,
        "p": args.lambda_p,
        "c": args.lambda_c,
        "div": args.lambda_div,
        "bc": args.lambda_bc,
        "smooth": args.lambda_smooth,
        "tb": args.lambda_tb,
        "backflow": args.lambda_backflow
    }
    feat_has_normals = not args.no_wall_normals

    best_val = float("inf")
    patience_left = args.patience
    os.makedirs("logs", exist_ok=True)
    csv_path = "logs/training_log.csv"
    # ensure checkpoint directory exists
    ckpt_dir = os.path.dirname(args.checkpoint) or "."
    os.makedirs(ckpt_dir, exist_ok=True)
    if not os.path.exists(csv_path):
        with open(csv_path, "w") as f:
            f.write("epoch,train_loss,train_L_sup,train_L_div,train_L_bc,train_L_smooth,train_L_tb,train_L_back,"
                    "val_metric,val_mse_Ux,val_mse_Uy,val_mse_p,val_mse_C,val_mae_Ux,val_mae_Uy,val_mae_p,val_mae_C\n")


    for epoch in range(1, args.epochs+1):
        model.train()
        t0 = time.time()
        losses = {"loss":0.0,"L_sup":0.0,"L_div":0.0,"L_bc":0.0,"L_smooth":0.0,"L_tb":0.0,"L_back":0.0}
        nscenes=0

        for batch in train_loader:
            O_xy   = batch["O_xy"].to(device)
            O_feat = batch["O_feat"].to(device)
            O_y    = batch["O_y"].to(device)
            Q_xy   = batch["Q_xy"].to(device).requires_grad_(True)    # per derivate
            Q_feat = batch["Q_feat"].to(device)
            tgt    = batch["Q_y"].to(device)
            masks  = {k:v.to(device) for k,v in batch["masks"].items()}

            pred_Q, _ = model(O_xy, O_feat, O_y, Q_xy, Q_feat)

            normal_idx = (Fdim-2, Fdim-1) if feat_has_normals else None
            nx, ny = batch["info"]["nx"], batch["info"]["ny"]
            deriv_scale = (nx-1, ny-1)
            d = total_loss(pred_Q, tgt, Q_xy, Q_feat, masks,
                           normal_idx=normal_idx, lambdas=lambdas,
                           deriv_scale=deriv_scale, smooth_subset_ratio=args.smooth_subset_ratio)

            loss = d["loss"]
            loss.backward()

            if args.grad_clip is not None and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)

            optim.step()
            optim.zero_grad(set_to_none=True)

            for k in losses:
                losses[k] += float(d[k].item())
            nscenes += 1

        for k in losses:
            losses[k] /= max(nscenes,1)

        if sched is not None:
            sched.step()

        # Validation
        if val_loader is not None:
            val_dict = evaluate_on_loader(model, val_loader, device, lambdas,
                                          include_phys=args.val_with_physics,
                                          feat_has_normals=feat_has_normals)
            val_key = "loss" if args.val_with_physics else "L_sup"
            val_metric = val_dict[val_key]
        else:
            val_metric = losses["loss"]

        dt = time.time() - t0
        print(f"[epoch {epoch:03d}] "
            f"train/loss={losses['loss']:.4e} (sup={losses['L_sup']:.4e}, "
            f"div={losses['L_div']:.4e}, bc={losses['L_bc']:.4e}, sm={losses['L_smooth']:.4e}, "
            f"tb={losses['L_tb']:.4e}, back={losses['L_back']:.4e}) | "
            f"val/{'loss' if args.val_with_physics else 'L_sup'}={val_metric:.4e} | "
            f"{dt:.1f}s")
               
        # prepara MSE/MAE componenti dalla validazione "leggera"
        val_mse = [0.0, 0.0, 0.0, 0.0]
        val_mae = [0.0, 0.0, 0.0, 0.0]
        if val_loader is not None and not args.val_with_physics:
            # In evaluate_on_loader (include_phys=False) non tornano nel dict per ora:
            # ricomputo qui MSE/MAE per componente (costo trascurabile, batch_size=1)
            with torch.no_grad():
                # prendo un batch qualunque di val per stimare le componenti aggregate
                mse_sum = np.zeros(4, dtype=np.float64)
                mae_sum = np.zeros(4, dtype=np.float64)
                npts = 0
                for vb in val_loader:
                    O_xy   = vb["O_xy"].to(device);  O_feat = vb["O_feat"].to(device);  O_y = vb["O_y"].to(device)
                    Q_xy   = vb["Q_xy"].to(device);  Q_feat = vb["Q_feat"].to(device);  tgt = vb["Q_y"].to(device)
                    pred,_ = model(O_xy, O_feat, O_y, Q_xy, Q_feat)
                    # --- sanitize: evita NaN/Inf nelle metriche aggregate ---
                    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e6, neginf=-1e6)
                    tgt  = torch.nan_to_num(tgt,  nan=0.0, posinf=1e6, neginf=-1e6)
                    err = (pred - tgt).cpu().numpy()
                    mse_sum += (err*err).sum(axis=0)
                    mae_sum += np.abs(err).sum(axis=0)
                    npts += err.shape[0]
                if npts > 0:
                    val_mse = list((mse_sum / npts).ravel())
                    val_mae = list((mae_sum / npts).ravel())

                if val_loader is not None and not args.val_with_physics:
                    print(f"       val MSE: Ux={val_mse[0]:.3e}, Uy={val_mse[1]:.3e}, p={val_mse[2]:.3e}, C={val_mse[3]:.3e}")
                    print(f"       val MAE: Ux={val_mae[0]:.3e}, Uy={val_mae[1]:.3e}, p={val_mae[2]:.3e}, C={val_mae[3]:.3e}")

        # append al CSV
        with open(csv_path, "a") as f:
            f.write(f"{epoch},{losses['loss']:.6e},{losses['L_sup']:.6e},{losses['L_div']:.6e},"
                    f"{losses['L_bc']:.6e},{losses['L_smooth']:.6e},{losses['L_tb']:.6e},{losses['L_back']:.6e},"
                    f"{val_metric:.6e},{val_mse[0]:.6e},{val_mse[1]:.6e},{val_mse[2]:.6e},{val_mse[3]:.6e},"
                    f"{val_mae[0]:.6e},{val_mae[1]:.6e},{val_mae[2]:.6e},{val_mae[3]:.6e}\n")

        
        # checkpointing + early stopping
        if val_metric < best_val - 1e-6:
            best_val = val_metric
            patience_left = args.patience
            torch.save({"state_dict": model.state_dict(),
                        "feat_dim": Fdim,
                        "z_dim": args.z_dim,
                        "enc_hidden": args.enc_hidden,
                        "head_hidden": args.head_hidden}, args.checkpoint)
            print(f"  ↳ salvato checkpoint: {args.checkpoint} (val={best_val:.4e})")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping.")
                break

    print(f"[train] Finito. Best val={best_val:.4e}")

# -----------------------------
# Test
# -----------------------------
@torch.no_grad()
def cmd_test(args):
    device = device_auto()
    print(f"[test] device: {device}")

    test_list = load_list(args.test_list)
    assert len(test_list) > 0, "Test list vuota."

    # Dataset/DataLoader (usa stesse impostazioni del train)
    ds_kwargs = dict(
        n_obs=args.n_obs, n_q=args.n_query,
        obs_nearwall_frac=args.obs_nearwall_frac,
        q_nearwall_frac=args.q_nearwall_frac,
        stats_path=args.stats,
        feature_keys=args.feature_keys.split(","),
        include_region_onehot=not args.no_region_onehot,
        include_wall_normals=not args.no_wall_normals,
        exclude_source=args.exclude_source,
        exclude_source_margin=args.exclude_source_margin,
        seed=args.seed
    )
    test_ds = DatasetPIPN(test_list, **ds_kwargs)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=args.workers,
                             collate_fn=collate_single, pin_memory=False)

    # Carica modello
    # Stimiamo feat_dim dal primo batch (deve combaciare con il checkpoint)
    tmp = next(iter(test_loader))
    Fdim = tmp["Q_feat"].shape[1]

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = PIPN(
        feat_dim=Fdim,
        z_dim=args.z_dim,
        enc_hidden=[int(x) for x in args.enc_hidden.split(",")],
        head_hidden=[int(x) for x in args.head_hidden.split(",")],
        activation=args.activation,
        pooling=args.pooling,
        enc_dropout=args.enc_dropout,
        head_dropout=args.head_dropout,
        layer_norm=args.layer_norm
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Metriche aggregate
    mae_sum = np.zeros(4, dtype=np.float64)
    mse_sum = np.zeros(4, dtype=np.float64)
    n_total = 0

    for batch in test_loader:
        O_xy   = batch["O_xy"].to(device)
        O_feat = batch["O_feat"].to(device)
        O_y    = batch["O_y"].to(device)
        Q_xy   = batch["Q_xy"].to(device)
        Q_feat = batch["Q_feat"].to(device)
        tgt    = batch["Q_y"].to(device)

        pred, _ = model(O_xy, O_feat, O_y, Q_xy, Q_feat)  # standardizzati

        # metriche in spazio standardizzato (coerente con il training)
        err = (pred - tgt).cpu().numpy()  # (N,4)
        mae_sum += np.abs(err).sum(axis=0)
        mse_sum += (err*err).sum(axis=0)
        n_total += err.shape[0]

    mae = mae_sum / max(n_total,1)
    rmse = np.sqrt(mse_sum / max(n_total,1))

    names = ["Ux","Uy","p","C"]
    print("[test] MAE (std-space):")
    for i,n in enumerate(names):
        print(f"  {n:>2s}: {mae[i]:.4e}")
    print("[test] RMSE (std-space):")
    for i,n in enumerate(names):
        print(f"  {n:>2s}: {rmse[i]:.4e}")


def cmd_make_splits(args):
    """
    Crea 5-fold stratificati per preset e salva:
      splits/fold_k/{train.txt,val.txt,test.txt}
    Regole:
      - le "scene" sono cartelle tipo .../Simulazione_XXXX
      - stratificazione per preset letta da mapping.json (se presente),
        altrimenti inferita dal path parent (nome Dataset_*).
    """
    import os, json, random
    random.seed(args.seed)

    # 1) Raccogli elenco scene
    if args.root:
        # Scansiona tutte le Simulazione_XXXX sotto root
        scenes = []
        for name in sorted(os.listdir(args.root)):
            if name.lower().startswith("simulazione_"):
                scenes.append(os.path.join(args.root, name))
    else:
        # Se non c'è root: leggi da un file list
        assert args.scene_list, "Fornisci --root oppure --scene-list"
        with open(args.scene_list, "r") as f:
            scenes = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    assert len(scenes) > 0, "Nessuna scena trovata."

    # 2) Carica mapping.json per preset (se esiste)
    #    mapping.json deve mappare "Simulazione_XXXX" -> {"preset": "..."}
    mapping = {}
    if args.mapping and os.path.exists(args.mapping):
        with open(args.mapping, "r") as f:
            mapping = json.load(f)

        # mapping.json può essere una LISTA (come nel tuo caso) o un DIZIONARIO.
        # Se è una lista, la convertiamo in: { "Simulazione_XXXX": {"preset": "<nome preset>"} }
        if isinstance(mapping, list):
            m = {}
            for it in mapping:
                dest = it.get("dest", "")  # es: ...\Dati_1_preprocessed\Simulazione_0001
                if not dest:
                    continue
                name = os.path.basename(dest)  # -> Simulazione_0001
                preset_dir = it.get("preset_dir", "")  # es: ...\Dataset_canyon_stradale_n200
                preset = os.path.basename(preset_dir) if preset_dir else os.path.basename(os.path.dirname(dest))
                m[name] = {"preset": preset}
            mapping = m


    def get_preset(scene_path):
        name = os.path.basename(scene_path)
        if mapping.get(name) and "preset" in mapping[name]:
            return mapping[name]["preset"]
        # fallback: inferisci dal genitore (Dataset_*)
        parent = os.path.basename(os.path.dirname(scene_path))
        return parent

    # 3) Raggruppa per preset
    by_preset = {}
    for s in scenes:
        p = get_preset(s)
        by_preset.setdefault(p, []).append(s)

    # 4) Shuffle per preset (riproducibile)
    for p in by_preset:
        by_preset[p].sort()
        random.shuffle(by_preset[p])

    # 5) Crea 5-fold bilanciati per preset
    K = 5
    folds = [[] for _ in range(K)]
    for p, arr in by_preset.items():
        for i, s in enumerate(arr):
            folds[i % K].append(s)

    # 6) Scrivi file split
    os.makedirs(args.outdir, exist_ok=True)
    for k in range(K):
        fold_dir = os.path.join(args.outdir, f"fold_{k+1}")
        os.makedirs(fold_dir, exist_ok=True)

        # k-esimo fold come TEST (~20%), il successivo come VAL (~10%), resto TRAIN (~70%)
        test = sorted(folds[k])
        val  = sorted(folds[(k+1) % K])  # semplice rotazione
        train = sorted([s for i in range(K) if i not in [k, (k+1)%K] for s in folds[i]])

        with open(os.path.join(fold_dir, "train.txt"), "w") as f:
            f.write("\n".join(train) + "\n")
        with open(os.path.join(fold_dir, "val.txt"), "w") as f:
            f.write("\n".join(val) + "\n")
        with open(os.path.join(fold_dir, "test.txt"), "w") as f:
            f.write("\n".join(test) + "\n")

        print(f"[make-splits] fold_{k+1}: train={len(train)} val={len(val)} test={len(test)} -> {fold_dir}")


# -----------------------------
# Main / Argparse
# -----------------------------
def build_parser():
    p = argparse.ArgumentParser("PIPN CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # make-stats
    p_stats = sub.add_parser("make-stats", help="Calcola mean/std dei target su train-list (ok==1).")
    p_stats.add_argument("--train-list", required=True, type=str)
    p_stats.add_argument("--out", required=True, type=str, help="Path di output per stats.json")
    p_stats.set_defaults(func=cmd_make_stats)

    # common dataset args
    def add_dataset_args(pp):
        pp.add_argument("--stats", type=str, default=None, help="stats.json (mean/std) calcolate su train")
        pp.add_argument("--n-obs", type=int, default=300)
        pp.add_argument("--n-query", type=int, default=1500)
        pp.add_argument("--obs-nearwall-frac", type=float, default=0.3)
        pp.add_argument("--q-nearwall-frac", type=float, default=0.3)
        pp.add_argument("--feature-keys", type=str,
                        default="dist_wall,dist_inlet,dist_outlet,dist_top,dist_bottom,dx_src,dy_src,dist_src",
                        help="Chiavi da features.npz (separate da virgola)")
        pp.add_argument("--no-region-onehot", action="store_true", help="Disabilita one-hot region_near")
        pp.add_argument("--no-wall-normals", action="store_true", help="Non include normal_wall_x/y anche se presenti")
        pp.add_argument("--exclude-source", action="store_true", help="Ulteriore esclusione di un intorno sorgente")
        pp.add_argument("--exclude-source-margin", type=float, default=0.0, help="Margine extra in pixel")
        pp.add_argument("--workers", type=int, default=0)
        pp.add_argument("--seed", type=int, default=42)

    # common model args
    def add_model_args(pp):
        pp.add_argument("--z-dim", type=int, default=128)
        pp.add_argument("--enc-hidden", type=str, default="64,64,128")
        pp.add_argument("--head-hidden", type=str, default="256,256,128,64")
        pp.add_argument("--activation", type=str, choices=["tanh","relu"], default="tanh")
        pp.add_argument("--pooling", type=str, choices=["mean","max","meanmax"], default="mean")
        pp.add_argument("--enc-dropout", type=float, default=0.0)
        pp.add_argument("--head-dropout", type=float, default=0.0)
        pp.add_argument("--layer-norm", action="store_true")

    # train
    p_train = sub.add_parser("train", help="Addestra la PIPN.")
    p_train.add_argument("--train-list", required=True, type=str)
    p_train.add_argument("--val-list", required=False, type=str, default=None)
    add_dataset_args(p_train)
    add_model_args(p_train)
    p_train.add_argument("--lambda-tb", type=float, default=0.05, help="Peso free-slip top/bottom (uy, dux/dy).")
    p_train.add_argument("--lambda-backflow", type=float, default=0.05, help="Peso penalità backflow all'outlet.")
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--weight-decay", type=float, default=0.0)
    p_train.add_argument("--scheduler", type=str, choices=["none","cosine","step"], default="cosine")
    p_train.add_argument("--step-size", type=int, default=50)
    p_train.add_argument("--gamma", type=float, default=0.1)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--lambda-u", type=float, default=1.0)
    p_train.add_argument("--lambda-p", type=float, default=0.5)
    p_train.add_argument("--lambda-c", type=float, default=1.0)
    p_train.add_argument("--lambda-div", type=float, default=0.1)
    p_train.add_argument("--lambda-bc", type=float, default=0.1)
    p_train.add_argument("--lambda-smooth", type=float, default=0.01)
    p_train.add_argument("--smooth-subset-ratio", type=float, default=0.5)
    p_train.add_argument("--val-with-physics", action="store_true",
                         help="In validazione, calcola la loss fisica (più costosa) oltre alla supervised.")
    p_train.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    p_train.add_argument("--patience", type=int, default=30,
                         help="Early stopping sul metrica di validazione.")
    p_train.set_defaults(func=cmd_train)

    # test
    p_test = sub.add_parser("test", help="Valuta il modello su test-list.")
    p_test.add_argument("--test-list", required=True, type=str)
    add_dataset_args(p_test)
    add_model_args(p_test)
    p_test.add_argument("--checkpoint", type=str, required=True)
    p_test.set_defaults(func=cmd_test)

    # make-splits
    p_ms = sub.add_parser("make-splits", help="Crea 5-fold stratificati per preset.")
    p_ms.add_argument("--root", type=str, default=None, help="Cartella Dati_1_preprocessed (scansiona Simulazione_XXXX).")
    p_ms.add_argument("--scene-list", type=str, default=None, help="In alternativa a --root, file con elenco scene.")
    p_ms.add_argument("--mapping", type=str, default="mapping.json", help="File mapping.json (preset per scena).")
    p_ms.add_argument("--outdir", type=str, default="splits", help="Cartella di output per gli split.")
    p_ms.add_argument("--seed", type=int, default=42)
    p_ms.set_defaults(func=cmd_make_splits)


    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
