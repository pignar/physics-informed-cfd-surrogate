# viz_pipn.py
# Visualizzazione predizioni PIPN vs Ground Truth per una scena
#
# Funzionalità:
#   - Carica una scena (features.npz, internal.csv, meta.json, mask.npy)
#   - Campiona N_obs (70% bulk, 30% near-wall) come osservazioni
#   - Inferenza densa su tutti i punti validi (ok==1)
#   - De-standardizza (stats.json) e ricostruisce campi su griglia
#   - Salva figure: Ux, Uy, p, C, errori, divergenza; overlay edifici/quiver opzionale
#
# Esempio:
#   python viz_pipn.py --scene Dati_1_preprocessed/Simulazione_0001 \
#     --checkpoint checkpoints/best.pt --stats stats_fold1.json \
#     --n-obs 300 --outdir out_viz --with-quiver
#
# Requisiti: torch, numpy, pandas, matplotlib
# Dipendenze interne: model_pipn.PIPN

import os
import json
import argparse
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from model_pipn import PIPN

# ----------------------------
# Helpers: stats, one-hot, ecc
# ----------------------------
def load_stats(stats_path: str):
    with open(stats_path, "r") as f:
        s = json.load(f)
    mean = np.array(s["mean"], dtype=np.float32)  # [Ux,Uy,p,C]
    std  = np.array(s["std"],  dtype=np.float32)
    std[std < 1e-12] = 1.0
    return mean, std

def destandardize(arr_std: np.ndarray, mean: np.ndarray, std: np.ndarray):
    # arr_std: (...,4)
    return arr_std * std.reshape(1,4) + mean.reshape(1,4)

def xy_to_indices(xy: np.ndarray, nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray]:
    """Map normalized coordinates (x,y) in [0,1] to grid indices (iy,ix).

    IMPORTANT:
      - We use rounding (not floor) to be robust to floating-point representation
        of values like k/(nx-1). Using floor can systematically leave entire rows/cols
        unfilled when scattering back to a grid.
    """
    x = np.clip(xy[:, 0], 0.0, 1.0)
    y = np.clip(xy[:, 1], 0.0, 1.0)

    # Round to nearest grid index and clip.
    ix = np.rint(x * (nx - 1)).astype(np.int64)
    iy = np.rint(y * (ny - 1)).astype(np.int64)

    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)
    return iy, ix


def one_hot_region_near(region_int: np.ndarray) -> np.ndarray:
    out = np.zeros((region_int.size, 5), dtype=np.float32)
    mask = (region_int >= 1) & (region_int <= 5)
    idx = region_int[mask].astype(np.int64) - 1
    out[np.where(mask)[0], idx] = 1.0
    return out

def gather_geom_features_on_points(feat_grid: Dict[str,np.ndarray],
                                   iy: np.ndarray, ix: np.ndarray,
                                   feature_keys: List[str],
                                   include_region_onehot: bool,
                                   include_wall_normals: bool) -> np.ndarray:
    feats = []
    for k in feature_keys:
        vals = feat_grid[k][iy, ix].astype(np.float32).reshape(-1,1)
        feats.append(vals)
    if include_region_onehot:
        reg = feat_grid["region_near"][iy, ix]
        feats.append(one_hot_region_near(reg.reshape(-1)))
    if include_wall_normals:
        if ("normal_wall_x" in feat_grid) and ("normal_wall_y" in feat_grid):
            feats.append(feat_grid["normal_wall_x"][iy, ix].astype(np.float32).reshape(-1,1))
            feats.append(feat_grid["normal_wall_y"][iy, ix].astype(np.float32).reshape(-1,1))
        else:
            feats.append(np.zeros((iy.size,1), dtype=np.float32))
            feats.append(np.zeros((iy.size,1), dtype=np.float32))
    if len(feats)==0:
        return np.zeros((iy.size,0), dtype=np.float32)
    return np.concatenate(feats, axis=1)

# ----------------------------
# Caricamento scena e preparazione O/Q
# ----------------------------
def load_scene(scene_dir: str):
    with open(os.path.join(scene_dir,"meta.json"), "r") as f:
        meta = json.load(f)
    nx, ny = int(meta["grid"]["nx"]), int(meta["grid"]["ny"])
    mask = np.load(os.path.join(scene_dir,"mask.npy"))  # (ny,nx), typically 0=fluid, 1=solid
    if mask.dtype != np.int8 and mask.dtype != np.int16 and mask.dtype != np.int32 and mask.dtype != np.int64:
        mask = mask.astype(np.int8)
    feats = np.load(os.path.join(scene_dir,"features.npz"))
    feat_grid = {k: feats[k] for k in feats.files}  # include 'ok' bool
    df = pd.read_csv(os.path.join(scene_dir,"internal.csv"), header=[0,1])

    XY = np.stack([df[("C","x")].to_numpy(np.float32),
                   df[("C","y")].to_numpy(np.float32)], axis=1)  # (N,2)
    Ux = df[("U","x")].to_numpy(np.float32).reshape(-1,1)
    Uy = df[("U","y")].to_numpy(np.float32).reshape(-1,1)
    p  = df[("p"," ")].to_numpy(np.float32).reshape(-1,1)
    C  = df[("Conc"," ")].to_numpy(np.float32).reshape(-1,1)
    Y  = np.concatenate([Ux,Uy,p,C], axis=1)  # (N,4)

    return meta, mask, feat_grid, XY, Y, nx, ny

def make_obs_and_dense_query(feat_grid, XY, Y, nx, ny,
                             n_obs=300, obs_nearwall_frac=0.3,
                             feature_keys=None, include_region_onehot=True,
                             include_wall_normals=True, seed=123):
    rng = np.random.default_rng(seed)

    ok = feat_grid["ok"].astype(bool)
    region = feat_grid["region_near"].astype(np.uint8)

    iy_all, ix_all = xy_to_indices(XY, nx, ny)
    valid = ok[iy_all, ix_all]
    near_wall = (region[iy_all, ix_all] == 1) & valid
    bulk = valid & (~near_wall)

    idx_bulk = np.where(bulk)[0]
    idx_nw   = np.where(near_wall)[0]

    n_obs_nw = int(round(n_obs * obs_nearwall_frac))
    n_obs_bulk = max(n_obs - n_obs_nw, 0)

    def sample(cand, k):
        if cand.size==0:
            return np.array([], dtype=np.int64)
        if cand.size >= k:
            return rng.choice(cand, size=k, replace=False)
        else:
            extra = rng.choice(cand, size=(k - cand.size), replace=True)
            return np.concatenate([cand, extra], axis=0)

    idx_obs = np.concatenate([sample(idx_nw, n_obs_nw),
                              sample(idx_bulk, n_obs_bulk)], axis=0)
    rng.shuffle(idx_obs)

    # Query densa: tutti i punti validi
    idx_q = np.where(valid)[0]

    # Costruisci feature per O e Q
    use_keys = feature_keys or ["dist_wall","dist_inlet","dist_outlet","dist_top","dist_bottom","dx_src","dy_src","dist_src"]

    O_xy = XY[idx_obs,:].astype(np.float32)
    Q_xy = XY[idx_q,:].astype(np.float32)

    iy_obs, ix_obs = iy_all[idx_obs], ix_all[idx_obs]
    iy_q,   ix_q   = iy_all[idx_q],   ix_all[idx_q]

    O_feat = gather_geom_features_on_points(feat_grid, iy_obs, ix_obs, use_keys,
                                            include_region_onehot, include_wall_normals)
    Q_feat = gather_geom_features_on_points(feat_grid, iy_q, ix_q, use_keys,
                                            include_region_onehot, include_wall_normals)

    O_y = Y[idx_obs,:].astype(np.float32)
    Q_y = Y[idx_q,:].astype(np.float32)

    # maschera near-wall sui Q (per eventuali analisi)
    Q_near_wall = (region[iy_q, ix_q] == 1)

    return (O_xy, O_feat, O_y, Q_xy, Q_feat, Q_y, Q_near_wall, idx_q, iy_q, ix_q)

# ----------------------------
# Ricostruzione su griglia & divergenza
# ----------------------------
def scatter_to_grid(values: np.ndarray, iy: np.ndarray, ix: np.ndarray, ny: int, nx: int,
                    fill=np.nan) -> np.ndarray:
    """
    values: (N,) o (N,4) ecc. Da spargere su (ny,nx) usando (iy,ix).
    """
    if values.ndim == 1:
        G = np.full((ny,nx), fill, dtype=values.dtype)
        G[iy, ix] = values
        return G
    else:
        C = values.shape[1]
        G = np.full((C, ny, nx), fill, dtype=values.dtype)
        for c in range(C):
            G[c, iy, ix] = values[:,c]
        return G  # (C,ny,nx)

def divergence_on_grid(Ux: np.ndarray, Uy: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """
    Divergenza a differenze finite centrali (con forward/backward ai bordi).
    Ux,Uy: (ny,nx)
    """
    ny, nx = Ux.shape
    dUx_dx = np.zeros_like(Ux)
    dUy_dy = np.zeros_like(Uy)

    # dUx/dx
    dUx_dx[:,1:-1] = (Ux[:,2:] - Ux[:,:-2]) / (2*dx)
    dUx_dx[:,0]    = (Ux[:,1] - Ux[:,0]) / dx
    dUx_dx[:,-1]   = (Ux[:,-1] - Ux[:,-2]) / dx

    # dUy/dy
    dUy_dy[1:-1,:] = (Uy[2:,:] - Uy[:-2,:]) / (2*dy)
    dUy_dy[0,:]    = (Uy[1,:] - Uy[0,:]) / dy
    dUy_dy[-1,:]   = (Uy[-1,:] - Uy[-2,:]) / dy

    return dUx_dx + dUy_dy

# ----------------------------
# Plot
# ----------------------------
def _imshow(ax, img, title, cmap="viridis", vmin=None, vmax=None):
    im = ax.imshow(img, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return im

def overlay_mask(ax, mask_buildings, alpha=0.25):
    # mask_buildings: True dove c'è solido (tipicamente mask==1)
    ax.imshow(mask_buildings, origin="lower", aspect="auto", cmap="gray", alpha=alpha)

def maybe_quiver(ax, Ux, Uy, step=10, scale=None):
    ny, nx = Ux.shape
    Y, X = np.mgrid[0:ny, 0:nx]
    ax.quiver(X[::step,::step], Y[::step,::step],
              Ux[::step,::step], Uy[::step,::step],
              angles="xy", scale_units="xy", scale=scale, width=0.002)
    
def scatter_points(ax, xy, values, title, cmap="viridis", s=8):
    """
    xy: (N,2) in coordinate normalizzate [0,1]
    values: (N,)
    """
    ax.scatter(xy[:,0], xy[:,1], c=values, s=s, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0,1); ax.set_ylim(0,1)

def save_figure(fig, outpath):
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)

# ----------------------------
# Pipeline principale
# ----------------------------
def run_infer_and_plot(scene_dir: str, checkpoint: str, stats_path: str,
                       outdir: str, n_obs: int = 300, obs_nearwall_frac: float = 0.3,
                       feature_keys: str = "dist_wall,dist_inlet,dist_outlet,dist_top,dist_bottom,dx_src,dy_src,dist_src",
                       no_region_onehot: bool = False, no_wall_normals: bool = False,
                       with_quiver: bool = False, quiver_step: int = 10, scatter: bool = False):
    # Carica dati scena
    meta, mask, feat_grid, XY, Y, nx, ny = load_scene(scene_dir)

    # Costruisci O e query densa (tutti i validi)
    keys = [k.strip() for k in feature_keys.split(",") if k.strip()]
    O_xy, O_feat, O_y, Q_xy, Q_feat, Q_y, Q_nw, idx_q, iy_q, ix_q = make_obs_and_dense_query(
        feat_grid, XY, Y, nx, ny,
        n_obs=n_obs, obs_nearwall_frac=obs_nearwall_frac,
        feature_keys=keys,
        include_region_onehot=not no_region_onehot,
        include_wall_normals=not no_wall_normals
    )

    # Carica modello
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Fdim = Q_feat.shape[1]

    # Infer param dal checkpoint se vuoi; qui li passi da default del modello
    ckpt = torch.load(checkpoint, map_location=device)
    z_dim = ckpt.get("z_dim", 128)
    enc_hidden = [int(x) for x in str(ckpt.get("enc_hidden","64,64,128")).split(",")]
    head_hidden = [int(x) for x in str(ckpt.get("head_hidden","256,256,128,64")).split(",")]

    model = PIPN(
        feat_dim=Fdim,
        z_dim=z_dim,
        enc_hidden=enc_hidden,
        head_hidden=head_hidden,
        activation="tanh",
        pooling="mean",
        enc_dropout=0.0,
        head_dropout=0.0,
        layer_norm=False
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Stats (μ,σ) per (de-)standardizzare
    mean, std = load_stats(stats_path)

    # Tensori (Batch=1 scena)
    O_xy_t   = torch.from_numpy(O_xy).to(device)
    O_feat_t = torch.from_numpy(O_feat).to(device)
    # standardizza O_y per l'encoder (il modello si aspetta targets standardizzati)
    O_y_std  = (torch.from_numpy(O_y).to(device) - torch.from_numpy(mean).to(device)) / torch.from_numpy(std).to(device)

    Q_xy_t   = torch.from_numpy(Q_xy).to(device)
    Q_feat_t = torch.from_numpy(Q_feat).to(device)

    # Forward (senza grad)
    with torch.no_grad():
        pred_std, _ = model(O_xy_t, O_feat_t, O_y_std, Q_xy_t, Q_feat_t)  # (Nq,4) std-space
    pred_std_np = pred_std.detach().cpu().numpy()

    # De-standardizza pred e GT
    pred_np = destandardize(pred_std_np, mean, std)  # (Nq,4)
    gt_np   = Q_y  # già in unità fisiche

    # Ricostruisci griglie
    pred_grid = scatter_to_grid(pred_np, iy_q, ix_q, ny, nx, fill=np.nan)   # (4,ny,nx)
    gt_grid   = scatter_to_grid(gt_np,   iy_q, ix_q, ny, nx, fill=np.nan)   # (4,ny,nx)

    names = ["Ux","Uy","p","C"]
    for i, name in enumerate(names):
        os.makedirs(outdir, exist_ok=True)

        # range coerenti (usa range GT per colormap)
        vmin = np.nanpercentile(gt_grid[i], 1)
        vmax = np.nanpercentile(gt_grid[i], 99)

        fig, axs = plt.subplots(1,3, figsize=(14,4))
        im0 = _imshow(axs[0], gt_grid[i], f"GT {name}", vmin=vmin, vmax=vmax)
        im1 = _imshow(axs[1], pred_grid[i], f"Pred {name}", vmin=vmin, vmax=vmax)
        err = pred_grid[i] - gt_grid[i]
        im2 = _imshow(axs[2], err, f"Error {name}", cmap="coolwarm")
        # overlay edifici (solido = ~mask)
        buildings = (mask.astype(int) == 1)  # solidi
        overlay_mask(axs[0], buildings, alpha=0.35)
        overlay_mask(axs[1], buildings, alpha=0.35)
        overlay_mask(axs[2], buildings, alpha=0.35)

        if with_quiver and name in ("Ux","Uy"):
            # quiver sul campo di velocità (usa pred per coerenza)
            maybe_quiver(axs[1], pred_grid[0], pred_grid[1], step=quiver_step)

        cbar0 = fig.colorbar(im0, ax=axs[0]); cbar1 = fig.colorbar(im1, ax=axs[1]); cbar2 = fig.colorbar(im2, ax=axs[2])
        save_figure(fig, os.path.join(outdir, f"{name}.png"))

        # --- Divergenza dal campo PRED (su griglia) ---
    Ux_pred = pred_grid[0]
    Uy_pred = pred_grid[1]
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)
    div = divergence_on_grid(Ux_pred, Uy_pred, dx=dx, dy=dy)


    fig, ax = plt.subplots(1,1, figsize=(6,4))
    im = _imshow(ax, div, "div(U) (pred)", cmap="coolwarm")
    buildings = (mask.astype(int) == 1)
    overlay_mask(ax, buildings, alpha=0.35)
    fig.colorbar(im, ax=ax)
    save_figure(fig, os.path.join(outdir, "divergence.png"))

    # --------- SCATTER su punti di query (facoltativo con --scatter) ----------
    if scatter:
        # Predizioni e GT sui punti di query (in unità fisiche)
        pred_on_Q = pred_np          # (Nq,4)
        gt_on_Q   = gt_np            # (Nq,4)
        err_on_Q  = pred_on_Q - gt_on_Q
        xy_Q      = Q_xy             # (Nq,2) in [0,1]^2

        # 1) Scatter delle predizioni ai punti di query
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        axs = axs.ravel()
        names = ["Ux", "Uy", "p", "C"]
        for i, name in enumerate(names):
            sc = axs[i].scatter(xy_Q[:, 0], xy_Q[:, 1], c=pred_on_Q[:, i], s=8, cmap="viridis")
            axs[i].set_title(f"Scatter Pred {name}")
            axs[i].set_xlabel("x"); axs[i].set_ylabel("y")
            axs[i].set_xlim(0, 1); axs[i].set_ylim(0, 1)
            fig.colorbar(sc, ax=axs[i])
        save_figure(fig, os.path.join(outdir, "scatter_pred.png"))

        # 2) Scatter dell'errore (pred − GT) ai punti di query
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        axs = axs.ravel()
        for i, name in enumerate(names):
            sc = axs[i].scatter(xy_Q[:, 0], xy_Q[:, 1], c=err_on_Q[:, i], s=8, cmap="coolwarm")
            axs[i].set_title(f"Scatter Error {name}")
            axs[i].set_xlabel("x"); axs[i].set_ylabel("y")
            axs[i].set_xlim(0, 1); axs[i].set_ylim(0, 1)
            fig.colorbar(sc, ax=axs[i])
        save_figure(fig, os.path.join(outdir, "scatter_error.png"))


    # Metriche globali (MAE/RMSE) in unità fisiche
    mae = np.nanmean(np.abs(pred_grid - gt_grid), axis=(1,2))
    rmse = np.sqrt(np.nanmean((pred_grid - gt_grid)**2, axis=(1,2)))
    report = {names[i]: {"MAE": float(mae[i]), "RMSE": float(rmse[i])} for i in range(4)}
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("[viz] metrics:", report)
    print(f"[viz] Figure salvate in: {outdir}")

# ----------------------------
# CLI
# ----------------------------
def build_parser():
    p = argparse.ArgumentParser("PIPN Visualization")
    p.add_argument("--scene", required=True, type=str, help="Cartella Simulazione_xxxx")
    p.add_argument("--checkpoint", required=True, type=str)
    p.add_argument("--stats", required=True, type=str)
    p.add_argument("--outdir", required=True, type=str)
    p.add_argument("--n-obs", type=int, default=300)
    p.add_argument("--obs-nearwall-frac", type=float, default=0.3)
    p.add_argument("--feature-keys", type=str,
                   default="dist_wall,dist_inlet,dist_outlet,dist_top,dist_bottom,dx_src,dy_src,dist_src")
    p.add_argument("--no-region-onehot", action="store_true")
    p.add_argument("--no-wall-normals", action="store_true")
    p.add_argument("--with-quiver", action="store_true")
    p.add_argument("--quiver-step", type=int, default=10)
    p.add_argument("--scatter", action="store_true", help="Salva scatter plot su punti di query (pred/err per variabile).")
    return p

def main():
    args = build_parser().parse_args()
    run_infer_and_plot(
    scene_dir=args.scene,
    checkpoint=args.checkpoint,
    stats_path=args.stats,
    outdir=args.outdir,
    n_obs=args.n_obs,
    obs_nearwall_frac=args.obs_nearwall_frac,
    feature_keys=args.feature_keys,
    no_region_onehot=args.no_region_onehot,
    no_wall_normals=args.no_wall_normals,
    with_quiver=args.with_quiver,
    quiver_step=args.quiver_step,
    scatter=args.scatter
)


if __name__ == "__main__":
    main()
