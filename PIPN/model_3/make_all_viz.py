#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_all_viz.py

Valutazione/visualizzazione PIPN (model_3) con:
- Visualizzazione GT / Pred / Error per (Ux, Uy, p, C)
- Diagnostica div(U_pred)
- Metriche plume su C con soglia *per-scena*:
    Cmax_rob = P{scene_cmax_percentile}(C_GT_scena)
    thr_scene = max(Cmax_rob * scene_thr_frac, thr_eps)

- Metriche addizionali su C:
    * Weighted vertical-slice Wasserstein-1 (SWw) tra C_GT e C_Pred
    * Jensen–Shannon distance (JS) sulla distribuzione spaziale di massa

- Metriche di errore di ricostruzione per ogni campo (Ux, Uy, p, C), per scena e aggregate:
    MAE
    RMSE
    Relative L2 error = ||pred-gt||2 / ||gt||2
    NRMSE = RMSE / RMS(GT)

- Metriche specifiche plume (solo per C), calcolate *sulle celle GT>=thr_scene*:
    MAE_in_plume
    Relative_L2_in_plume

Gestione denominatori piccoli:
- Se un denominatore (||gt||2 o RMS(GT)) è < denom_eps -> si salva NaN e una flag nel JSON.

Output:
- metrics_fold{fold}.json  (nuovo nome)
- C_metrics_fold{fold}.csv (mantiene il CSV precedente per compatibilità)
- C_histogram_fold{fold}.png
- per scena: immagini in viz/fold{fold}/viz_test_scene_XXXX/

Uso tipico:
  python make_all_viz.py -fold 1 --data-root ..\..\Dati_3_20251204_preprocessed
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Robust import path (script in .../PIPN_1/model_3)
THIS_DIR = Path(__file__).resolve().parent          # .../PIPN_1/model_3
PIPN_ROOT = THIS_DIR.parent                         # .../PIPN_1

if str(PIPN_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPN_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from model_pipn import PIPN  # type: ignore
import viz_pipn  # type: ignore


# ---------------------------------------------------------------------
# Jensen–Shannon distance (robusta, simmetrica) tra distribuzioni discrete
def js_distance(P, Q, base=2):
    """Jensen–Shannon distance between two discrete distributions."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape.")

    sP = P.sum()
    sQ = Q.sum()
    if sP <= 0 or sQ <= 0:
        raise ValueError("P and Q must have positive sum (non-empty distributions).")

    P = P / sP
    Q = Q / sQ
    M = 0.5 * (P + Q)

    def kl_divergence(A, B):
        mask = A > 0  # avoid log(0)
        return float(np.sum(A[mask] * np.log(A[mask] / B[mask])))

    jsd = 0.5 * kl_divergence(P, M) + 0.5 * kl_divergence(Q, M)

    if base == 2:
        jsd /= np.log(2)
    elif base == np.e:
        pass
    else:
        jsd /= np.log(base)

    return float(np.sqrt(max(jsd, 0.0)))


# ---------------------------------------------------------------------
# Wasserstein verticale — incluso qui per robustezza
def sliced_wasserstein_vertical_weighted(P, Q, h=1.0, weight_mode="sym_avg"):
    """
    Weighted vertical-slice Wasserstein-1 between two 2D nonnegative fields P and Q.

    P, Q: ndarray (Nx, Ny) non-negative (non serve normalizzazione).
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    assert P.shape == Q.shape, "P and Q must have the same shape"

    Nx, Ny = P.shape
    num = 0.0
    den = 0.0

    for i in range(Nx):
        P_col = P[i, :]
        Q_col = Q[i, :]

        SP = P_col.sum()
        SQ = Q_col.sum()

        if weight_mode == "P":
            w = SP
        elif weight_mode == "sym_avg":
            w = 0.5 * (SP + SQ)
        elif weight_mode == "sym_sum":
            w = SP + SQ
        else:
            raise ValueError("weight_mode must be one of: 'P', 'sym_avg', 'sym_sum'")

        if w == 0.0:
            continue

        if SP == 0.0 and SQ == 0.0:
            W_i = 0.0
        elif SP == 0.0 or SQ == 0.0:
            W_i = h * (Ny - 1)
        else:
            p = P_col / SP
            q = Q_col / SQ
            Fp = np.cumsum(p)
            Fq = np.cumsum(q)
            W_i = h * np.sum(np.abs(Fp[:-1] - Fq[:-1]))

        num += w * W_i
        den += w

    return 0.0 if den == 0.0 else (num / den)


# ---------------------------------------------------------------------
def _safe_makedirs(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _resolve_existing_path(raw: str, *, label: str, bases: list[Path]) -> Path:
    """Resolve a possibly-relative path trying multiple bases.

    This makes the script robust to different working directories (e.g. when split files
    were generated from a different folder).
    """
    p = Path(raw)
    if p.is_absolute():
        return p

    # First try relative to current working directory
    cand = (Path.cwd() / p).resolve()
    if cand.exists():
        return cand

    # Then try relative to provided bases
    for b in bases:
        cand = (b / p).resolve()
        if cand.exists():
            return cand

    # Fall back to cwd-resolved even if it doesn't exist (for better error message downstream)
    return (Path.cwd() / p).resolve()


def _read_scene_list(split_file: Path, data_root: Path) -> List[Path]:
    """Legge la lista scene dallo split file e la risolve in path esistenti."""
    split_file = Path(split_file)
    data_root = Path(data_root)

    if not split_file.exists():
        raise FileNotFoundError(f"Split file non trovato: {split_file}")

    lines = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scenes: List[Path] = []

    for raw in lines:
        ln = raw.replace("/", "\\")  # normalizza un minimo

        m = re.search(r"(Simulazione_\d{4})", ln)
        if m:
            name = m.group(1)
            scenes.append((data_root / name).resolve())
            continue

        if re.fullmatch(r"\d{1,6}", ln):
            ln = f"Simulazione_{int(ln):04d}"

        if ln.startswith("Simulazione_"):
            scenes.append((data_root / ln).resolve())
            continue

        p = Path(ln)
        if p.is_absolute() and p.exists():
            scenes.append(p)
            continue

        scenes.append((data_root / ln).resolve())

    return scenes


def _find_split_file(data_root: Path, fold: int, split_name: str = "test") -> Path:
    data_root = Path(data_root)
    this_dir = Path(__file__).resolve().parent

    candidates = [
        this_dir / "splits" / f"fold{fold}" / f"{split_name}.txt",
        this_dir / "splits" / f"{split_name}.txt",
        data_root / "splits" / f"fold{fold}" / f"{split_name}.txt",
        data_root / "splits" / f"{split_name}.txt",
    ]
    for p in candidates:
        if p.exists():
            print(f"[split] trovato: {p}")
            return p
    raise FileNotFoundError(
        f"File split {split_name}.txt non trovato. Cercati:\n" + "\n".join(str(p) for p in candidates)
    )


def _find_checkpoint_for_fold(fold: int) -> Path:
    candidates = [
        THIS_DIR / "ckpts" / f"fold{fold}_best.pt",
        THIS_DIR / "ckpts" / f"fold{fold}_best.pth",
        THIS_DIR / "ckpts" / f"fold{fold}.pt",
        THIS_DIR / "ckpts" / f"fold{fold}.pth",
        THIS_DIR / f"fold{fold}_best.pt",
        THIS_DIR / "best.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Checkpoint non trovato (ckpts/) per il fold richiesto.")


def _find_stats_for_fold(fold: int) -> Path:
    candidates = [
        THIS_DIR / "stats" / f"stats_fold{fold}.json",
        THIS_DIR / "stats" / f"stats_fold{fold}.JSON",
        THIS_DIR / f"stats_fold{fold}.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Stats non trovate (stats/stats_foldX.json) per il fold richiesto.")


def _extract_pred_tensor(model_out):
    if isinstance(model_out, (tuple, list)):
        return model_out[0]
    return model_out


def _load_model_from_ckpt(ckpt_path: Path, feat_dim: int) -> Tuple[PIPN, torch.device, Dict[str, Any], Dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)

    z_dim = int(ckpt.get("z_dim", 128)) if isinstance(ckpt, dict) else 128
    enc_hidden = [int(x) for x in str(ckpt.get("enc_hidden", "64,64,128")).split(",")] if isinstance(ckpt, dict) else [64, 64, 128]
    head_hidden = [int(x) for x in str(ckpt.get("head_hidden", "256,256,128,64")).split(",")] if isinstance(ckpt, dict) else [256, 256, 128, 64]

    model = PIPN(
        feat_dim=feat_dim,
        z_dim=z_dim,
        enc_hidden=enc_hidden,
        head_hidden=head_hidden,
        activation="tanh",
        pooling="mean",
        enc_dropout=0.0,
        head_dropout=0.0,
        layer_norm=False,
    ).to(device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and any(k in ckpt for k in ["model", "state_dict"]):
        state = ckpt.get("model", ckpt.get("state_dict"))
    else:
        state = ckpt

    if isinstance(state, dict):
        new_state = {}
        for k, v in state.items():
            nk = k[7:] if isinstance(k, str) and k.startswith("module.") else k
            new_state[nk] = v
        state = new_state

    model.load_state_dict(state)  # type: ignore[arg-type]
    model.eval()

    meta_params = {"z_dim": z_dim, "enc_hidden": enc_hidden, "head_hidden": head_hidden}
    ckpt_meta: Dict[str, Any] = {}
    if isinstance(ckpt, dict):
        for k in ["epoch", "step", "val_loss", "train_loss"]:
            if k in ckpt:
                ckpt_meta[k] = ckpt[k]
    return model, device, meta_params, ckpt_meta


def _percentile(values: np.ndarray, pct: float) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(np.percentile(v, pct))


def _plot_histogram(values: np.ndarray, thr: float, title: str, out_png: Path, bins: int = 200) -> None:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(v, bins=bins)
    if np.isfinite(thr):
        ax.axvline(thr, color="red", linewidth=2, label=f"thr = {thr:.4e}")
        ax.legend(loc="best")
    ax.set_title(title)
    ax.set_xlabel("C")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _confusion_counts(gt_mask: np.ndarray, pred_mask: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int(np.logical_and(gt_mask, pred_mask).sum())
    fp = int(np.logical_and(~gt_mask, pred_mask).sum())
    fn = int(np.logical_and(gt_mask, ~pred_mask).sum())
    tn = int(np.logical_and(~gt_mask, ~pred_mask).sum())
    return tp, fp, fn, tn


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = (2 * tp + fp + fn)
    return 0.0 if denom == 0 else float((2 * tp) / denom)


def _precision(tp: int, fp: int) -> float:
    denom = tp + fp
    return 0.0 if denom == 0 else float(tp / denom)


def _recall(tp: int, fn: int) -> float:
    denom = tp + fn
    return 0.0 if denom == 0 else float(tp / denom)


def _plot_confusion_overlay(
    gt_mask: np.ndarray,
    tp_mask: np.ndarray,
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
    thr: float,
    title: str,
    out_png: Path,
) -> None:
    """Overlay plume: assi x/y, niente colorbar, niente label C_GT."""
    ny, nx = gt_mask.shape
    iy_tp, ix_tp = np.where(tp_mask)
    iy_fp, ix_fp = np.where(fp_mask)
    iy_fn, ix_fn = np.where(fn_mask)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    # sfondo: maschera GT plume (non mostra valori di C)
    ax.imshow(gt_mask, origin="lower", cmap="Greys", alpha=0.35)

    has_any = False
    if ix_tp.size:
        ax.scatter(ix_tp, iy_tp, s=10, marker="s", c="green", label="TP")
        has_any = True
    if ix_fp.size:
        ax.scatter(ix_fp, iy_fp, s=10, marker="s", c="blue", label="FP")
        has_any = True
    if ix_fn.size:
        ax.scatter(ix_fn, iy_fn, s=10, marker="s", c="orange", label="FN")
        has_any = True

    ax.set_title(f"{title}\nthr={thr:.4e}")
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if has_any:
        ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------
def _compute_field_metrics(
    gt: np.ndarray,
    pr: np.ndarray,
    denom_eps: float,
) -> Dict[str, Any]:
    """Metriche su un vettore 1D di punti (gt, pr)."""
    gt = np.asarray(gt, dtype=np.float64)
    pr = np.asarray(pr, dtype=np.float64)
    ok = np.isfinite(gt) & np.isfinite(pr)
    if not np.any(ok):
        return {
            "n": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "rel_l2": float("nan"),
            "nrmse_rms_gt": float("nan"),
            "flags": {"empty": True, "small_denom_rel_l2": True, "small_denom_rms_gt": True},
        }

    g = gt[ok]
    p = pr[ok]
    e = p - g
    n = int(g.size)

    mae = float(np.mean(np.abs(e)))
    mse = float(np.mean(e * e))
    rmse = float(np.sqrt(mse))

    gt_l2 = float(np.sqrt(np.sum(g * g)))
    err_l2 = float(np.sqrt(np.sum(e * e)))
    rms_gt = float(np.sqrt(np.mean(g * g)))

    flags = {"empty": False, "small_denom_rel_l2": False, "small_denom_rms_gt": False}
    rel_l2 = float("nan")
    nrmse = float("nan")

    if gt_l2 < denom_eps:
        flags["small_denom_rel_l2"] = True
    else:
        rel_l2 = float(err_l2 / gt_l2)

    if rms_gt < denom_eps:
        flags["small_denom_rms_gt"] = True
    else:
        nrmse = float(rmse / rms_gt)

    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "nrmse_rms_gt": nrmse,
        "denoms": {"gt_l2": gt_l2, "rms_gt": rms_gt},
        "flags": flags,
    }


def _accum_add(acc: Dict[str, float], gt: np.ndarray, pr: np.ndarray) -> None:
    gt = np.asarray(gt, dtype=np.float64)
    pr = np.asarray(pr, dtype=np.float64)
    ok = np.isfinite(gt) & np.isfinite(pr)
    if not np.any(ok):
        return
    g = gt[ok]
    p = pr[ok]
    e = p - g
    acc["n"] += float(g.size)
    acc["sum_abs"] += float(np.sum(np.abs(e)))
    acc["sum_sq"] += float(np.sum(e * e))
    acc["sum_gt_sq"] += float(np.sum(g * g))


def _accum_finalize(acc: Dict[str, float], denom_eps: float) -> Dict[str, Any]:
    n = int(acc["n"])
    if n <= 0:
        return {
            "n": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "rel_l2": float("nan"),
            "nrmse_rms_gt": float("nan"),
            "flags": {"empty": True, "small_denom_rel_l2": True, "small_denom_rms_gt": True},
        }

    mae = float(acc["sum_abs"] / acc["n"])
    rmse = float(np.sqrt(acc["sum_sq"] / acc["n"]))

    gt_l2 = float(np.sqrt(acc["sum_gt_sq"]))
    err_l2 = float(np.sqrt(acc["sum_sq"]))
    rms_gt = float(np.sqrt(acc["sum_gt_sq"] / acc["n"]))

    flags = {"empty": False, "small_denom_rel_l2": False, "small_denom_rms_gt": False}
    rel_l2 = float("nan")
    nrmse = float("nan")

    if gt_l2 < denom_eps:
        flags["small_denom_rel_l2"] = True
    else:
        rel_l2 = float(err_l2 / gt_l2)

    if rms_gt < denom_eps:
        flags["small_denom_rms_gt"] = True
    else:
        nrmse = float(rmse / rms_gt)

    return {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "nrmse_rms_gt": nrmse,
        "denoms": {"gt_l2": gt_l2, "rms_gt": rms_gt},
        "flags": flags,
    }


def _macro_mean(per_scene_vals: List[Optional[float]]) -> float:
    vals = [v for v in per_scene_vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------
@dataclass
class Args:
    fold: int
    data_root: Path
    out_dir: Path

    # Visual A
    n_obs: int
    obs_nearwall_frac: float
    feature_keys: str
    no_region_onehot: bool
    no_wall_normals: bool
    with_quiver: bool
    quiver_step: int
    scatter: bool
    max_scenes: int | None

    # Plume B (soglia per scena)
    scene_cmax_percentile: float
    scene_thr_frac: float
    thr_eps: float

    # (solo per istogramma fold-level di riferimento)
    fold_hist_percentile: float

    # denominatori piccoli per metriche relative
    denom_eps: float


def _parse_args() -> Args:
    ap = argparse.ArgumentParser("make_all_viz_definitivo (PIPN)")
    ap.add_argument("-fold", type=int, required=True)
    ap.add_argument("--data-root", type=str, required=True)

    ap.add_argument("--out-dir", type=str, default=None, help="default: viz/fold{fold}")
    ap.add_argument("--max-scenes", type=int, default=None)

    # A: infer/plot controls
    ap.add_argument("--n-obs", type=int, default=300)
    ap.add_argument("--obs-nearwall-frac", type=float, default=0.3)
    ap.add_argument(
        "--feature-keys",
        type=str,
        default="dist_wall,dist_inlet,dist_outlet,dist_top,dist_bottom,dx_src,dy_src,dist_src",
    )
    ap.add_argument("--no-region-onehot", action="store_true")
    ap.add_argument("--no-wall-normals", action="store_true")
    ap.add_argument("--with-quiver", action="store_true")
    ap.add_argument("--quiver-step", type=int, default=10)
    ap.add_argument("--scatter", action="store_true")

    # B: plume threshold per scena
    ap.add_argument("--scene-cmax-percentile", type=float, default=90.0,
                    help="Percentile scena usato come Cmax robusto (default 90 = esclude top 10%).")
    ap.add_argument("--scene-thr-frac", type=float, default=0.1,
                    help="Frazione di Cmax_rob usata come soglia (default 0.1 = /10).")
    ap.add_argument("--thr-eps", type=float, default=1e-6,
                    help="Soglia minima assoluta: thr_scene = max(Cmax_rob*frac, eps).")

    # Solo per istogramma fold-level (riferimento)
    ap.add_argument("--fold-hist-percentile", type=float, default=90.0,
                    help="Percentile di riferimento mostrato nell'istogramma fold-level (non usato per le metriche).")

    # denominatori piccoli
    ap.add_argument("--denom-eps", type=float, default=1e-12,
                    help="Se ||GT|| o RMS(GT) < denom_eps -> metriche relative salvate come NaN + flag.")

    ns = ap.parse_args()

    fold = int(ns.fold)
    data_root = _resolve_existing_path(
        ns.data_root,
        label='data_root',
        bases=[THIS_DIR, PIPN_ROOT, PIPN_ROOT.parent],
    )
    out_dir = Path(ns.out_dir) if ns.out_dir else Path("viz") / f"fold{fold}"

    return Args(
        fold=fold,
        data_root=data_root,
        out_dir=out_dir,
        n_obs=int(ns.n_obs),
        obs_nearwall_frac=float(ns.obs_nearwall_frac),
        feature_keys=str(ns.feature_keys),
        no_region_onehot=bool(ns.no_region_onehot),
        no_wall_normals=bool(ns.no_wall_normals),
        with_quiver=bool(ns.with_quiver),
        quiver_step=int(ns.quiver_step),
        scatter=bool(ns.scatter),
        max_scenes=ns.max_scenes,
        scene_cmax_percentile=float(ns.scene_cmax_percentile),
        scene_thr_frac=float(ns.scene_thr_frac),
        thr_eps=float(ns.thr_eps),
        fold_hist_percentile=float(ns.fold_hist_percentile),
        denom_eps=float(ns.denom_eps),
    )


def _infer_scene_once(
    model: PIPN,
    device: torch.device,
    mean: np.ndarray,
    std: np.ndarray,
    scene_dir: Path,
    n_obs: int,
    obs_nearwall_frac: float,
    feature_keys: str,
    no_region_onehot: bool,
    no_wall_normals: bool,
) -> Dict[str, Any]:
    meta, mask, feat_grid, XY, Y, nx, ny = viz_pipn.load_scene(str(scene_dir))

    keys = [k.strip() for k in feature_keys.split(",") if k.strip()]
    O_xy, O_feat, O_y, Q_xy, Q_feat, Q_y, Q_nw, idx_q, iy_q, ix_q = viz_pipn.make_obs_and_dense_query(
        feat_grid, XY, Y, nx, ny,
        n_obs=n_obs,
        obs_nearwall_frac=obs_nearwall_frac,
        feature_keys=keys,
        include_region_onehot=not no_region_onehot,
        include_wall_normals=not no_wall_normals,
    )

    O_xy_t = torch.from_numpy(O_xy).to(device)
    O_feat_t = torch.from_numpy(O_feat).to(device)
    Q_xy_t = torch.from_numpy(Q_xy).to(device)
    Q_feat_t = torch.from_numpy(Q_feat).to(device)

    mean_t = torch.from_numpy(mean).to(device)
    std_t = torch.from_numpy(std).to(device)
    O_y_std = (torch.from_numpy(O_y).to(device) - mean_t) / std_t

    with torch.no_grad():
        out = model(O_xy_t, O_feat_t, O_y_std, Q_xy_t, Q_feat_t)
        pred_std_t = _extract_pred_tensor(out)

    pred_std_np = pred_std_t.detach().cpu().numpy()
    pred_np = viz_pipn.destandardize(pred_std_np, mean, std)  # (Nq,4) phys
    gt_np = Q_y  # phys

    pred_grid = viz_pipn.scatter_to_grid(pred_np, iy_q, ix_q, ny, nx, fill=np.nan)  # (4,ny,nx)
    gt_grid = viz_pipn.scatter_to_grid(gt_np, iy_q, ix_q, ny, nx, fill=np.nan)      # (4,ny,nx)

    return dict(
        meta=meta,
        mask=mask,
        nx=int(nx),
        ny=int(ny),
        Q_xy=Q_xy,
        pred_np=pred_np,
        gt_np=gt_np,
        pred_grid=pred_grid,
        gt_grid=gt_grid,
    )


def _save_visuals_partA(
    outdir: Path,
    pred_grid: np.ndarray,
    gt_grid: np.ndarray,
    mask: np.ndarray,
    nx: int,
    ny: int,
    with_quiver: bool,
    quiver_step: int,
    scatter: bool,
    Q_xy: np.ndarray,
    pred_np: np.ndarray,
    gt_np: np.ndarray,
) -> None:
    names = ["Ux", "Uy", "p", "C"]
    _safe_makedirs(outdir)

    buildings = (mask.astype(int) == 1)

    for i, name in enumerate(names):
        vmin = np.nanpercentile(gt_grid[i], 1)
        vmax = np.nanpercentile(gt_grid[i], 99)

        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        im0 = viz_pipn._imshow(axs[0], gt_grid[i], f"GT {name}", vmin=vmin, vmax=vmax)
        im1 = viz_pipn._imshow(axs[1], pred_grid[i], f"Pred {name}", vmin=vmin, vmax=vmax)
        err = pred_grid[i] - gt_grid[i]
        im2 = viz_pipn._imshow(axs[2], err, f"Error {name}", cmap="coolwarm")

        viz_pipn.overlay_mask(axs[0], buildings, alpha=0.35)
        viz_pipn.overlay_mask(axs[1], buildings, alpha=0.35)
        viz_pipn.overlay_mask(axs[2], buildings, alpha=0.35)

        if with_quiver and name in ("Ux", "Uy"):
            viz_pipn.maybe_quiver(axs[1], pred_grid[0], pred_grid[1], step=quiver_step)

        fig.colorbar(im0, ax=axs[0])
        fig.colorbar(im1, ax=axs[1])
        fig.colorbar(im2, ax=axs[2])
        viz_pipn.save_figure(fig, str(outdir / f"{name}.png"))

    Ux_pred = pred_grid[0]
    Uy_pred = pred_grid[1]
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)
    div = viz_pipn.divergence_on_grid(Ux_pred, Uy_pred, dx=dx, dy=dy)

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    im = viz_pipn._imshow(ax, div, "div(U) (pred)", cmap="coolwarm")
    viz_pipn.overlay_mask(ax, buildings, alpha=0.35)
    fig.colorbar(im, ax=ax)
    viz_pipn.save_figure(fig, str(outdir / "divergence.png"))

    if scatter:
        xy_Q = Q_xy
        pred_on_Q = pred_np
        gt_on_Q = gt_np
        err_on_Q = pred_on_Q - gt_on_Q

        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        axs = axs.ravel()
        for i, name in enumerate(names):
            sc = axs[i].scatter(xy_Q[:, 0], xy_Q[:, 1], c=pred_on_Q[:, i], s=8, cmap="viridis")
            axs[i].set_title(f"Scatter Pred {name}")
            axs[i].set_xlabel("x")
            axs[i].set_ylabel("y")
            axs[i].set_xlim(0, 1)
            axs[i].set_ylim(0, 1)
            fig.colorbar(sc, ax=axs[i])
        viz_pipn.save_figure(fig, str(outdir / "scatter_pred.png"))

        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        axs = axs.ravel()
        for i, name in enumerate(names):
            sc = axs[i].scatter(xy_Q[:, 0], xy_Q[:, 1], c=err_on_Q[:, i], s=8, cmap="coolwarm")
            axs[i].set_title(f"Scatter Error {name}")
            axs[i].set_xlabel("x")
            axs[i].set_ylabel("y")
            axs[i].set_xlim(0, 1)
            axs[i].set_ylim(0, 1)
            fig.colorbar(sc, ax=axs[i])
        viz_pipn.save_figure(fig, str(outdir / "scatter_error.png"))


def main() -> None:
    args = _parse_args()
    _safe_makedirs(args.out_dir)

    split_file = _find_split_file(args.data_root, args.fold, split_name="test")
    scenes = _read_scene_list(split_file, args.data_root)
    if args.max_scenes is not None:
        scenes = scenes[: int(args.max_scenes)]

    ckpt = _find_checkpoint_for_fold(args.fold)
    stats_path = _find_stats_for_fold(args.fold)

    mean, std = viz_pipn.load_stats(str(stats_path))
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    feat_dim = 15  # come nel tuo setup
    model, device, meta_params, ckpt_meta = _load_model_from_ckpt(ckpt, feat_dim=feat_dim)

    print(f"[run] Fold {args.fold} | scene_test={len(scenes)}")
    print(f"[run] data_root  = {args.data_root}")
    print(f"[run] out_dir    = {args.out_dir}")
    print(f"[run] checkpoint = {ckpt}")
    print(f"[run] stats      = {stats_path}")
    print(f"[run] feat_dim   = {feat_dim}")
    print(f"[run] model params: {meta_params}")
    print(f"[run] device: {device}")
    print(
        f"[plume] thr_scene = max(P{args.scene_cmax_percentile:.0f}(C_GT_scena)*{args.scene_thr_frac:g}, eps), "
        f"eps={args.thr_eps:.2e}"
    )
    print(f"[metrics] denom_eps = {args.denom_eps:.2e} (per metriche relative)")

    # ------------------------------------------------------------
    # Istogramma fold-level di riferimento
    c_all_chunks: List[np.ndarray] = []
    for scene_dir in scenes:
        try:
            _, _, _, _, Y, _, _ = viz_pipn.load_scene(str(scene_dir))
        except Exception:
            continue
        c_all_chunks.append(np.asarray(Y[:, 3], dtype=np.float64))

    if c_all_chunks:
        C_all = np.concatenate(c_all_chunks, axis=0)
        thr_ref = _percentile(C_all, args.fold_hist_percentile)
        _plot_histogram(
            C_all,
            thr_ref,
            title=f"Fold {args.fold} - C histogram (GT) - reference p{args.fold_hist_percentile:.0f}",
            out_png=args.out_dir / f"C_histogram_fold{args.fold}.png",
            bins=200,
        )

    # ------------------------------------------------------------
    field_names = ["Ux", "Uy", "p", "C"]
    field_idx = {"Ux": 0, "Uy": 1, "p": 2, "C": 3}

    # accum micro (tutti i punti di tutte le scene)
    acc_micro: Dict[str, Dict[str, float]] = {
        k: {"n": 0.0, "sum_abs": 0.0, "sum_sq": 0.0, "sum_gt_sq": 0.0} for k in field_names
    }

    # macro lists (per-scena)
    macro_lists: Dict[str, Dict[str, List[Optional[float]]]] = {
        k: {"mae": [], "rmse": [], "rel_l2": [], "nrmse_rms_gt": []} for k in field_names
    }

    # plume confusions micro
    tot_tp = tot_fp = tot_fn = tot_tn = 0

    # distribution metrics
    sww_list: List[float] = []
    js_list: List[float] = []

    per_scene_rows_for_csv: List[Dict[str, Any]] = []
    per_scene_out: List[Dict[str, Any]] = []

    for idx, scene_dir in enumerate(scenes, 1):
        scene_id = scene_dir.name
        out_scene = args.out_dir / f"viz_test_scene_{scene_id[-4:]}"
        _safe_makedirs(out_scene)

        try:
            pack = _infer_scene_once(
                model=model,
                device=device,
                mean=mean,
                std=std,
                scene_dir=scene_dir,
                n_obs=args.n_obs,
                obs_nearwall_frac=args.obs_nearwall_frac,
                feature_keys=args.feature_keys,
                no_region_onehot=args.no_region_onehot,
                no_wall_normals=args.no_wall_normals,
            )
        except Exception as e:
            print(f"[{idx:3d}/{len(scenes)}] {scene_id}: ERRORE infer/pack: {e}")
            continue

        # Visuals A
        try:
            _save_visuals_partA(
                outdir=out_scene,
                pred_grid=pack["pred_grid"],
                gt_grid=pack["gt_grid"],
                mask=pack["mask"],
                nx=pack["nx"],
                ny=pack["ny"],
                with_quiver=args.with_quiver,
                quiver_step=args.quiver_step,
                scatter=args.scatter,
                Q_xy=pack["Q_xy"],
                pred_np=pack["pred_np"],
                gt_np=pack["gt_np"],
            )
        except Exception as e:
            print(f"[{idx:3d}/{len(scenes)}] {scene_id}: WARN salvataggio visuals A fallito: {e}")

        # ------------------------------------------------------------
        # Metriche campi (su punti Q: gt_np/pred_np)
        scene_fields: Dict[str, Any] = {}
        for name in field_names:
            i = field_idx[name]
            m = _compute_field_metrics(pack["gt_np"][:, i], pack["pred_np"][:, i], denom_eps=args.denom_eps)
            scene_fields[name] = m

            _accum_add(acc_micro[name], pack["gt_np"][:, i], pack["pred_np"][:, i])

            macro_lists[name]["mae"].append(m.get("mae"))
            macro_lists[name]["rmse"].append(m.get("rmse"))
            macro_lists[name]["rel_l2"].append(m.get("rel_l2"))
            macro_lists[name]["nrmse_rms_gt"].append(m.get("nrmse_rms_gt"))

        # ------------------------------------------------------------
        # Plume metrics (su griglia campo C) con soglia PER-SCENA
        C_gt_grid = pack["gt_grid"][3]  # (ny,nx)
        C_pr_grid = pack["pred_grid"][3]

        valid = np.isfinite(C_gt_grid) & np.isfinite(C_pr_grid)
        C_valid = C_gt_grid[valid]

        Cmax_rob = _percentile(C_valid, args.scene_cmax_percentile)
        if not np.isfinite(Cmax_rob):
            print(f"[{idx:3d}/{len(scenes)}] {scene_id}: WARN nessun valore C valido per soglia scena")
            continue

        thr_scene = max(Cmax_rob * args.scene_thr_frac, args.thr_eps)

        gt_mask = (C_gt_grid >= thr_scene) & valid
        pr_mask = (C_pr_grid >= thr_scene) & valid

        tp, fp, fn, tn = _confusion_counts(gt_mask, pr_mask)
        f1 = _f1(tp, fp, fn)
        prec = _precision(tp, fp)
        rec = _recall(tp, fn)

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_tn += tn

        # metriche C nella plume (su celle GT plume)
        plume_vals_gt = C_gt_grid[gt_mask]
        plume_vals_pr = C_pr_grid[gt_mask]
        c_plume_metrics = _compute_field_metrics(plume_vals_gt, plume_vals_pr, denom_eps=args.denom_eps)
        # rinomina chiavi per chiarezza
        c_plume_out = {
            "n": c_plume_metrics.get("n", 0),
            "mae_in_plume": c_plume_metrics.get("mae"),
            "rel_l2_in_plume": c_plume_metrics.get("rel_l2"),
            "denoms": c_plume_metrics.get("denoms"),
            "flags": c_plume_metrics.get("flags"),
        }

        # ------------------------------------------------------------
        # SWw + JS (scene-level) su campo C
        ny = int(pack["ny"])
        h_y = 1.0 / (ny - 1) if ny > 1 else 1.0

        P = np.nan_to_num(C_gt_grid, nan=0.0, posinf=0.0, neginf=0.0)
        Q = np.nan_to_num(C_pr_grid, nan=0.0, posinf=0.0, neginf=0.0)
        P = np.clip(P, 0.0, None)
        Q = np.clip(Q, 0.0, None)

        P = P * valid
        Q = Q * valid

        SWw = float(sliced_wasserstein_vertical_weighted(P.T, Q.T, h=h_y, weight_mode="sym_avg"))
        sww_list.append(SWw)

        P_flat = P.reshape(-1)
        Q_flat = Q.reshape(-1)
        SP = float(P_flat.sum())
        SQ = float(Q_flat.sum())
        eps_mass = 1e-12
        if SP < eps_mass and SQ < eps_mass:
            JS = 0.0
        elif SP < eps_mass or SQ < eps_mass:
            JS = 1.0
        else:
            JS = js_distance(P_flat, Q_flat, base=2)
        js_list.append(float(JS))

        tp_mask = gt_mask & pr_mask
        fp_mask = (~gt_mask) & pr_mask
        fn_mask = gt_mask & (~pr_mask)

        _plot_confusion_overlay(
            gt_mask=gt_mask,
            tp_mask=tp_mask,
            fp_mask=fp_mask,
            fn_mask=fn_mask,
            thr=thr_scene,
            title=f"{scene_id} - plume overlay",
            out_png=out_scene / "plume_overlay.png",
        )

        _plot_histogram(
            C_valid,
            thr_scene,
            title=f"{scene_id} - C histogram (GT) - thr_scene",
            out_png=out_scene / "C_histogram.png",
            bins=120,
        )

        # CSV (storico): plume + dist
        per_scene_rows_for_csv.append(
            dict(
                scene=scene_id,
                Cmax_rob=float(Cmax_rob),
                thr_scene=float(thr_scene),
                TP=tp, FP=fp, FN=fn, TN=tn,
                F1=f1, P=prec, R=rec,
                SWw=SWw,
                JS=float(JS),
            )
        )

        # JSON per scena (esteso)
        per_scene_out.append(
            {
                "scene": scene_id,
                "fields": scene_fields,
                "plume": {
                    "Cmax_rob": float(Cmax_rob),
                    "thr_scene": float(thr_scene),
                    "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "C_metrics_in_plume": c_plume_out,
                },
                "distribution": {"SWw": SWw, "JS": float(JS)},
            }
        )

        print(
            f"[{idx:3d}/{len(scenes)}] {scene_id} | "
            f"F1={f1:.4f} P={prec:.4f} R={rec:.4f} | "
            f"thr={thr_scene:.4e} | SWw={SWw:.6e} JS={JS:.6f}"
        )

    # ------------------------------------------------------------
    # Summary
    plume_micro = {
        "TP": int(tot_tp),
        "FP": int(tot_fp),
        "FN": int(tot_fn),
        "TN": int(tot_tn),
        "precision": _precision(tot_tp, tot_fp),
        "recall": _recall(tot_tp, tot_fn),
        "f1": _f1(tot_tp, tot_fp, tot_fn),
    }

    fields_micro = {k: _accum_finalize(acc_micro[k], denom_eps=args.denom_eps) for k in field_names}

    fields_macro: Dict[str, Any] = {}
    for k in field_names:
        fields_macro[k] = {
            "mae": _macro_mean(macro_lists[k]["mae"]),
            "rmse": _macro_mean(macro_lists[k]["rmse"]),
            "rel_l2": _macro_mean(macro_lists[k]["rel_l2"]),
            "nrmse_rms_gt": _macro_mean(macro_lists[k]["nrmse_rms_gt"]),
        }

    summary = {
        "plume_micro": plume_micro,
        "distribution": {
            "SWw_mean": float(np.mean(sww_list)) if sww_list else float("nan"),
            "JS_mean": float(np.mean(js_list)) if js_list else float("nan"),
        },
        "fields_micro": fields_micro,
        "fields_macro": fields_macro,
    }

    metrics_out = {
        "meta": {
            "fold": args.fold,
            "data_root": str(args.data_root),
            "split_file": str(split_file),
            "checkpoint": str(ckpt),
            "stats": str(stats_path),
            "feat_dim": feat_dim,
            "model_params": meta_params,
            "checkpoint_meta": ckpt_meta,
            "device": str(device),
        },
        "config": {
            "n_obs": args.n_obs,
            "obs_nearwall_frac": args.obs_nearwall_frac,
            "feature_keys": args.feature_keys,
            "no_region_onehot": args.no_region_onehot,
            "no_wall_normals": args.no_wall_normals,
            "with_quiver": args.with_quiver,
            "quiver_step": args.quiver_step,
            "scatter": args.scatter,
            "max_scenes": args.max_scenes,
            "scene_cmax_percentile": args.scene_cmax_percentile,
            "scene_thr_frac": args.scene_thr_frac,
            "thr_eps": args.thr_eps,
            "fold_hist_percentile": args.fold_hist_percentile,
            "denom_eps": args.denom_eps,
        },
        "summary": summary,
        "per_scene": per_scene_out,
    }

    # ------------------------------------------------------------
    out_json = args.out_dir / f"metrics_fold{args.fold}.json"
    out_csv = args.out_dir / f"C_metrics_fold{args.fold}.csv"

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        if per_scene_rows_for_csv:
            w = csv.DictWriter(f, fieldnames=list(per_scene_rows_for_csv[0].keys()))
            w.writeheader()
            for r in per_scene_rows_for_csv:
                w.writerow(r)
        else:
            f.write("scene\n")

    print(
        f"[summary] plume_micro: F1={plume_micro['f1']:.4f} "
        f"P={plume_micro['precision']:.4f} R={plume_micro['recall']:.4f} | "
        f"SWw_mean={summary['distribution']['SWw_mean']:.6e} JS_mean={summary['distribution']['JS_mean']:.6f}"
    )
    print(f"[out] JSON: {out_json}")
    print(f"[out] CSV : {out_csv}")
    print("\n[run] COMPLETATO ✔")


if __name__ == "__main__":
    main()
