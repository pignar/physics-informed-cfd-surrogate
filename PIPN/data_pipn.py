# data_pipn.py
# Dataset per PIPN (PointNet-inspired) su domini 2D urbani LBM
# Legge: internal.csv (header a 2 righe), features.npz, meta.json
# Ritorna: batch con Osservazioni (O) e Query (Q), feature geometriche, target standardizzati
#
# Note chiave:
# - Usa 'ok' per O e 'ok_bc' per Q da features.npz per filtrare i punti validi
# - Campionamento 70% bulk / 30% near-wall (region_near==1)
# - Opzione exclude_source per un ulteriore filtro attorno alla sorgente
# - Standardizzazione target (Ux,Uy,p,C) via stats.json (μ,σ) calcolate sul train
#
# Richiede: torch, numpy, pandas

import os
import json
import math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# -------------------------
# Utility: lettura set di statistiche (μ,σ) per target (Ux,Uy,p,C)
# -------------------------
def load_stats(stats_path):
    """
    stats.json atteso con struttura:
    {
        "target_names": ["Ux","Uy","p","C"],
        "mean": [mUx, mUy, mp, mC],
        "std":  [sUx, sUy, sp, sC]
    }
    """
    if stats_path is None or (isinstance(stats_path, str) and not os.path.exists(stats_path)):
        return None
    with open(stats_path, "r") as f:
        stats = json.load(f)
    # sanity
    assert "mean" in stats and "std" in stats, "stats.json manca di mean/std"
    assert len(stats["mean"]) == 4 and len(stats["std"]) == 4, "stats.json deve avere 4 valori per mean/std"
    return {
        "mean": np.array(stats["mean"], dtype=np.float32),
        "std":  np.array(stats["std"],  dtype=np.float32)
    }

# -------------------------
# Utility: one-hot per region_near (1..5 -> wall/inlet/outlet/top/bottom)
# Se 0, produce tutto zero.
# -------------------------
def one_hot_region_near(region_int):
    # region mapping: 1=wall, 2=inlet, 3=outlet, 4=top, 5=bottom
    out = np.zeros((region_int.size, 5), dtype=np.float32)
    mask = (region_int >= 1) & (region_int <= 5)
    idx = region_int[mask].astype(np.int64) - 1
    out[np.where(mask)[0], idx] = 1.0
    return out

# -------------------------
# Utility: converte (x_norm, y_norm) -> indici interi (iy, ix) su griglia (ny,nx)
# -------------------------
def xy_to_indices(xy, nx, ny):
    """
    xy: (N,2) con [x,y] normalizzati in [0,1]
    ritorna: (iy, ix) int
    """
    x = np.clip(xy[:,0], 0.0, 1.0)
    y = np.clip(xy[:,1], 0.0, 1.0)
    ix = np.minimum((x * (nx - 1)).astype(np.int64), nx - 1)
    iy = np.minimum((y * (ny - 1)).astype(np.int64), ny - 1)
    return iy, ix

# -------------------------
# Utility: raccoglie feature geometriche dai grid-features alle coordinate selezionate
# -------------------------
def gather_geom_features(feat_grid_dict, iy, ix, use_keys, include_region_onehot=True):
    feats = []
    for k in use_keys:
        grid = feat_grid_dict[k]  # (ny,nx)
        vals = grid[iy, ix].astype(np.float32).reshape(-1,1)
        feats.append(vals)
    # region_near one-hot
    if include_region_onehot:
        reg = feat_grid_dict["region_near"][iy, ix]  # uint8
        oh = one_hot_region_near(reg.reshape(-1))
        feats.append(oh.astype(np.float32))
    # normali al muro
    if "normal_wall_x" in feat_grid_dict and "normal_wall_y" in feat_grid_dict:
        nxw = feat_grid_dict["normal_wall_x"][iy, ix].astype(np.float32).reshape(-1,1)
        nyw = feat_grid_dict["normal_wall_y"][iy, ix].astype(np.float32).reshape(-1,1)
        feats.append(nxw); feats.append(nyw)
    if len(feats) == 0:
        return np.zeros((iy.size,0), dtype=np.float32)
    return np.concatenate(feats, axis=1).astype(np.float32)

# -------------------------
# Utility: maschere sampling (bulk vs near-wall)
# -------------------------
def make_sampling_masks(ok_mask, region_near_grid, exclude_src_disc=None):
    """
    ok_mask: (ny,nx) bool
    region_near_grid: (ny,nx) uint8 (1=wall,2=inlet,3=outlet,4=top,5=bottom)
    exclude_src_disc: None oppure dict con chiavi { 'cx','cy','r_pix' } in COORD PIXEL
    """
    valid = ok_mask.copy()
    if exclude_src_disc is not None:
        ny, nx = ok_mask.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        r2 = (xx - exclude_src_disc["cx"])**2 + (yy - exclude_src_disc["cy"])**2
        valid &= (r2 > (exclude_src_disc["r_pix"]**2))

    near_wall = (region_near_grid == 1) & valid  # 1=wall
    bulk = valid & (~near_wall)
    return bulk, near_wall

# -------------------------
# Dataset PIPN
# -------------------------
class DatasetPIPN(Dataset):
    """
    Ogni item è una SCENA (batch=1 scena).
    Fornisce:
      - O_xy:   (N_obs, 2)
      - O_feat: (N_obs, F)
      - O_y:    (N_obs, 4)  -> standardizzati
      - Q_xy:   (N_q, 2)
      - Q_feat: (N_q, F)
      - Q_y:    (N_q, 4)    -> standardizzati
      - masks:  dict con 'Q_near_wall' (bool) per loss BC
      - info:   dict con meta utili (nx,ny, scene_path)
    """
    def __init__(
        self,
        scene_dirs,
        n_obs=300,
        n_q=1500,
        obs_nearwall_frac=0.3,   # 30% near-wall
        q_nearwall_frac=0.3,
        stats_path=None,         # stats.json (mean/std per target)
        feature_keys=("dist_wall","dist_inlet","dist_outlet","dist_top","dist_bottom","dx_src","dy_src","dist_src"),
        include_region_onehot=True,
        include_wall_normals=True,  # ignora se assenti
        exclude_source=False,       
        exclude_source_margin=0.0,  # margine extra in pixel (oltre a quello già in preprocessing)
        seed=123
    ):
        super().__init__()
        self.scene_dirs = list(scene_dirs)
        self.n_obs = int(n_obs)
        self.n_q = int(n_q)
        self.obs_nearwall_frac = float(obs_nearwall_frac)
        self.q_nearwall_frac = float(q_nearwall_frac)
        self.rng = np.random.default_rng(seed)

        # feature config
        self.feature_keys = list(feature_keys)
        self.include_region_onehot = bool(include_region_onehot)
        self.include_wall_normals = bool(include_wall_normals)

        # stats (μ,σ) per Ux,Uy,p,C
        self.stats = load_stats(stats_path)

        # esclusione sorgente add-on
        self.exclude_source = bool(exclude_source)
        self.exclude_source_margin = float(exclude_source_margin)

    def __len__(self):
        return len(self.scene_dirs)

    def _standardize(self, arr):
        # arr: (..., 4)
        if self.stats is None:
            return arr  # fallback: no standardization
        mean = self.stats["mean"].reshape(1,4)
        std  = self.stats["std"].reshape(1,4)
        std = np.where(std < 1e-8, 1.0, std)
        return (arr - mean) / std

    def _load_scene(self, scene_dir):
        # --- meta
        with open(os.path.join(scene_dir,"meta.json"), "r") as f:
            meta = json.load(f)
        nx, ny = int(meta["grid"]["nx"]), int(meta["grid"]["ny"])
        sx, sy = float(meta["source"]["x"]), float(meta["source"]["y"])
        srad   = float(meta["source"]["radius"])  # in CELLE
        # --- features grid
        featz = np.load(os.path.join(scene_dir,"features.npz"))
        # garantisco presenza chiavi opzionali
        feat_grid = {k: featz[k] for k in featz.files}
        if "normal_wall_x" not in feat_grid or "normal_wall_y" not in feat_grid:
            # se mancano e sono richieste, genero placeholder zeros
            if self.include_wall_normals:
                feat_grid["normal_wall_x"] = np.zeros((ny,nx), dtype=np.float16)
                feat_grid["normal_wall_y"] = np.zeros((ny,nx), dtype=np.float16)

        # --- internal points (DataFrame con header a 2 righe)
        df = pd.read_csv(os.path.join(scene_dir,"internal.csv"), header=[0,1])

        # colonne utili
        xy = df[("C","x")].to_numpy(dtype=np.float32), df[("C","y")].to_numpy(dtype=np.float32)
        x = xy[0].reshape(-1,1); y = xy[1].reshape(-1,1)
        Ux = df[("U","x")].to_numpy(dtype=np.float32).reshape(-1,1)
        Uy = df[("U","y")].to_numpy(dtype=np.float32).reshape(-1,1)
        p  = df[("p"," ")].to_numpy(dtype=np.float32).reshape(-1,1)
        C  = df[("Conc"," ")].to_numpy(dtype=np.float32).reshape(-1,1)

        XY = np.concatenate([x,y], axis=1)  # (N,2)

        # --- ok mask dalla griglia (autorevole) per SUPERVISIONE (O)
        ok = feat_grid["ok"].astype(bool)  # (ny,nx)

        # --- ok_bc mask per QUERY fisiche (Q): include bordi/sponge (fallback: ok se manca)
        ok_bc = feat_grid["ok_bc"].astype(bool) if "ok_bc" in feat_grid else ok

        # optional: exclude source (add-on)
        excl = None
        if self.exclude_source:
            cx_pix = int(np.clip(sx * (nx-1), 0, nx-1))
            cy_pix = int(np.clip(sy * (ny-1), 0, ny-1))
            excl = {"cx": cx_pix, "cy": cy_pix, "r_pix": srad + self.exclude_source_margin}

        # Per campionare indici su punti "internal.csv", mappo le coordinate interne su pixel (iy,ix)
        iy_all, ix_all = xy_to_indices(XY, nx=nx, ny=ny)   # (N,)

        # costruiamo mask boolean su array dei punti interni
        region_flat = feat_grid["region_near"][iy_all, ix_all]

        # [O] punti validi per SUPERVISIONE (solo ok pulita)
        gmask_flat_valid_O = ok[iy_all, ix_all]
        bulk_mask_O  = gmask_flat_valid_O & (region_flat != 1)
        nwall_mask_O = gmask_flat_valid_O & (region_flat == 1)

        # [Q] punti validi per LOSS FISICA/BC (ok_bc "larga")
        gmask_flat_valid_Q = ok_bc[iy_all, ix_all]
        bulk_mask_Q  = gmask_flat_valid_Q & (region_flat != 1)
        nwall_mask_Q = gmask_flat_valid_Q & (region_flat == 1)

        # apply source exclusion in point space (coerente con griglia)
        if excl is not None:
            dx = ix_all - excl["cx"]
            dy = iy_all - excl["cy"]
            r2 = dx*dx + dy*dy
            valid_extra = r2 > (excl["r_pix"]**2)

            bulk_mask_O  &= valid_extra
            nwall_mask_O &= valid_extra
            bulk_mask_Q  &= valid_extra
            nwall_mask_Q &= valid_extra

        # indici candidati per O (supervisione) e Q (fisica)
        idx_bulk_O = np.where(bulk_mask_O)[0]
        idx_nw_O   = np.where(nwall_mask_O)[0]

        idx_bulk_Q = np.where(bulk_mask_Q)[0]
        idx_nw_Q   = np.where(nwall_mask_Q)[0]

        # safety: se pochi near-wall, prendi tutto il possibile
        n_obs_nw = int(round(self.n_obs * self.obs_nearwall_frac))
        n_obs_bulk = max(self.n_obs - n_obs_nw, 0)

        n_q_nw = int(round(self.n_q * self.q_nearwall_frac))
        n_q_bulk = max(self.n_q - n_q_nw, 0)

        # sample senza ripetizione (se non bastano, fai replacement)
        def sample_indices(candidates, k):
            if candidates.size == 0:
                return np.array([], dtype=np.int64)
            if candidates.size >= k:
                return self.rng.choice(candidates, size=k, replace=False)
            else:
                # replacement per arrivare a k
                extra = self.rng.choice(candidates, size=(k - candidates.size), replace=True)
                return np.concatenate([candidates, extra], axis=0)

        # Observation (O) -> SOLO ok pulita
        idx_obs = np.concatenate([
            sample_indices(idx_nw_O, n_obs_nw),
            sample_indices(idx_bulk_O, n_obs_bulk)
        ], axis=0)

        # Query (Q) -> ok_bc larga (bordi/sponge inclusi)
        idx_q = np.concatenate([
            sample_indices(idx_nw_Q, n_q_nw),
            sample_indices(idx_bulk_Q, n_q_bulk)
        ], axis=0)

        # ordina random
        self.rng.shuffle(idx_obs)
        self.rng.shuffle(idx_q)

        # target fisici
        Y = np.concatenate([Ux,Uy,p,C], axis=1)  # (N,4)

        # costruzione feature geometriche per O e Q
        # NB: uso i grid-features agli indici (iy,ix) corrispondenti ai punti scelti
        iy_obs, ix_obs = iy_all[idx_obs], ix_all[idx_obs]
        iy_q,   ix_q   = iy_all[idx_q],   ix_all[idx_q]

        # quali feature usare (escludo region_near/normali se non richiesti)
        use_keys = list(self.feature_keys)
        # garantisco che le chiavi ci siano (altrimenti errore esplicito)
        for k in use_keys:
            if k not in feat_grid:
                raise KeyError(f"features.npz non contiene la chiave richiesta '{k}'")

        O_feat = gather_geom_features(feat_grid, iy_obs, ix_obs, use_keys,
                                      include_region_onehot=self.include_region_onehot)
        Q_feat = gather_geom_features(feat_grid, iy_q, ix_q, use_keys,
                                      include_region_onehot=self.include_region_onehot)

        # xy
        O_xy = XY[idx_obs, :].astype(np.float32)
        Q_xy = XY[idx_q, :].astype(np.float32)

        # target standardizzati
        O_y_std = self._standardize(Y[idx_obs, :].astype(np.float32))
        Q_y_std = self._standardize(Y[idx_q,   :].astype(np.float32))

        # maschera near-wall sui Q (per BC penalty)
        Q_near_wall = (feat_grid["region_near"][iy_q, ix_q] == 1)

        # region codes: 1=wall, 2=inlet, 3=outlet, 4=top, 5=bottom
        region_grid = feat_grid["region_near"].astype(np.uint8)
        region_q = region_grid[iy_q, ix_q]

        Q_topbottom = (region_q == 4) | (region_q == 5)
        Q_outlet    = (region_q == 3)


        batch = {
            "O_xy":   torch.from_numpy(O_xy),
            "O_feat": torch.from_numpy(O_feat),
            "O_y":    torch.from_numpy(O_y_std),   # standardizzati
            "Q_xy":   torch.from_numpy(Q_xy),
            "Q_feat": torch.from_numpy(Q_feat),
            "Q_y":    torch.from_numpy(Q_y_std),   # standardizzati
            "masks":  {
                "Q_near_wall": torch.from_numpy(Q_near_wall.astype(np.bool_)),
                "Q_topbottom": torch.from_numpy(Q_topbottom.astype(np.bool_)),  # NEW
                "Q_outlet":    torch.from_numpy(Q_outlet.astype(np.bool_))      # NEW
            },

            "info": {
                "nx": nx, "ny": ny,
                "scene_path": scene_dir
            }
        }
        return batch

    def __getitem__(self, idx):
        scene_dir = self.scene_dirs[idx]
        return self._load_scene(scene_dir)
