#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocessing per dataset CFD (LBM) — versione “Opzione A”

COSA FA (pipeline):
  1) Scansiona la cartella sorgente (es. Dati_1_20251006) e trova tutte le simulazioni
     in sottocartelle tipo: Dataset_*_n200/Simulazione_<preset>_0001 ...
  2) Per ogni simulazione:
      - carica mask.npy, meta.json (+ boundary.csv se presente)
      - costruisce la mappa booleana ok[y,x] (punti leciti per O/Q)
      - calcola mappe 2D delle feature geometriche su TUTTO il dominio:
          * dist_wall, dist_inlet, dist_outlet, dist_top, dist_bottom
          * dx_src, dy_src, dist_src
          * region_near (id del bordo più vicino)
          * normal_wall_x, normal_wall_y (DI DEFAULT attive)
      - aggiorna internal.csv (e boundary.csv se presente) AGGIUNGENDO la colonna "ok"
        (senza mai toccare i file sorgente)
      - salva nella struttura piatta di output:
           Dati_1_preprocessed/Simulazione_0001/... con:
             internal.csv (+ok), boundary.csv (+ok, se esiste),
             mask.npy, mask.png, meta.json, sanity.json (copiati),
             features.npz (mappe 2D) compresso
  3) In root della cartella di output scrive:
      - preprocessing_params.json (parametri usati)
      - mapping.json (mappa origine → Simulazione_XXXX)

PARAMETRI CONFIGURABILI (CLI):
  --in            Percorso cartella sorgente (es. Dati_1_20251006) [OBBLIGATORIO]
  --out           Percorso cartella destinazione (es. Dati_1_preprocessed) [OBBLIGATORIO]
  --left-frac     Frazione di NX da escludere a sinistra (default 0.05)
  --topbot-frac   Frazione di NY da escludere in alto e in basso (default 0.03)
  --wall-dmin     Distanza minima dai muri in celle (0 per disabilitare; default 2)
  --src-margin    Margine extra (in celle) oltre al raggio della sorgente (default 4)
  --dtype         Tipo numerico per le feature map: float16 o float32 (default float16)
  --no-normals    Disabilita il calcolo delle normali ai muri (di default SONO calcolate)
  --bilinear      (opzionale) Usa interpolazione bilineare quando serve convertire (x,y)→feature;
                  per la colonna "ok" si usa comunque nearest-cell (robustezza)
  --verbose       Log un po’ più verboso

COMANDO TIPICO:
  python preprocessing.py --in Dati_1_20251006 --out Dati_1_preprocessed--left-frac 0.05 --topbot-frac 0.03 --wall-dmin 2 --src-margin 4 --dtype float16
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt as edt
from tqdm import tqdm


# ------------------------- Utility: CSV robusti (single/multi index) ------------------------- #
def read_csv_smart(path: Path):
    """Legge CSV con header a 1 o 2 righe. Ritorna (df, header_type)."""
    try:
        df = pd.read_csv(path, header=[0, 1])
        if isinstance(df.columns, pd.MultiIndex):
            # Heuristica: deve esistere un secondo livello 'x' e 'y'
            if any(c[1].lower() == "x" for c in df.columns) and any(c[1].lower() == "y" for c in df.columns):
                return df, "multi"
    except Exception:
        pass
    # fallback: header singolo
    df = pd.read_csv(path)
    return df, "single"


def get_xy_columns(df, header_type):
    """Restituisce le colonne x,y (nomi o tuple) e il 'top-level' per inserire (ok) in multi-index."""
    if header_type == "multi":
        x_col = next(c for c in df.columns if c[1].lower() == "x")
        y_col = next(c for c in df.columns if c[1].lower() == "y")
        top_level = x_col[0]
        return x_col, y_col, top_level
    else:
        cols = {c.lower(): c for c in df.columns}
        # priorità a 'x','y'
        x_col = cols.get("x", None)
        y_col = cols.get("y", None)
        if x_col is None:
            x_col = next(c for c in df.columns if c.lower().endswith("x"))
        if y_col is None:
            y_col = next(c for c in df.columns if c.lower().endswith("y"))
        return x_col, y_col, None


def get_region_column(df, header_type):
    """Prova a ricavare la colonna 'region' (stringa). Ritorna None se non trovata."""
    if header_type == "multi":
        # prova ('B','region') o simili
        for c in df.columns:
            if c[1].lower() == "region":
                return c
        return None
    else:
        for c in df.columns:
            if str(c).lower() == "region":
                return c
        return None


def add_ok_column(df, ok_vals, header_type, top_level=None):
    """Aggiunge colonna 'ok' (bool) a df, preservando lo stile dell'header."""
    if header_type == "multi":
        new_cols = list(df.columns)
        new_cols.append((top_level, "ok"))
        df2 = df.copy()
        df2[(top_level, "ok")] = ok_vals
        df2.columns = pd.MultiIndex.from_tuples(new_cols)
        return df2
    else:
        df2 = df.copy()
        df2["ok"] = ok_vals
        return df2


# ---------------------------- Feature helpers / distanze / normali --------------------------- #
def build_ok_mask(mask, nx, ny, meta, left_frac, topbot_frac, wall_dmin, src_margin):
    """
    Crea la mappa booleana ok[ny,nx] seguendo le regole concordate.
    - muro: mask==1
    - sponge outlet: ultime colonne (sponge_w = min(12, max(2, NX//8)))
    - fascia sinistra: left_frac
    - top/bottom: topbot_frac
    - buffer sorgente: r <= radius + src_margin (in celle)
    - buffer muri (opz.): dist_wall < wall_dmin
    """
    barrier = (mask == 1)
    ok = ~barrier
    source_mask = (mask == 2)
    ok[source_mask] = False

    sponge_w_meta = (
        int(meta.get("sponge", {}).get("width", 0))
        if isinstance(meta.get("sponge", {}), dict) else 0
    )
    if sponge_w_meta and sponge_w_meta > 0:
        sponge_w = sponge_w_meta
    else:
        sponge_w = min(12, max(2, nx // 8))  # fallback per dataset vecchi

    j0 = nx - sponge_w
    ok[:, j0:] = False

    xb = max(1, int(round(left_frac * nx)))
    ok[:, :xb] = False

    yb = max(1, int(round(topbot_frac * ny)))
    ok[:yb, :] = False
    ok[ny - yb:, :] = False

    # sorgente
    sx_norm = meta.get("source", {}).get("x", None)
    sy_norm = meta.get("source", {}).get("y", None)
    r_src = meta.get("source", {}).get("radius", 0)

    if sx_norm is not None and sy_norm is not None:
        sx = int(round(sx_norm * (nx - 1)))
        sy = int(round(sy_norm * (ny - 1)))
        if 0 < r_src <= 1:
            r_cells = int(round(r_src * min(nx, ny)))
        else:
            r_cells = int(round(r_src))
        R = r_cells + int(src_margin)
        yy, xx = np.mgrid[0:ny, 0:nx]
        src_disk = (xx - sx) ** 2 + (yy - sy) ** 2 <= R ** 2
        ok[src_disk] = False

    if wall_dmin and wall_dmin > 0:
        dist_wall = edt(~barrier).astype(np.float32)
        ok[dist_wall < wall_dmin] = False

    return ok

def build_ok_mask_bc(mask, nx, ny, meta, src_margin):
    """Maschera 'larga' per loss fisiche: include bordi/sponge, esclude solo solidi e sorgente (+ margine)."""
    barrier = (mask == 1)
    ok_bc = ~barrier

    # escludi sorgente (mask==2) + disco con margine (se meta ha x,y,radius)
    source_mask = (mask == 2)
    ok_bc[source_mask] = False

    sx_norm = meta.get("source", {}).get("x", None)
    sy_norm = meta.get("source", {}).get("y", None)
    r_src = meta.get("source", {}).get("radius", 0)

    if sx_norm is not None and sy_norm is not None:
        sx = int(round(sx_norm * (nx - 1)))
        sy = int(round(sy_norm * (ny - 1)))
        if 0 < r_src <= 1:
            r_cells = int(round(r_src * min(nx, ny)))
        else:
            r_cells = int(round(r_src))
        R = r_cells + int(src_margin)
        yy, xx = np.mgrid[0:ny, 0:nx]
        src_disk = (xx - sx) ** 2 + (yy - sy) ** 2 <= R ** 2
        ok_bc[src_disk] = False

    return ok_bc


def compute_feature_maps(mask, nx, ny, meta, boundary_df=None, boundary_ht=None,
                         compute_normals=True, dtype=np.float16, verbose=False):
    """
    Calcola le mappe 2D delle feature:
      ok (placeholder: verrà passato dal chiamante e risalvato qui),
      dist_wall, dist_inlet, dist_outlet, dist_top, dist_bottom,
      dx_src, dy_src, dist_src,
      region_near,
      (opz) normal_wall_x, normal_wall_y.

    Nota distanze-EDT: edt(X) calcola la distanza dal più vicino ZERO.
      Per ottenere distanza da un set S, passiamo ~S (True dove NON è S) così i pixel di S sono zero.
    """
    barrier = (mask == 1)
    # --- distanze
    dist_wall = edt(~barrier).astype(np.float32)  # in celle

    # Costruisci maschere per bordi
    inlet_mask = np.zeros_like(barrier, dtype=bool)
    outlet_mask = np.zeros_like(barrier, dtype=bool)
    top_mask = np.zeros_like(barrier, dtype=bool)
    bottom_mask = np.zeros_like(barrier, dtype=bool)

    # Se boundary.csv esiste e ha 'region', rasterizza punti (nearest cell)
    if boundary_df is not None:
        xcol, ycol, _ = get_xy_columns(boundary_df, boundary_ht)
        regcol = get_region_column(boundary_df, boundary_ht)
        if regcol is not None:
            bx = np.clip(np.round(boundary_df[xcol].to_numpy() * (nx - 1)).astype(int), 0, nx - 1)
            by = np.clip(np.round(boundary_df[ycol].to_numpy() * (ny - 1)).astype(int), 0, ny - 1)
            regions = boundary_df[regcol].astype(str).str.lower().to_numpy()

            for xi, yi, r in zip(bx, by, regions):
                if r == "inlet":
                    inlet_mask[yi, xi] = True
                elif r == "outlet":
                    outlet_mask[yi, xi] = True
                elif r == "top":
                    top_mask[yi, xi] = True
                elif r == "bottom":
                    bottom_mask[yi, xi] = True

    # Fallback se non ci sono region in boundary:
    if not inlet_mask.any():
        inlet_mask[:, 0] = True
    if not outlet_mask.any():
        outlet_mask[:, -1] = True
    if not top_mask.any():
        top_mask[0, :] = True
    if not bottom_mask.any():
        bottom_mask[-1, :] = True

    dist_inlet = edt(~inlet_mask).astype(np.float32)
    dist_outlet = edt(~outlet_mask).astype(np.float32)
    dist_top = edt(~top_mask).astype(np.float32)
    dist_bottom = edt(~bottom_mask).astype(np.float32)

    # --- sorgente (in celle)
    yy, xx = np.mgrid[0:ny, 0:nx]
    sx_norm = meta.get("source", {}).get("x", None)
    sy_norm = meta.get("source", {}).get("y", None)
    if sx_norm is None or sy_norm is None:
        # fallback neutro
        sx = xx * 0
        sy = yy * 0
    else:
        sx = sx_norm * (nx - 1)
        sy = sy_norm * (ny - 1)
    dx_src = (xx - sx).astype(np.float32)
    dy_src = (yy - sy).astype(np.float32)
    dist_src = np.sqrt(dx_src ** 2 + dy_src ** 2).astype(np.float32)

    # --- region_near = argmin tra [dist_wall, dist_inlet, dist_outlet, dist_top, dist_bottom]
    # id: 1=wall, 2=inlet, 3=outlet, 4=top, 5=bottom (0=none mai usato qui)
    stack = np.stack([dist_wall, dist_inlet, dist_outlet, dist_top, dist_bottom], axis=0)  # [5, ny, nx]
    winner = np.argmin(stack, axis=0).astype(np.uint8)  # 0..4
    region_near = (winner + 1).astype(np.uint8)

    # --- normali ai muri (dal gradiente della dist_wall)
    features = {
        "dist_wall": dist_wall,
        "dist_inlet": dist_inlet,
        "dist_outlet": dist_outlet,
        "dist_top": dist_top,
        "dist_bottom": dist_bottom,
        "dx_src": dx_src,
        "dy_src": dy_src,
        "dist_src": dist_src,
        "region_near": region_near,
    }

    if compute_normals:
        gx, gy = np.gradient(dist_wall)  # float64; è ok
        n = np.sqrt(gx ** 2 + gy ** 2) + 1e-8
        nx_wall = (gx / n).astype(np.float32)
        ny_wall = (gy / n).astype(np.float32)
        # (opzionale) azzera nei solidi
        nx_wall[barrier] = 0.0
        ny_wall[barrier] = 0.0
        features["normal_wall_x"] = nx_wall
        features["normal_wall_y"] = ny_wall

    # cast a dtype richiesto
    casted = {}
    for k, v in features.items():
        if v.dtype.kind in ("f", "c"):
            casted[k] = v.astype(dtype, copy=False)
        else:
            casted[k] = v  # bool, uint8 rimangono così
    return casted


def save_features_npz(path: Path, ok_mask: np.ndarray, features: dict, ok_bc_mask: np.ndarray = None):
    """Salva features + ok (supervision) e opzionalmente ok_bc (fisica) in un unico .npz compresso."""
    payload = {"ok": ok_mask.astype(np.bool_)}
    if ok_bc_mask is not None:
        payload["ok_bc"] = ok_bc_mask.astype(np.bool_)
    payload.update(features)
    np.savez_compressed(path, **payload)


# ----------------------------- Mapping (x,y)∈[0,1] → indici (xi,yi) ------------------------- #
def detect_y_flip_from_boundary(boundary_df, boundary_ht):
    """
    Cerca di capire se le coordinate 'y' del CSV crescono verso l'alto o verso il basso
    confrontando la media di y per region=top e region=bottom.
    Ritorna:
      - y_flips (True: serve yi = round((1-y)*(NY-1)); False: yi = round(y*(NY-1)))
      - None se impossibile decidere (in quel caso default=False)
    """
    try:
        if boundary_df is None:
            return None
        regcol = get_region_column(boundary_df, boundary_ht)
        if regcol is None:
            return None
        xcol, ycol, _ = get_xy_columns(boundary_df, boundary_ht)
        y_top = boundary_df.loc[boundary_df[regcol].astype(str).str.lower() == "top", ycol]
        y_bottom = boundary_df.loc[boundary_df[regcol].astype(str).str.lower() == "bottom", ycol]
        if len(y_top) == 0 or len(y_bottom) == 0:
            return None
        return float(y_top.mean()) > float(y_bottom.mean())
    except Exception:
        return None


def xy_to_indices(x_norm, y_norm, nx, ny, y_flip=False):
    """Converte (x,y) in [0,1] → (xi,yi) indices; gestisce y_flip se True."""
    xi = np.clip(np.round(x_norm * (nx - 1)).astype(int), 0, nx - 1)
    if y_flip:
        yi = np.clip(np.round((1.0 - y_norm) * (ny - 1)).astype(int), 0, ny - 1)
    else:
        yi = np.clip(np.round(y_norm * (ny - 1)).astype(int), 0, ny - 1)
    return xi, yi


# ------------------------------------ Core: process scena ----------------------------------- #
def process_scene(scene_dir: Path, out_dir: Path, global_idx: int, params):
    """
    Elabora una singola simulazione e la scrive in Dati_1_preprocessed/Simulazione_XXXX.
    """
    internal_csv = scene_dir / "internal.csv"
    boundary_csv = scene_dir / "boundary.csv"
    mask_npy = scene_dir / "mask.npy"
    meta_json = scene_dir / "meta.json"
    sanity_json = scene_dir / "sanity.json"
    mask_png = scene_dir / "mask.png"

    if not internal_csv.exists() or not mask_npy.exists() or not meta_json.exists():
        return {"scene_path": str(scene_dir), "status": "skipped_missing_files"}

    # destinazione
    dest = out_dir / f"Simulazione_{global_idx:04d}"
    dest.mkdir(parents=True, exist_ok=True)

    # carica core
    mask = np.load(mask_npy)
    ny, nx = mask.shape
    meta = json.loads(meta_json.read_text(encoding="utf-8"))

    # boundary (se esiste)
    boundary_df = None
    boundary_ht = None
    if boundary_csv.exists():
        boundary_df, boundary_ht = read_csv_smart(boundary_csv)

    # mappa ok
    ok_mask = build_ok_mask(
        mask=mask, nx=nx, ny=ny, meta=meta,
        left_frac=params.left_frac,
        topbot_frac=params.topbot_frac,
        wall_dmin=params.wall_dmin,
        src_margin=params.src_margin
    )
    # mappa ok_bc (larga, per loss fisiche/BC)
    ok_bc_mask = build_ok_mask_bc(mask=mask, nx=nx, ny=ny, meta=meta, src_margin=params.src_margin)

    # feature maps
    features = compute_feature_maps(
        mask=mask, nx=nx, ny=ny, meta=meta,
        boundary_df=boundary_df, boundary_ht=boundary_ht,
        compute_normals=(not params.no_normals),
        dtype=np.float16 if params.dtype == "float16" else np.float32,
        verbose=params.verbose
    )
    # salva features.npz (+ ok)
    save_features_npz(dest / "features.npz", ok_mask, features, ok_bc_mask=ok_bc_mask)

    # y flip auto (se deducibile)
    y_flip = detect_y_flip_from_boundary(boundary_df, boundary_ht)
    if y_flip is None:
        y_flip = False  # default sicuro

    # aggiorna internal.csv con colonna 'ok'
    try:
        df_int, ht_int = read_csv_smart(internal_csv)
        xcol_i, ycol_i, top_i = get_xy_columns(df_int, ht_int)
        xi, yi = xy_to_indices(df_int[xcol_i].to_numpy(), df_int[ycol_i].to_numpy(), nx, ny, y_flip=y_flip)
        ok_vals = [bool(ok_mask[y, x]) for x, y in zip(xi, yi)]
        df_int_ok = add_ok_column(df_int, ok_vals, ht_int, top_level=top_i)
        df_int_ok.to_csv(dest / "internal.csv", index=False)
    except Exception as e:
        (dest / "_preprocess_error_internal.txt").write_text(str(e), encoding="utf-8")

    # aggiorna boundary.csv (se esiste)
    if boundary_csv.exists():
        try:
            df_bnd, ht_bnd = read_csv_smart(boundary_csv)
            xcol_b, ycol_b, top_b = get_xy_columns(df_bnd, ht_bnd)
            xb, yb = xy_to_indices(df_bnd[xcol_b].to_numpy(), df_bnd[ycol_b].to_numpy(), nx, ny, y_flip=y_flip)
            ok_vals_b = [bool(ok_mask[y, x]) for x, y in zip(xb, yb)]
            df_bnd_ok = add_ok_column(df_bnd, ok_vals_b, ht_bnd, top_level=top_b)
            df_bnd_ok.to_csv(dest / "boundary.csv", index=False)
        except Exception as e:
            (dest / "_preprocess_error_boundary.txt").write_text(str(e), encoding="utf-8")

    # copia gli altri file (immutati)
    for src in [mask_npy, mask_png, meta_json, sanity_json]:
        if src.exists():
            shutil.copy2(src, dest / src.name)

    return {
        "scene_path": str(scene_dir),
        "dest": str(dest),
        "nx": nx, "ny": ny,
        "status": "ok"
    }


# ---------------------------------- Scansione delle scene ----------------------------------- #
def walk_all_scenes(in_root: Path):
    """Raccoglie tutte le cartelle 'Simulazione_*' sia al primo livello,
    sia dentro cartelle 'Dataset_*_n*'. Fallback: cerca ricorsivamente."""
    scenes = []

    # Caso A: Simulazione_* direttamente sotto in_root
    direct = sorted([p for p in in_root.glob("Simulazione_*") if p.is_dir()])
    scenes.extend(direct)

    # Caso B: Dataset_*_n*/Simulazione_*
    nested = []
    for preset_dir in sorted(in_root.glob("Dataset_*_n*")):  # *n200, n160, ecc.
        nested.extend(sorted([p for p in preset_dir.glob("Simulazione_*") if p.is_dir()]))
    scenes.extend(nested)

    # Fallback C: ricorsivo (ultima spiaggia, evita doppioni)
    if not scenes:
        recursive = [p for p in in_root.rglob("Simulazione_*") if p.is_dir()]
        # de-dup mantenendo ordine
        seen = set()
        uniq = []
        for p in sorted(recursive):
            if p not in seen:
                seen.add(p); uniq.append(p)
        scenes = uniq

    return scenes

# --------------------------------------------- Main ----------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_root", type=str, required=True, help="Cartella sorgente (es. Dati_1_20251006)")
    ap.add_argument("--out", dest="out_root", type=str, required=True, help="Cartella destinazione (es. Dati_1_preprocessed)")
    ap.add_argument("--left-frac", type=float, default=0.05, help="Fascia sinistra esclusa (frazione NX)")
    ap.add_argument("--topbot-frac", type=float, default=0.03, help="Fascia top/bottom esclusa (frazione NY)")
    ap.add_argument("--wall-dmin", type=int, default=2, help="Distanza minima dai muri (celle; 0 per disabilitare)")
    ap.add_argument("--src-margin", type=int, default=4, help="Margine extra oltre al raggio della sorgente (celle)")
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"], help="Tipo numerico per feature map")
    ap.add_argument("--no-normals", action="store_true", help="Disabilita il calcolo delle normali ai muri (default: abilitate)")
    ap.add_argument("--bilinear", action="store_true", help="(placeholder) Interpolazione bilineare per feature (non usata per 'ok')")
    ap.add_argument("--verbose", action="store_true", help="Log verboso")
    args = ap.parse_args()

    in_root = Path(args.in_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # salva parametri per riproducibilità
    params = argparse.Namespace(
        left_frac=args.left_frac,
        topbot_frac=args.topbot_frac,
        wall_dmin=args.wall_dmin,
        src_margin=args.src_margin,
        dtype=args.dtype,
        no_normals=args.no_normals,
        bilinear=args.bilinear,
        verbose=args.verbose,
    )
    (out_root / "preprocessing_params.json").write_text(
        json.dumps({
            "left_frac": args.left_frac,
            "topbot_frac": args.topbot_frac,
            "wall_dmin": args.wall_dmin,
            "src_margin": args.src_margin,
            "dtype": args.dtype,
            "normals": not args.no_normals,
            "bilinear": args.bilinear,
        }, indent=2),
        encoding="utf-8"
    )

    scenes = walk_all_scenes(in_root)
    mapping = []

    print(f"Trovate {len(scenes)} scene in {in_root}")
    for idx, scene_dir in enumerate(tqdm(scenes, desc="Preprocessing"), start=1):
        info = process_scene(scene_dir, out_root, idx, params)
        info["preset_dir"] = str(scene_dir.parent)
        mapping.append(info)

    (out_root / "mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"Fatto. Output in: {out_root}")


if __name__ == "__main__":
    main()
