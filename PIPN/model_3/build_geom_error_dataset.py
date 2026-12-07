#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a single scene-level dataset to *predict model errors* from geometric features.

Usage (run from PIPN_1/model_3):
  python build_geom_error_dataset.py --fold 1 --data_root "..\\..\\Dati_3_20251204_preprocessed"

Inputs:
  - splits/test.txt                                 (list of test scenes)
  - <data_root>/<Simulazione_XXXX>/mask.npy
  - <data_root>/<Simulazione_XXXX>/features.npz     (optional: dist_wall, dist_inlet, dist_outlet, dist_top, dist_bottom)
  - <data_root>/<Simulazione_XXXX>/meta.json        (optional: source position; used only to locate source if present)
  - viz/fold{fold}/metrics_fold{fold}.json          (errors computed by make_all_viz)

Output:
  - Dataset_Error_Evaluation/Features_fold{fold}.csv

Column conventions:
  - IN_*  : input features (geometry-only, scene-level scalars)
  - PRE_  : placeholder for "privileged" features (currently all zeros)
  - ERR_* : target/error metrics to be predicted

HOC vs DOC training (Option A):
  - HOC uses only IN_* columns.
  - DOC uses IN_* + PRE_ columns (PRE_ is currently a placeholder).
"""

import argparse
import json
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from scipy.ndimage import label as cc_label


# -------------------------
# Helpers: IO / parsing
# -------------------------

def read_test_list(path: Path) -> list[str]:
    scenes: list[str] = []
    if not path.exists():
        raise FileNotFoundError(f"test list not found: {path}")
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Accept either "Simulazione_XXXX" or a relative/absolute path containing it
        name = Path(s).name
        scenes.append(name)
    # keep order but drop duplicates
    seen = set()
    out: list[str] = []
    for s in scenes:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def load_metrics(metrics_json: Path) -> dict[str, dict]:
    if not metrics_json.exists():
        raise FileNotFoundError(f"metrics json not found: {metrics_json}")
    obj = json.loads(metrics_json.read_text(encoding="utf-8"))
    per_scene = obj.get("per_scene", [])
    out: dict[str, dict] = {}
    if isinstance(per_scene, list):
        for item in per_scene:
            scene = item.get("scene")
            if scene:
                out[Path(str(scene)).name] = item  # normalize
    elif isinstance(per_scene, dict):
        for k, v in per_scene.items():
            out[Path(str(k)).name] = v
    return out


def load_c_metrics_csv(c_metrics_csv: Path) -> dict[str, dict[str, float]]:
    """Load per-scene C distribution metrics (e.g., Wasserstein, Jensen–Shannon)."""
    if not c_metrics_csv.exists():
        print(f"[WARN] C metrics csv not found: {c_metrics_csv} (Wasserstein/JS will be NaN)")
        return {}

    df = pd.read_csv(c_metrics_csv)
    if df.empty:
        return {}

    # Scene column
    scene_col = 'scene' if 'scene' in df.columns else df.columns[0]

    cols_lower = {c: str(c).lower() for c in df.columns}

    # Wasserstein column detection (your file uses 'SWw')
    w_candidates = []
    for c, cl in cols_lower.items():
        if c == scene_col:
            continue
        if cl in ('sww', 'swwd', 'sww_distance', 'wasserstein', 'wasserstein_distance', 'emd', 'earth_mover', 'wd'):
            w_candidates.insert(0, c)
        elif any(tok in cl for tok in ['wasser', 'sww', 'emd', 'earth', 'mover', 'wd']):
            w_candidates.append(c)
    w_col = w_candidates[0] if w_candidates else None

    # Jensen–Shannon column detection (your file uses 'JS')
    js_candidates = []
    for c, cl in cols_lower.items():
        if c == scene_col:
            continue
        if cl in ('js', 'jensen_shannon', 'jensenshannon', 'jensen-shannon'):
            js_candidates.insert(0, c)
        elif 'jensen' in cl or (cl == 'js') or ('js' in cl):
            js_candidates.append(c)
    js_col = js_candidates[0] if js_candidates else None

    out: dict[str, dict[str, float]] = {}
    for _, r in df.iterrows():
        scene = Path(str(r[scene_col])).name
        out[scene] = {
            'wasserstein': float(r[w_col]) if w_col is not None else float('nan'),
            'jensen_shannon': float(r[js_col]) if js_col is not None else float('nan'),
        }
    return out


def build_scene_dir_map(data_root: Path) -> dict[str, Path]:
    mp: dict[str, Path] = {}
    if not data_root.exists():
        return mp
    for p in data_root.iterdir():
        if p.is_dir():
            mp[p.name] = p
    return mp


def safe_load_mask(scene_dir: Path) -> np.ndarray:
    p = scene_dir / "mask.npy"
    if not p.exists():
        raise FileNotFoundError(f"mask.npy not found in {scene_dir}")
    m = np.load(p)
    if m.ndim != 2:
        raise ValueError(f"mask.npy must be 2D, got {m.shape}")
    return m


def safe_load_features_npz(scene_dir: Path) -> dict[str, np.ndarray]:
    p = scene_dir / "features.npz"
    if not p.exists():
        return {}
    npz = np.load(p)
    return {k: npz[k] for k in npz.files}


def safe_load_meta(scene_dir: Path) -> dict:
    p = scene_dir / "meta.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


# -------------------------
# Geometry feature blocks
# -------------------------

def _perimeter_4n(binary_mask: np.ndarray) -> float:
    """4-neighbor perimeter (grid units) for a binary component.

    NOTE: this uses np.roll (wrap-around). If you want non-periodic borders, replace with a padded implementation.
    """
    m = binary_mask.astype(np.uint8)
    up = np.roll(m, -1, axis=0)
    down = np.roll(m, 1, axis=0)
    left = np.roll(m, -1, axis=1)
    right = np.roll(m, 1, axis=1)
    neigh = up + down + left + right
    per = np.sum((m == 1) * (4 - neigh))
    return float(per)


def _connected_to_inlet(fluid: np.ndarray) -> np.ndarray:
    """Return visited mask of fluid connected to inlet boundary (x=0) via 4-neighbors."""
    H, W = fluid.shape
    q = deque()
    vis = np.zeros_like(fluid, dtype=bool)
    inlet_ys = np.where(fluid[:, 0])[0]
    for y in inlet_ys:
        vis[y, 0] = True
        q.append((y, 0))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and fluid[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return vis


def _shortest_path_len_inlet_to_outlet(fluid: np.ndarray) -> float | None:
    """Shortest 4-neighbor path length from inlet (x=0) to outlet (x=W-1) through fluid."""
    H, W = fluid.shape
    q = deque()
    dist = np.full((H, W), -1, dtype=np.int32)
    inlet_ys = np.where(fluid[:, 0])[0]
    for y in inlet_ys:
        dist[y, 0] = 0
        q.append((y, 0))
    outlet_ys = np.where(fluid[:, W - 1])[0]
    if outlet_ys.size == 0:
        return None
    targets = set((int(y), W - 1) for y in outlet_ys)
    while q:
        y, x = q.popleft()
        if (y, x) in targets:
            return float(dist[y, x])
        d = dist[y, x] + 1
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and fluid[ny, nx] and dist[ny, nx] < 0:
                dist[ny, nx] = d
                q.append((ny, nx))
    return None


def _tile_occupancy_std(solid: np.ndarray, tiles: int = 8) -> float:
    H, W = solid.shape
    th = max(1, H // tiles)
    tw = max(1, W // tiles)
    vals: list[float] = []
    for i in range(tiles):
        for j in range(tiles):
            y0, y1 = i * th, H if i == tiles - 1 else (i + 1) * th
            x0, x1 = j * tw, W if j == tiles - 1 else (j + 1) * tw
            patch = solid[y0:y1, x0:x1]
            if patch.size:
                vals.append(float(np.mean(patch)))
    return float(np.std(vals)) if vals else float("nan")


def _infer_source_xy(mask: np.ndarray, meta: dict) -> tuple[int, int] | None:
    """
    Try to infer source pixel coordinates (x, y).

    Priority:
      1) meta.json common keys (source/src/emitter...) if present
      2) mask == 2 pixels (mean position)
    """
    if isinstance(meta, dict):
        for key in ("source", "src", "emitter", "injection", "plume_source"):
            v = meta.get(key)
            if isinstance(v, dict) and ("x" in v and "y" in v):
                try:
                    return (int(round(float(v["x"]))), int(round(float(v["y"]))))
                except Exception:
                    pass
        for kx, ky in (("src_x", "src_y"), ("x_src", "y_src")):
            if kx in meta and ky in meta:
                try:
                    return (int(round(float(meta[kx]))), int(round(float(meta[ky]))))
                except Exception:
                    pass

    ys, xs = np.where(mask == 2)
    if xs.size > 0:
        return (int(round(float(np.mean(xs)))), int(round(float(np.mean(ys)))))
    return None


def _ray_unique_buildings(lbl_buildings: np.ndarray,
                          sx: int,
                          sy: int,
                          angle_rad: float,
                          step: float = 0.5) -> int:
    """Cast a ray from (sx, sy) with direction angle_rad and count UNIQUE building IDs hit.

    lbl_buildings: 0 = non-building, 1..n = building id (connected components of solid)
    Uses DDA stepping (x += cos, y += sin) and rounds to nearest pixel.
    """
    H, W = lbl_buildings.shape
    cx = float(sx)
    cy = float(sy)
    dx = float(np.cos(angle_rad))
    dy = float(np.sin(angle_rad))

    # If direction is degenerate (shouldn't happen), return 0
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return 0

    hit_ids: set[int] = set()

    # Walk until we exit the domain
    max_steps = int((np.hypot(H, W) / max(step, 1e-6)) + 10)

    for _ in range(max_steps):
        cx += dx * step
        cy += dy * step
        ix = int(round(cx))
        iy = int(round(cy))
        if ix < 0 or ix >= W or iy < 0 or iy >= H:
            break
        bid = int(lbl_buildings[iy, ix])
        if bid > 0:
            hit_ids.add(bid)

    return int(len(hit_ids))


def compute_geom_features(mask: np.ndarray,
                          feats: dict[str, np.ndarray],
                          meta: dict,
                          d0: float = 2.0,
                          bottleneck_frac: float = 0.10,
                          fan_n_rays: int = 5) -> dict[str, float]:
    """
    Compute geometric features A..E, using:
      - solid = mask == 1
      - fluid = ~solid
      - distance statistics computed over fluid cells when applicable

    Fan-ray features (NEW):
      - From the source, cast rays within the wedge that connects source -> top-right and source -> bottom-right corners.
      - Divide that wedge into fan_n_rays rays (including boundaries).
      - Features:
         n_buildings_hit_fan0, n_buildings_hit_fan1, ..., n_buildings_hit_fan{fan_n_rays-1}
         ray_hits_mean, ray_hits_max, ray_hits_std, ray_hits_p90
    """
    if fan_n_rays < 2:
        raise ValueError("fan_n_rays must be >= 2 (need at least the two boundary rays).")

    H, W = mask.shape
    solid = (mask == 1)
    fluid = ~solid
    eps = 1e-12

    out: dict[str, float] = {}

    # A) Occupazione e morfologia globale
    out["solid_fraction"] = float(np.mean(solid))

    structure = np.array([[0, 1, 0],
                          [1, 1, 1],
                          [0, 1, 0]], dtype=np.int8)
    lbl, ncomp = cc_label(solid.astype(np.uint8), structure=structure)
    out["n_buildings"] = float(ncomp)

    areas: list[float] = []
    perims: list[float] = []
    compactness: list[float] = []
    for k in range(1, ncomp + 1):
        comp = (lbl == k)
        a = float(np.sum(comp))
        if a <= 0:
            continue
        p = _perimeter_4n(comp)
        areas.append(a)
        perims.append(p)
        compactness.append((p * p) / (a + eps))

    out["mean_building_area"] = float(np.mean(areas)) if areas else float("nan")
    out["std_building_area"] = float(np.std(areas)) if areas else float("nan")
    out["max_building_area"] = float(np.max(areas)) if areas else float("nan")
    out["total_wall_perimeter"] = float(np.sum(perims)) if perims else 0.0
    out["mean_building_compactness"] = float(np.mean(compactness)) if compactness else float("nan")

    # B) Distribuzione spaziale e anisotropia
    ys, xs = np.where(solid)
    if xs.size > 0:
        out["solid_center_x"] = float(np.mean(xs)) / max(1, (W - 1))
        out["solid_center_y"] = float(np.mean(ys)) / max(1, (H - 1))

        dx = xs - np.mean(xs)
        dy = ys - np.mean(ys)
        Ixx = float(np.sum(dy * dy))
        Iyy = float(np.sum(dx * dx))
        out["solid_moment_ratio"] = float(Ixx / (Iyy + eps))
    else:
        out["solid_center_x"] = float("nan")
        out["solid_center_y"] = float("nan")
        out["solid_moment_ratio"] = float("nan")

    col_frac = np.mean(solid, axis=0)
    row_frac = np.mean(solid, axis=1)
    out["solid_variance_x"] = float(np.var(col_frac))
    out["solid_variance_y"] = float(np.var(row_frac))
    out["tile_occupancy_std"] = _tile_occupancy_std(solid, tiles=8)

    # C) Connettività e bottlenecks del fluido
    vis = _connected_to_inlet(fluid)
    out["fluid_fraction_connected_to_inlet"] = float(np.sum(vis)) / float(np.sum(fluid) + eps)

    lblf, ncf = cc_label(fluid.astype(np.uint8), structure=structure)
    dead = 0
    for k in range(1, ncf + 1):
        comp = (lblf == k)
        touches_inlet = bool(np.any(comp[:, 0]))
        touches_outlet = bool(np.any(comp[:, W - 1]))
        if (not touches_inlet) and (not touches_outlet):
            dead += 1
    out["n_dead_end_fluid_regions"] = float(dead)

    fluid_count_col = np.sum(fluid, axis=0).astype(np.float64)
    out["mean_channel_width_x"] = float(np.mean(fluid_count_col))
    out["min_channel_width_x"] = float(np.min(fluid_count_col)) if fluid_count_col.size else float("nan")

    thresh = max(1.0, float(bottleneck_frac) * float(H))
    out["n_bottlenecks_x"] = float(np.sum(fluid_count_col < thresh))

    sp = _shortest_path_len_inlet_to_outlet(fluid)
    out["tortuosity_proxy"] = float("nan") if sp is None else float(sp / float(max(1, (W - 1))))

    # D) Distanze geometriche
    def _stats(arr: np.ndarray | None, prefix: str):
        if arr is None or arr.size == 0:
            out[f"mean_{prefix}"] = float("nan")
            out[f"std_{prefix}"] = float("nan")
            out[f"p10_{prefix}"] = float("nan")
            out[f"p90_{prefix}"] = float("nan")
            return
        a = arr.astype(np.float64)
        out[f"mean_{prefix}"] = float(np.mean(a))
        out[f"std_{prefix}"] = float(np.std(a))
        out[f"p10_{prefix}"] = float(np.percentile(a, 10))
        out[f"p90_{prefix}"] = float(np.percentile(a, 90))

    dist_wall = feats.get("dist_wall")
    dw = dist_wall[fluid] if dist_wall is not None else None
    _stats(dw, "dist_wall")
    out["fraction_near_wall"] = float(np.mean(dw < d0)) if dw is not None else float("nan")

    dist_inlet = feats.get("dist_inlet")
    out["mean_dist_inlet"] = float(np.mean(dist_inlet[fluid])) if dist_inlet is not None else float("nan")

    dist_outlet = feats.get("dist_outlet")
    out["mean_dist_outlet"] = float(np.mean(dist_outlet[fluid])) if dist_outlet is not None else float("nan")

    dist_top = feats.get("dist_top")
    dist_bottom = feats.get("dist_bottom")
    if dist_top is not None and dist_bottom is not None:
        out["vertical_asymmetry_dist"] = float(np.mean(dist_top[fluid]) - np.mean(dist_bottom[fluid]))
    else:
        out["vertical_asymmetry_dist"] = float("nan")

    # E) Sorgente + FAN rays
    src = _infer_source_xy(mask, meta)
    if src is None:
        out["src_dist_wall"] = float("nan")
        out["src_dist_inlet"] = float("nan")
        out["src_dist_outlet"] = float("nan")

        # Fan features: NaN if source missing
        for i in range(fan_n_rays):
            out[f"n_buildings_hit_fan{i}"] = float("nan")
        out["ray_hits_mean"] = float("nan")
        out["ray_hits_std"] = float("nan")
    else:
        sx, sy = src
        sx = int(np.clip(sx, 0, W - 1))
        sy = int(np.clip(sy, 0, H - 1))
        out["src_dist_wall"] = float(dist_wall[sy, sx]) if dist_wall is not None else float("nan")
        out["src_dist_inlet"] = float(dist_inlet[sy, sx]) if dist_inlet is not None else float("nan")
        out["src_dist_outlet"] = float(dist_outlet[sy, sx]) if dist_outlet is not None else float("nan")

        # Wedge boundaries: source -> top-right and source -> bottom-right
        theta_top = float(np.arctan2(0.0 - float(sy), float((W - 1) - sx)))
        theta_bot = float(np.arctan2(float((H - 1) - sy), float((W - 1) - sx)))

        # Ensure ordering for linspace
        t0 = min(theta_top, theta_bot)
        t1 = max(theta_top, theta_bot)

        angles = np.linspace(t0, t1, fan_n_rays, endpoint=True)

        ray_hits: list[float] = []
        for i, ang in enumerate(angles):
            nhit = _ray_unique_buildings(lbl, sx=sx, sy=sy, angle_rad=float(ang), step=0.5)
            out[f"n_buildings_hit_fan{i}"] = float(nhit)
            ray_hits.append(float(nhit))

        a = np.array(ray_hits, dtype=np.float64)
        out["ray_hits_mean"] = float(np.mean(a))
        out["ray_hits_std"] = float(np.std(a))

    return out


# -------------------------
# Error extraction / ordering
# -------------------------

FIELD_ORDER = ["Ux", "Uy", "p", "C"]
FIELD_METRICS = ["mae", "rmse", "nrmse_rms_gt", "rel_l2"]

def extract_errors(scene_metrics: dict) -> dict[str, float]:
    """
    Extract the subset of error columns requested for ERR_*.

    From metrics_foldX.json (per-scene entry), we expect:
      scene_metrics["fields"][field][metric]
      scene_metrics["plume"]["thr_scene"/"f1"/"precision"/"recall"]
    """
    out: dict[str, float] = {}
    fields = scene_metrics.get("fields", {}) if isinstance(scene_metrics, dict) else {}
    for f in FIELD_ORDER:
        fm = fields.get(f, {}) if isinstance(fields, dict) else {}
        for mk in FIELD_METRICS:
            out[f"{mk}_{f}"] = float(fm.get(mk, np.nan)) if isinstance(fm, dict) else float("nan")

    plume = scene_metrics.get("plume", {}) if isinstance(scene_metrics, dict) else {}
    out["plume_thr_scene"] = float(plume.get("thr_scene", np.nan)) if isinstance(plume, dict) else float("nan")
    out["plume_f1"] = float(plume.get("f1", np.nan)) if isinstance(plume, dict) else float("nan")
    out["plume_precision"] = float(plume.get("precision", np.nan)) if isinstance(plume, dict) else float("nan")
    out["plume_recall"] = float(plume.get("recall", np.nan)) if isinstance(plume, dict) else float("nan")

    return out


# Requested IN feature order (A..E + FAN)
IN_FEATURE_ORDER = [
    # A
    "solid_fraction",
    "n_buildings",
    "mean_building_area",
    "std_building_area",
    "max_building_area",
    "total_wall_perimeter",
    "mean_building_compactness",
    # B
    "solid_center_x",
    "solid_center_y",
    "solid_moment_ratio",
    "solid_variance_x",
    "solid_variance_y",
    "tile_occupancy_std",
    # C
    "fluid_fraction_connected_to_inlet",
    "n_dead_end_fluid_regions",
    "mean_channel_width_x",
    "min_channel_width_x",
    "n_bottlenecks_x",
    "tortuosity_proxy",
    # D
    "mean_dist_wall",
    "std_dist_wall",
    "p10_dist_wall",
    "p90_dist_wall",
    "fraction_near_wall",
    "mean_dist_inlet",
    "mean_dist_outlet",
    "vertical_asymmetry_dist",
    # E
    "src_dist_wall",
    "src_dist_inlet",
    "src_dist_outlet",
    # FAN rays (default fan_n_rays=5 => fan0..fan4)
    "n_buildings_hit_fan0",
    "n_buildings_hit_fan1",
    "n_buildings_hit_fan2",
    "n_buildings_hit_fan3",
    "n_buildings_hit_fan4",
    "ray_hits_mean",
    "ray_hits_std",
]

# Requested ERR column order
ERR_ORDER = (
    [f"{mk}_{f}" for f in FIELD_ORDER for mk in FIELD_METRICS]
    + ["plume_thr_scene", "plume_f1", "plume_precision", "plume_recall", "wasserstein", "jensen_shannon"]
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="Fold number (1..5)")
    ap.add_argument("--data_root", type=str, required=True, help="Path to Dati_3_20251204_preprocessed")
    ap.add_argument("--test_list", type=str, default=None, help="Path to splits/test.txt (optional)")
    ap.add_argument("--d0", type=float, default=2.0, help="Threshold for fraction_near_wall (cells)")
    ap.add_argument("--bottleneck_frac", type=float, default=0.10, help="Bottleneck threshold as fraction of H")
    ap.add_argument("--fan_n_rays", type=int, default=5,
                    help="Number of fan rays in the wedge (>=2). Default=5 (2 boundaries + 3 inner).")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent

    data_root = Path(args.data_root).expanduser().resolve()
    test_list = (Path(args.test_list).expanduser().resolve()
                 if args.test_list else (script_dir / "splits" / "test.txt").resolve())
    metrics_json = script_dir / "viz" / f"fold{args.fold}" / f"metrics_fold{args.fold}.json"
    c_metrics_csv = script_dir / "viz" / f"fold{args.fold}" / f"C_metrics_fold{args.fold}.csv"

    print(f"[INFO] data_root = {data_root}")

    scenes = read_test_list(test_list)
    metrics_map = load_metrics(metrics_json)
    c_metrics_map = load_c_metrics_csv(c_metrics_csv)
    scene_dir_map = build_scene_dir_map(data_root)

    rows: list[dict] = []
    found_dirs = 0
    with_metrics = 0

    # Build per-run stable feature order, extending fan columns if fan_n_rays != 5
    in_feature_order = [k for k in IN_FEATURE_ORDER if not k.startswith("n_buildings_hit_fan")]
    fan_cols = [f"n_buildings_hit_fan{i}" for i in range(args.fan_n_rays)]
    # Insert fan cols before the aggregated stats (same spot as in template)
    # Find position of ray_hits_mean in base order (after fan list)
    base = []
    for k in IN_FEATURE_ORDER:
        if k.startswith("n_buildings_hit_fan") or k.startswith("ray_hits_"):
            continue
        base.append(k)

    in_feature_order = (
        base
        + fan_cols
        + ["ray_hits_mean", "ray_hits_std"]
    )

    for scene in scenes:
        scene_dir = scene_dir_map.get(scene, data_root / scene)

        if not scene_dir.exists():
            print(f"[WARN] Scene dir non trovato: {scene_dir} (skip)")
            continue
        found_dirs += 1

        m = metrics_map.get(scene)
        if m is None:
            print(f"[WARN] Metrics non trovate per scena: {scene} (skip)")
            continue
        with_metrics += 1

        mask = safe_load_mask(scene_dir)
        feats = safe_load_features_npz(scene_dir)
        meta = safe_load_meta(scene_dir)

        geom = compute_geom_features(
            mask, feats, meta,
            d0=args.d0,
            bottleneck_frac=args.bottleneck_frac,
            fan_n_rays=args.fan_n_rays
        )
        err = extract_errors(m)
        cm = c_metrics_map.get(scene, {})
        err["wasserstein"] = float(cm.get("wasserstein", np.nan))
        err["jensen_shannon"] = float(cm.get("jensen_shannon", np.nan))

        row = {
            "fold": int(args.fold),
            "scene": scene,
        }

        # IN_* features
        for k in in_feature_order:
            row[f"IN_{k}"] = geom.get(k, np.nan)

        # PRE_ placeholder
        row["PRE_"] = 0.0

        # ERR_* targets
        for k in ERR_ORDER:
            row[f"ERR_{k}"] = err.get(k, np.nan)

        rows.append(row)

    print(f"[INFO] test scenes = {len(scenes)} | scene dirs found = {found_dirs} | with metrics = {with_metrics}")
    if not rows:
        raise RuntimeError("No rows produced. Check data_root, test list, and metrics file paths.")

    out_dir = script_dir / "Dataset_Error_Evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)

    # Stable column order
    cols = (
        ["fold", "scene"]
        + [f"IN_{k}" for k in in_feature_order]
        + ["PRE_"]
        + [f"ERR_{k}" for k in ERR_ORDER]
    )
    df = df.reindex(columns=cols)

    out_csv = out_dir / f"Features_fold{args.fold}.csv"
    df.to_csv(out_csv, index=False)

    print(f"[OK] Salvato: {out_csv}  (righe={len(df)})")


if __name__ == "__main__":
    main()