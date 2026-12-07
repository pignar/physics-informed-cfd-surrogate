import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

"""
Esempi di uso : python make_figures_cap6.py --fold 1
"""

try:
    from PIL import Image
except ImportError:
    Image = None


FIELDS = ["Ux", "Uy", "p", "C"]


def scene_to_viz_folder(scene_name: str) -> str:
    m = re.search(r"(\d+)$", scene_name)
    if not m:
        raise ValueError(f"Cannot parse scene id from scene='{scene_name}'")
    sid = m.group(1).zfill(4)
    return f"viz_test_scene_{sid}"


def safe_float(x):
    try:
        if x is None:
            return np.nan
        v = float(x)
        if math.isfinite(v):
            return v
        return np.nan
    except Exception:
        return np.nan


def load_metrics_json(metrics_path: Path) -> dict:
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_per_scene_arrays(metrics: dict):
    per = metrics.get("per_scene", [])
    scenes = []
    mae = {k: [] for k in FIELDS}
    rmse = {k: [] for k in FIELDS}
    nrmse = {k: [] for k in FIELDS}
    f1 = []
    sww = []
    js = []

    for row in per:
        scene = row.get("scene", "")
        scenes.append(scene)

        fields = row.get("fields", {})
        for k in FIELDS:
            fk = fields.get(k, {})
            mae[k].append(safe_float(fk.get("mae")))
            rmse[k].append(safe_float(fk.get("rmse")))
            nrmse[k].append(safe_float(fk.get("nrmse_rms_gt")))

        plume = row.get("plume", {})
        f1.append(safe_float(plume.get("f1")))

        dist = row.get("distribution", {})
        sww.append(safe_float(dist.get("SWw")))
        js.append(safe_float(dist.get("JS")))

    return scenes, mae, rmse, nrmse, np.array(f1), np.array(sww), np.array(js)


def pick_best_median_worst(scenes, f1_arr):
    valid = np.isfinite(f1_arr)
    if valid.sum() < 3:
        raise RuntimeError(
            f"Not enough finite F1 values to pick best/median/worst (finite={valid.sum()})."
        )

    idx = np.where(valid)[0]
    sorted_idx = idx[np.argsort(f1_arr[idx])]

    worst_i = sorted_idx[0]
    best_i = sorted_idx[-1]
    med_i = sorted_idx[len(sorted_idx) // 2]

    return {
        "best": (scenes[best_i], float(f1_arr[best_i])),
        "median": (scenes[med_i], float(f1_arr[med_i])),
        "worst": (scenes[worst_i], float(f1_arr[worst_i])),
    }


def choose_scale(vals: np.ndarray, force_scientific: bool = False) -> float:
    """
    Returns a power-of-10 scale.

    If force_scientific=True and max_abs < 1, always returns 10^{floor(log10(max_abs))}
    so that 0.0X -> ×10^{-2}, 0.00X -> ×10^{-3}, etc.

    Otherwise uses a conservative heuristic.
    """
    v = np.array(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 1.0

    max_abs = float(np.max(np.abs(v)))
    if max_abs <= 0.0:
        return 1.0

    # FORCE scientific scaling (for MAE/RMSE/JS/SWw as requested)
    if force_scientific:
        if max_abs < 1.0:
            exp = int(math.floor(math.log10(max_abs)))  # e.g. 0.03 -> -2
            return 10.0 ** exp
        return 1.0  # keep natural units if >= 1

    # Default (smart) behavior
    if max_abs < 1e-1 and max_abs >= 1e-2:
        return 1e-2
    if max_abs < 1e-2 and max_abs >= 1e-3:
        return 1e-3
    if max_abs < 1e-3 and max_abs >= 1e-4:
        return 1e-4
    if max_abs < 1e-4 and max_abs >= 1e-5:
        return 1e-5
    if max_abs < 1e-5 and max_abs >= 1e-6:
        return 1e-6

    return 1.0


def scaled_xlabel(base: str, scale: float) -> str:
    if scale == 1.0:
        return base
    exp = int(round(math.log10(scale)))  # scale = 1e-3 -> exp=-3
    return f"{base} (×10$^{{{exp}}}$)"


def plot_hist_2x2(values_dict, title, out_pdf: Path, xlabel, bins=20, force_scientific=False):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.ravel()

    for ax, k in zip(axes, FIELDS):
        vals = np.array(values_dict[k], dtype=float)
        vals = vals[np.isfinite(vals)]

        scale = choose_scale(vals, force_scientific=force_scientific)
        vplot = vals / scale

        ax.hist(vplot, bins=bins)
        ax.set_title(k)
        ax.set_xlabel(scaled_xlabel(xlabel, scale))
        ax.set_ylabel("count")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


def plot_hist_1(values, title, out_pdf: Path, xlabel, bins=20, force_scientific=False):
    vals = np.array(values, dtype=float)
    vals = vals[np.isfinite(vals)]

    scale = choose_scale(vals, force_scientific=force_scientific)
    vplot = vals / scale

    fig = plt.figure(figsize=(8, 5))
    plt.hist(vplot, bins=bins)
    plt.title(title)
    plt.xlabel(scaled_xlabel(xlabel, scale))
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_pdf, format="pdf")
    plt.close(fig)


def png_to_pdf(png_path: Path, pdf_path: Path, dpi=300):
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    if Image is not None:
        img = Image.open(png_path).convert("RGB")
        img.save(pdf_path, "PDF", resolution=dpi)
        return

    img = plt.imread(str(png_path))
    fig = plt.figure(figsize=(img.shape[1] / dpi, img.shape[0] / dpi), dpi=dpi)
    ax = plt.axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    fig.savefig(pdf_path, format="pdf", dpi=dpi)
    plt.close(fig)


def export_scene_figs(viz_scene_dir: Path, out_dir: Path, tag: str, scene_name: str, f1: float):
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = {
        "Ux.png": f"{tag}_fields_Ux.pdf",
        "Uy.png": f"{tag}_fields_Uy.pdf",
        "p.png": f"{tag}_fields_p.pdf",
        "C.png": f"{tag}_fields_C.pdf",
        "plume_overlay.png": f"{tag}_plume_overlay.pdf",
        "divergence.png": f"{tag}_divergence.pdf",
        "C_histogram.png": f"{tag}_C_histogram.pdf",
    }

    exported = []
    missing = []
    for png_name, pdf_name in mapping.items():
        src = viz_scene_dir / png_name
        dst = out_dir / pdf_name
        if src.exists():
            png_to_pdf(src, dst)
            exported.append(pdf_name)
        else:
            missing.append(png_name)

    note = out_dir / f"{tag}_info.txt"
    with note.open("w", encoding="utf-8") as f:
        f.write(f"tag: {tag}\n")
        f.write(f"scene: {scene_name}\n")
        f.write(f"F1: {f1:.6f}\n")
        f.write(f"viz_dir: {viz_scene_dir}\n")
        f.write(f"exported: {exported}\n")
        if missing:
            f.write(f"missing_png: {missing}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="Fold number (1..5)")
    ap.add_argument(
        "--model-dir",
        type=str,
        default=".",
        help="Path to model_3 folder (default: current dir)",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="Figures_Cap_6",
        help="Output folder (relative to model-dir unless absolute)",
    )
    args = ap.parse_args()

    model_dir = Path(args.model_dir).resolve()
    fold = args.fold
    viz_fold_dir = model_dir / "viz" / f"fold{fold}"
    metrics_path = viz_fold_dir / f"metrics_fold{fold}.json"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics json: {metrics_path}")

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = (model_dir / out_root)
    out_fold = out_root / f"fold{fold}"
    out_fold.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics_json(metrics_path)
    scenes, mae, rmse, nrmse, f1_arr, sww_arr, js_arr = extract_per_scene_arrays(metrics)

    # --- Force scientific scaling for these metrics (as requested) ---
    # MAE
    plot_hist_2x2(
        mae,
        title=f"Fold {fold} - MAE per scene (test set)",
        out_pdf=out_fold / f"fold{fold}_hist_MAE_per_scene.pdf",
        xlabel="MAE",
        force_scientific=True,
    )
    # RMSE
    plot_hist_2x2(
        rmse,
        title=f"Fold {fold} - RMSE per scene (test set)",
        out_pdf=out_fold / f"fold{fold}_hist_RMSE_per_scene.pdf",
        xlabel="RMSE",
        force_scientific=True,
    )

    # NRMSE (lasciato smart: normalmente non è così piccolo; se vuoi lo forzo anche qui)
    plot_hist_2x2(
        nrmse,
        title=f"Fold {fold} - NRMSE per scene (test set)",
        out_pdf=out_fold / f"fold{fold}_hist_NRMSE_per_scene.pdf",
        xlabel="NRMSE",
        force_scientific=False,
    )

    # WS
    plot_hist_1(
        sww_arr,
        title=f"Fold {fold} - WS (Wasserstein) per scene",
        out_pdf=out_fold / f"fold{fold}_hist_WS_per_scene.pdf",
        xlabel="WS",
        force_scientific=True,
    )
    # JS
    plot_hist_1(
        js_arr,
        title=f"Fold {fold} - Jensen-Shannon per scene",
        out_pdf=out_fold / f"fold{fold}_hist_JS_per_scene.pdf",
        xlabel="JS",
        force_scientific=True,
    )

    sel = pick_best_median_worst(scenes, f1_arr)

    with (out_fold / "selected_scenes.txt").open("w", encoding="utf-8") as f:
        for k in ["best", "median", "worst"]:
            scene_name, f1v = sel[k]
            f.write(f"{k}: {scene_name} | F1={f1v:.6f}\n")

    for tag, (scene_name, f1v) in sel.items():
        viz_scene_folder = scene_to_viz_folder(scene_name)
        viz_scene_dir = viz_fold_dir / viz_scene_folder
        if not viz_scene_dir.exists():
            with (out_fold / "warnings.txt").open("a", encoding="utf-8") as wf:
                wf.write(f"[WARN] Missing scene viz folder: {viz_scene_dir}\n")
            continue

        export_scene_figs(
            viz_scene_dir=viz_scene_dir,
            out_dir=out_fold,
            tag=f"scene_{tag}",
            scene_name=scene_name,
            f1=f1v,
        )

    print(f"[OK] Chapter 6 figures generated in: {out_fold}")


if __name__ == "__main__":
    main()