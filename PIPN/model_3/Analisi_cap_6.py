from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Esempio:
# python Analisi_cap_6.py --data-root "Data/Dati_3_20251204_preprocessed" --folds 1 2 3 4 5

# ============================================================
# Robust path setup
# Script expected in: PIPN_1/model_3/Analisi_cap_6.py
# ============================================================

THIS_DIR = Path(__file__).resolve().parent              # .../PIPN_1/model_3
PIPN_ROOT = THIS_DIR.parent                             # .../PIPN_1
TESI_ROOT = PIPN_ROOT.parent                            # .../Tesi1


# ============================================================
# Helpers
# ============================================================

def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_nested(d: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def resolve_data_root(user_data_root: Optional[str]) -> Path:
    """
    If not given, assume the standard layout:
    .../Tesi1/PIPN_1/model_3/Analisi_cap_6.py
    and data in:
    .../Tesi1/Dati_3_20251204_preprocessed
    """
    if user_data_root:
        return Path(user_data_root).resolve()
    return (TESI_ROOT / "Dati_3_20251204_preprocessed").resolve()


def extract_scene_name(scene_entry: Dict[str, Any]) -> str:
    scene = scene_entry.get("scene", "")
    if not scene:
        raise ValueError("Scene entry missing 'scene' field.")
    return str(scene)


def extract_preset_from_meta(meta: Dict[str, Any], scene_name: str) -> str:
    """
    Be robust to possible naming differences in meta.json.
    """
    candidate_keys = [
        "preset",
        "scene_preset",
        "preset_name",
        "urban_preset",
        "geometry_preset",
    ]
    for key in candidate_keys:
        if key in meta and meta[key]:
            return str(meta[key])

    nested_candidates = [
        ["scene", "preset"],
        ["meta", "preset"],
        ["generation", "preset"],
    ]
    for keys in nested_candidates:
        val = get_nested(meta, keys, default=None)
        if val:
            return str(val)

    raise KeyError(
        f"Could not find preset in meta.json for scene '{scene_name}'. "
        f"Tried keys: {candidate_keys}"
    )


def flatten_scene_metrics(scene_entry: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    Extract metrics of interest from one per-scene entry in metrics_foldX.json.

    Expected structure:
    - fields -> Ux/Uy/p/C -> mae, rmse, nrmse_rms_gt
    - plume -> f1, precision, recall, thr_scene
    - distribution -> SWw, JS
    """
    out: Dict[str, Optional[float]] = {}

    for field_name in ["Ux", "Uy", "p", "C"]:
        base = ["fields", field_name]
        out[f"mae_{field_name}"] = get_nested(scene_entry, base + ["mae"], None)
        out[f"rmse_{field_name}"] = get_nested(scene_entry, base + ["rmse"], None)
        out[f"nrmse_{field_name}"] = get_nested(scene_entry, base + ["nrmse_rms_gt"], None)

    out["f1_plume"] = get_nested(scene_entry, ["plume", "f1"], None)
    out["precision_plume"] = get_nested(scene_entry, ["plume", "precision"], None)
    out["recall_plume"] = get_nested(scene_entry, ["plume", "recall"], None)
    out["thr_scene"] = get_nested(scene_entry, ["plume", "thr_scene"], None)

    # Manteniamo la chiave interna dal JSON, ma la mostreremo come WS nei grafici/tabelle
    out["wasserstein"] = get_nested(scene_entry, ["distribution", "SWw"], None)
    out["jensen_shannon"] = get_nested(scene_entry, ["distribution", "JS"], None)

    return out


def clean_numeric_list(values: List[Any]) -> List[float]:
    out: List[float] = []
    for v in values:
        if v is None:
            continue
        try:
            fv = float(v)
        except Exception:
            continue
        if math.isnan(fv):
            continue
        out.append(fv)
    return out


def sample_mean(values: List[Any]) -> Optional[float]:
    vals = clean_numeric_list(values)
    if not vals:
        return None
    return float(np.mean(vals))


def sample_std(values: List[Any]) -> Optional[float]:
    """
    Deviazione standard campionaria: ddof=1.
    Se c'è una sola osservazione, non è definita.
    """
    vals = clean_numeric_list(values)
    if len(vals) < 2:
        return None
    return float(np.std(vals, ddof=1))


def aggregate_by_preset(
    metrics_json: Dict[str, Any],
    data_root: Path,
) -> List[Dict[str, Any]]:
    per_scene = metrics_json.get("per_scene", [])
    if not isinstance(per_scene, list):
        raise ValueError("metrics JSON missing valid 'per_scene' list.")

    grouped: Dict[str, List[Dict[str, Optional[float]]]] = defaultdict(list)

    for scene_entry in per_scene:
        scene_name = extract_scene_name(scene_entry)
        scene_dir = data_root / scene_name
        meta_path = scene_dir / "meta.json"

        if not meta_path.exists():
            print(f"[WARN] meta.json not found for scene: {scene_name} -> {meta_path}")
            continue

        try:
            meta = load_json(meta_path)
            preset = extract_preset_from_meta(meta, scene_name)
        except Exception as e:
            print(f"[WARN] Could not read preset for scene {scene_name}: {e}")
            continue

        row = flatten_scene_metrics(scene_entry)
        row["scene_name"] = scene_name
        grouped[preset].append(row)

    aggregated_rows: List[Dict[str, Any]] = []

    metric_names = [
        "mae_Ux", "rmse_Ux", "nrmse_Ux",
        "mae_Uy", "rmse_Uy", "nrmse_Uy",
        "mae_p",  "rmse_p",  "nrmse_p",
        "mae_C",  "rmse_C",  "nrmse_C",
        "f1_plume", "precision_plume", "recall_plume", "thr_scene",
        "wasserstein", "jensen_shannon",
    ]

    for preset in sorted(grouped.keys()):
        rows = grouped[preset]
        out_row: Dict[str, Any] = {
            "preset": preset,
            "n_scenes": len(rows),
        }

        for m in metric_names:
            vals = [r.get(m) for r in rows]
            out_row[f"{m}_mean"] = sample_mean(vals)
            out_row[f"{m}_std"] = sample_std(vals)

        aggregated_rows.append(out_row)

    return aggregated_rows


def write_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    if not rows:
        raise ValueError("No rows to write.")

    fieldnames = list(rows[0].keys())
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(obj: Dict[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ============================================================
# Table utilities
# ============================================================

def metric_label(metric_name: str) -> str:
    labels = {
        "mae_Ux": "MAE(Ux)",
        "rmse_Ux": "RMSE(Ux)",
        "nrmse_Ux": "NRMSE(Ux)",
        "mae_Uy": "MAE(Uy)",
        "rmse_Uy": "RMSE(Uy)",
        "nrmse_Uy": "NRMSE(Uy)",
        "mae_p": "MAE(p)",
        "rmse_p": "RMSE(p)",
        "nrmse_p": "NRMSE(p)",
        "mae_C": "MAE(C)",
        "rmse_C": "RMSE(C)",
        "nrmse_C": "NRMSE(C)",
        "f1_plume": "F1",
        "precision_plume": "Precision",
        "recall_plume": "Recall",
        "thr_scene": "Thr",
        "wasserstein": "WS",
        "jensen_shannon": "JS",
    }
    return labels.get(metric_name, metric_name)


def get_selected_metrics() -> List[str]:
    return [
        "nrmse_Ux",
        "nrmse_Uy",
        "nrmse_p",
        "nrmse_C",
        "f1_plume",
        "precision_plume",
        "recall_plume",
        "wasserstein",
        "jensen_shannon",
    ]


def get_higher_is_better_map() -> Dict[str, bool]:
    return {
        "nrmse_Ux": False,
        "nrmse_Uy": False,
        "nrmse_p": False,
        "nrmse_C": False,
        "f1_plume": True,
        "precision_plume": True,
        "recall_plume": True,
        "wasserstein": False,
        "jensen_shannon": False,
    }


def format_number(metric_name: str, val: Optional[float]) -> str:
    if val is None:
        return "—"
    try:
        fval = float(val)
    except Exception:
        return "—"

    if not np.isfinite(fval):
        return "—"

    if metric_name in {"f1_plume", "precision_plume", "recall_plume"}:
        return f"{fval:.3f}"

    if metric_name in {"nrmse_Ux", "nrmse_Uy", "nrmse_p", "nrmse_C", "wasserstein", "jensen_shannon"}:
        return f"{fval:.3f}"

    if metric_name == "thr_scene":
        return f"{fval:.2e}"

    return f"{fval:.2e}"


def format_cell_text(metric_name: str, mean_val: Optional[float], std_val: Optional[float]) -> str:
    mean_str = format_number(metric_name, mean_val)
    std_str = format_number(metric_name, std_val)
    return f"{mean_str}\n± {std_str}"


def build_compact_table_contents(
    rows: List[Dict[str, Any]],
    selected_metrics: List[str],
) -> Tuple[List[str], List[str], List[List[str]], Dict[Tuple[int, int], bool]]:
    """
    Restituisce:
    - preset labels (colonne)
    - metric labels (righe)
    - cell_text [n_metrics x n_presets]
    - best_cells: {(row_idx_metric, col_idx_preset): True}
    """
    presets = [str(r["preset"]) for r in rows]
    metric_labels = [metric_label(m) for m in selected_metrics]
    higher_is_better = get_higher_is_better_map()

    # Migliore preset per ogni metrica, in base alla media
    best_preset_for_metric: Dict[str, Optional[int]] = {}

    for metric in selected_metrics:
        candidates: List[Tuple[int, float]] = []

        for j, row in enumerate(rows):
            mean_val = row.get(f"{metric}_mean", None)
            if mean_val is None:
                continue
            try:
                fv = float(mean_val)
            except Exception:
                continue
            if np.isfinite(fv):
                candidates.append((j, fv))

        if not candidates:
            best_preset_for_metric[metric] = None
            continue

        if higher_is_better[metric]:
            best_idx = max(candidates, key=lambda x: x[1])[0]
        else:
            best_idx = min(candidates, key=lambda x: x[1])[0]

        best_preset_for_metric[metric] = best_idx

    cell_text: List[List[str]] = []
    best_cells: Dict[Tuple[int, int], bool] = {}

    for i, metric in enumerate(selected_metrics):
        row_cells: List[str] = []

        for j, row in enumerate(rows):
            mean_val = row.get(f"{metric}_mean", None)
            std_val = row.get(f"{metric}_std", None)
            txt = format_cell_text(metric, mean_val, std_val)
            row_cells.append(txt)

            if best_preset_for_metric.get(metric, None) == j:
                best_cells[(i, j)] = True

        cell_text.append(row_cells)

    return presets, metric_labels, cell_text, best_cells


def save_fold_metric_table(
    rows: List[Dict[str, Any]],
    fold: int,
    out_pdf: Path,
) -> None:
    """
    Crea una tabella compatta per la tesi:
    - righe = metriche
    - colonne = preset
    - celle = media su prima riga, ± std su seconda riga
    - nessun colore
    - best in bold
    """
    selected_metrics = get_selected_metrics()
    presets, metric_labels, cell_text, best_cells = build_compact_table_contents(rows, selected_metrics)

    n_metrics = len(metric_labels)
    n_presets = len(presets)

    # Più compatta della versione precedente, pensata per stare in tesi
    fig_w = max(11.5, 1.65 * n_presets + 3.0)
    fig_h = max(7.8, 0.95 * n_metrics + 2.5)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=metric_labels,
        colLabels=presets,
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.18, 2.25)

    # Stile base bianco/nero
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.8)
        cell.set_facecolor("white")

        # intestazione colonne
        if r == 0:
            cell.set_text_props(weight="bold")

        # etichette righe
        if c == -1:
            cell.set_text_props(weight="bold")

    # Celle migliori in bold
    # table: riga dati i -> r = i+1 ; colonna dati j -> c = j
    for (i, j), is_best in best_cells.items():
        if is_best:
            table[(i + 1, j)].set_text_props(weight="bold")

    ax.set_title(
        f"Fold {fold} - Metriche per preset",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggrega le metriche per preset geometrico, fold per fold, "
            "a partire da viz/foldX/metrics_foldX.json e dai meta.json "
            "delle scene preprocessate. "
            "In aggiunta genera una tabella PDF per ciascun fold "
            "con celle nel formato media / ± dev.std."
        )
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help=(
            "Path alla cartella preprocessata, es. "
            r'Data/Dati_3_20251204_preprocessed. '
            "Se omesso, usa automaticamente ../.. / Dati_3_20251204_preprocessed."
        ),
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="*",
        default=[1, 2, 3, 4, 5],
        help="Lista dei fold da analizzare. Default: 1 2 3 4 5",
    )
    args = parser.parse_args()

    data_root = resolve_data_root(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    out_dir = THIS_DIR / "Figures_Cap_6_New"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_json: Dict[str, Any] = {
        "data_root": str(data_root),
        "output_dir": str(out_dir),
        "folds": {},
    }

    all_rows_csv: List[Dict[str, Any]] = []

    for fold in args.folds:
        metrics_path = THIS_DIR / "viz" / f"fold{fold}" / f"metrics_fold{fold}.json"
        if not metrics_path.exists():
            print(f"[WARN] metrics file missing for fold {fold}: {metrics_path}")
            continue

        metrics_json = load_json(metrics_path)
        rows = aggregate_by_preset(metrics_json, data_root)

        if not rows:
            print(f"[WARN] No aggregated rows produced for fold {fold}")
            continue

        fold_csv = out_dir / f"metriche_per_preset_fold{fold}.csv"
        write_csv(rows, fold_csv)

        table_pdf = out_dir / f"tabella_metriche_per_preset_fold{fold}.pdf"
        save_fold_metric_table(rows, fold, table_pdf)

        summary_json["folds"][f"fold{fold}"] = {
            "metrics_file": str(metrics_path),
            "rows": rows,
            "table_pdf": str(table_pdf),
        }

        for r in rows:
            rr = dict(r)
            rr["fold"] = fold
            all_rows_csv.append(rr)

        print(f"[OK] Fold {fold}: scritto {fold_csv}")
        print(f"[OK] Fold {fold}: scritto {table_pdf}")

    if all_rows_csv:
        combined_csv = out_dir / "metriche_per_preset_tutti_i_fold.csv"
        reordered_rows = []
        for r in all_rows_csv:
            new_r = {"fold": r["fold"], "preset": r["preset"], "n_scenes": r["n_scenes"]}
            for k, v in r.items():
                if k not in new_r:
                    new_r[k] = v
            reordered_rows.append(new_r)

        write_csv(reordered_rows, combined_csv)
        print(f"[OK] Scritto {combined_csv}")

    summary_path = out_dir / "metriche_per_preset_tutti_i_fold.json"
    write_json(summary_json, summary_path)
    print(f"[OK] Scritto {summary_path}")

    print("\nAnalisi completata.")
    print(f"Data root : {data_root}")
    print(f"Output dir: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)