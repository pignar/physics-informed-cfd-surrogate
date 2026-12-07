#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Soglie "di progetto" (solo diagnostica aggiuntiva; il vero esito sta in sanity.json)
THRESH = {
    "Ma_mean_max": 0.30,
    "div_abs_mean_max": 1e-2,
    "rho_dev_max": 0.03,
    "rho_dev_bulk_max": 0.04,
}


def find_scenes(root: Path):
    """
    Trova tutte le cartelle Simulazione_* sotto Dataset_* a partire da root.

    - Caso A: root contiene Dataset_*/Simulazione_*
    - Caso B: root è già un Dataset_* oppure qualcosa di più annidato:
              fallback ricorsivo su tutte le Simulazione_*
    """
    scenes = []
    # Caso A: Dataset_*/Simulazione_*
    for d in sorted(root.glob("Dataset_*")):
        scenes += [p for p in d.glob("Simulazione_*") if p.is_dir()]

    # Caso B: se non ne ho trovate, cerco ricorsivamente
    if not scenes:
        scenes = [p for p in root.rglob("Simulazione_*") if p.is_dir()]

    return sorted(scenes)


def read_sanity(scene: Path):
    """
    Legge sanity.json e restituisce un dizionario con:
    - metriche principali (Ma, div, rho, ecc.)
    - metriche di stazionarietà (U/C/p bulk + p99, steps_done/target)
    - checks logici
    """
    f = scene / "sanity.json"
    if not f.exists():
        return None

    try:
        s = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None

    m = s.get("metrics", {})
    checks = s.get("checks", {})
    station = m.get("stationarity", {})

    # Deviazione rho globale (max|rho-1|)
    rho = m.get("rho", {})
    rho_dev = max(abs(rho.get("max", 1.0) - 1.0),
                  abs(rho.get("min", 1.0) - 1.0))
    rho_dev_bulk = m.get("rho_dev_bulk", np.nan)

    out = {
        # info di base
        "Ma_mean": m.get("Ma_mean", np.nan),
        "div_abs_mean": m.get("div_abs_mean", np.nan),
        "rho_dev": rho_dev,
        "rho_dev_bulk": rho_dev_bulk,
        # stationarity bulk
        "U_bulk_delta_500": station.get("U_bulk_delta_500", np.nan),
        "U_bulk_std_500":   station.get("U_bulk_std_500", np.nan),
        "C_bulk_delta_500": station.get("C_bulk_delta_500", np.nan),
        "C_bulk_std_500":   station.get("C_bulk_std_500", np.nan),
        # stationarity p99
        "U_p99_std_over_mean_500": station.get("U_p99_std_over_mean_500", np.nan),
        "p_p99_std_over_mean_500": station.get("p_p99_std_over_mean_500", np.nan),
        "C_p99_std_over_mean_500": station.get("C_p99_std_over_mean_500", np.nan),
        "steady_threshold": station.get("steady_threshold", np.nan),
        "steady_ok_all": station.get("steady_ok_all", None),
        # steps
        "steps_done": station.get("steps_done", np.nan),
        "steps_target": station.get("steps_target", np.nan),
        # checks logici
        "checks": checks,
    }
    return out


def read_internal_nan_stats(scene: Path):
    """
    Controllo rapido NaN in internal.csv (Ux,Uy,p,C).
    """
    path = scene / "internal.csv"
    if not path.exists():
        return {"internal_nan_any": True, "internal_nan_frac": 1.0}

    try:
        # header a 2 righe (come da tuo formato)
        df = pd.read_csv(path, header=[0, 1])

        # colonne attese (se qualcuna non c'è, viene ignorata)
        cols = [
            ("U", "x"),
            ("U", "y"),
            ("p", " "),
            ("Conc", " "),
        ]
        cols = [c for c in cols if c in df.columns]

        if not cols:
            return {"internal_nan_any": True, "internal_nan_frac": 1.0}

        sub = df[cols]
        nan_any = sub.isna().any().any()
        nan_frac = float(sub.isna().sum().sum()) / float(sub.size) if sub.size else 1.0

        return {
            "internal_nan_any": bool(nan_any),
            "internal_nan_frac": nan_frac,
        }
    except Exception:
        return {"internal_nan_any": True, "internal_nan_frac": 1.0}


def evaluate_row(scene: Path):
    """
    Costruisce la riga di report per una singola Simulazione_*.
    """
    s = read_sanity(scene)
    nan_stats = read_internal_nan_stats(scene)

    dataset_name = scene.parent.name  # es. Dataset_centro_citta_20251204_163446_n200_steady_12000
    scene_name = scene.name           # es. Simulazione_centro_citta_0001

    row = {
        "dataset": dataset_name,
        "scene": scene_name,
        "scene_path": str(scene),
        **nan_stats,
    }

    if s is None:
        row.update({
            "has_sanity": False,
            "status": "NO_SANITY",
            "fail_reasons": "no_sanity_json",
        })
        return row

    row["has_sanity"] = True

    # Copia metriche
    row.update({
        "Ma_mean": s["Ma_mean"],
        "div_abs_mean": s["div_abs_mean"],
        "rho_dev": s["rho_dev"],
        "rho_dev_bulk": s["rho_dev_bulk"],
        "U_bulk_delta_500": s["U_bulk_delta_500"],
        "U_bulk_std_500":   s["U_bulk_std_500"],
        "C_bulk_delta_500": s["C_bulk_delta_500"],
        "C_bulk_std_500":   s["C_bulk_std_500"],
        "U_p99_std_over_mean_500": s["U_p99_std_over_mean_500"],
        "p_p99_std_over_mean_500": s["p_p99_std_over_mean_500"],
        "C_p99_std_over_mean_500": s["C_p99_std_over_mean_500"],
        "steady_threshold": s["steady_threshold"],
        "steady_ok_all": s["steady_ok_all"],
        "steps_done": s["steps_done"],
        "steps_target": s["steps_target"],
    })

    checks = s["checks"] or {}

    # Costruisco lista dei "sanity check" falliti
    fails = []

    # 1) checks logici dal simulatore
    if checks.get("mach_ok") is False:
        fails.append("mach_ok")
    if checks.get("div_ok") is False:
        fails.append("div_ok")
    if checks.get("rho_ok") is False:
        fails.append("rho_ok")
    if checks.get("rho_bulk_ok") is False:
        fails.append("rho_bulk_ok")
    if checks.get("rho_positive_ok") is False:
        fails.append("rho_positive_ok")

    # 2) stazionarietà (p99)
    if s["steady_ok_all"] is False:
        fails.append("steady_ok_all")

    # 3) eventuali NaN in internal.csv
    if nan_stats.get("internal_nan_any"):
        fails.append("internal_NaN")

    # 4) controlli numerici "di soglia" (ridondanti ma utili per debug)
    if np.isfinite(row["Ma_mean"]) and row["Ma_mean"] > THRESH["Ma_mean_max"]:
        fails.append("Ma_mean>thr")
    if np.isfinite(row["div_abs_mean"]) and row["div_abs_mean"] > THRESH["div_abs_mean_max"]:
        fails.append("div_abs_mean>thr")
    if np.isfinite(row["rho_dev"]) and row["rho_dev"] > THRESH["rho_dev_max"]:
        fails.append("rho_dev>thr")
    if np.isfinite(row["rho_dev_bulk"]) and row["rho_dev_bulk"] > THRESH["rho_dev_bulk_max"]:
        fails.append("rho_dev_bulk>thr")

    if not fails:
        row["status"] = "OK"
        row["fail_reasons"] = ""
    else:
        row["status"] = "FAIL"
        row["fail_reasons"] = ",".join(sorted(set(fails)))

    return row


def main():
    if len(sys.argv) < 3:
        print("Uso: python sanity_check.py <root_dataset> <out_csv>")
        print("Esempio: python sanity_check.py . sanity_report_steady_1000.csv")
        sys.exit(1)

    root = Path(sys.argv[1]).resolve()
    out_csv = Path(sys.argv[2]).resolve()

    print(f"[info] Root dataset: {root}")
    scenes = find_scenes(root)
    if not scenes:
        print(f"[errore] Nessuna cartella 'Simulazione_*' trovata sotto {root}")
        sys.exit(2)

    print(f"[info] Trovate {len(scenes)} simulazioni. Elaboro...")
    rows = [evaluate_row(s) for s in scenes]
    df = pd.DataFrame(rows)

    # Salvo CSV
    df.to_csv(out_csv, index=False)
    print(f"[ok] Report salvato in: {out_csv}")

    # Riepilogo a console
    tot = len(df)
    ok = int((df["status"] == "OK").sum())
    fail = tot - ok
    print(f"[report] scene totali: {tot}")
    print(f"[report] OK: {ok} | FAIL: {fail}")

    if "steps_done" in df.columns:
        print(f"[report] steps_done: min={df['steps_done'].min()} "
              f"max={df['steps_done'].max()} "
              f"mean={df['steps_done'].mean():.1f}")

    if "steady_ok_all" in df.columns:
        steady_true = int((df["steady_ok_all"] == True).sum())
        steady_false = int((df["steady_ok_all"] == False).sum())
        print(f"[report] steady_ok_all: true={steady_true} | false={steady_false}")

    if "internal_nan_any" in df.columns:
        nan_bad = int(df["internal_nan_any"].sum())
        print(f"[report] internal.csv con NaN: {nan_bad}")

    if "rho_dev_bulk" in df.columns:
        print(f"[report] rho_dev_bulk max: {np.nanmax(df['rho_dev_bulk'].values):.4f}")


if __name__ == "__main__":
    main()
