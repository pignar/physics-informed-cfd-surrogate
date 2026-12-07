# run_fold_meta_ml.py
# Usage:
#   python run_fold_meta_ml.py --csv "PIPN_1/model_3/Dataset_Error_Evaluation/Features_fold1.csv" --fold 1
# or:
#   python run_fold_meta_ml.py --data-dir "PIPN_1/model_3/Dataset_Error_Evaluation" --fold 1
#
# Optional:
#   --target ERR_nrmse_rms_gt_C
#   --outdir results_fold1
#
# Requirements:
#   pip install pandas numpy scikit-learn matplotlib
# Optional:
#   pip install xgboost shap

import argparse
import os
import json
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_regression, VarianceThreshold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from scipy.stats import pearsonr

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import OrthogonalMatchingPursuit


# -------------------------
# Metrics + reporting
# -------------------------

def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Safe RMSLE with log1p; clamp negatives in prediction to 0 to avoid log issues
    y_pred = np.maximum(y_pred, 0.0)
    y_true = np.maximum(y_true, 0.0)
    return float(np.sqrt(np.mean(np.square(np.log1p(y_pred) - np.log1p(y_true)))))


def regression_performance_report(y_test: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    # MAPE can explode if y_test has values near zero; still compute, but interpret cautiously
    mape = mean_absolute_percentage_error(y_test, y_pred)

    try:
        corr, pval = pearsonr(y_test, y_pred)
    except Exception:
        corr, pval = np.nan, np.nan

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "RMSLE": float(rmsle(y_test, y_pred)),
        "MAPE": float(mape),
        "R2": float(r2),
        "PearsonR": float(corr),
        "PearsonP": float(pval),
    }


def print_column_statistics(df: pd.DataFrame, columns: List[str]) -> str:
    lines = []
    header = f"{'Column':<35} {'Min':<10} {'Q1':<10} {'Median':<10} {'Mean':<10} {'Q3':<10} {'Max':<10}"
    lines.append(header)

    for col in columns:
        s = df[col]
        # ignore non-numeric
        if not pd.api.types.is_numeric_dtype(s):
            continue

        min_value = s.min()
        q1 = s.quantile(0.25)
        median = s.quantile(0.50)
        mean = s.mean()
        q3 = s.quantile(0.75)
        max_value = s.max()

        lines.append(
            f"{col:>35} {min_value:>10.4f} {q1:>10.4f} {median:>10.4f} {mean:>10.4f} {q3:>10.4f} {max_value:>10.4f}"
        )
    return "\n".join(lines)


# -------------------------
# Plot utilities
# -------------------------

def save_histogram(df: pd.DataFrame, col: str, outpath: str, bins: int = 30) -> None:
    if col not in df.columns:
        return
    if not pd.api.types.is_numeric_dtype(df[col]):
        return

    plt.figure(figsize=(10, 6))
    plt.hist(df[col].dropna().values, bins=bins, edgecolor="black", linewidth=1.2, alpha=0.8)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.title(f"Histogram: {col}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def save_scatter(df: pd.DataFrame, xcol: str, ycol: str, outpath: str) -> None:
    if xcol not in df.columns or ycol not in df.columns:
        return
    if not (pd.api.types.is_numeric_dtype(df[xcol]) and pd.api.types.is_numeric_dtype(df[ycol])):
        return

    plt.figure(figsize=(8, 6))
    plt.scatter(df[xcol].values, df[ycol].values, s=18, alpha=0.8)
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.title(f"Scatter: {xcol} vs {ycol}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def save_corr_heatmap(df: pd.DataFrame, cols: List[str], outpath: str, title: str = "Correlation heatmap") -> None:
    # Compute correlation on selected cols
    data = df[cols].select_dtypes(include=[np.number]).copy()
    corr = data.corr()

    plt.figure(figsize=(12, 12))
    plt.imshow(corr.values, aspect="auto")
    plt.colorbar(shrink=0.8)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=6)
    plt.yticks(range(len(corr.index)), corr.index, fontsize=6)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


def save_mi_barplot(mi_series: pd.Series, outpath: str, title: str = "Mutual Information vs target") -> None:
    mi_series = mi_series.sort_values(ascending=False)
    plt.figure(figsize=(10, max(4, 0.25 * len(mi_series))))
    plt.barh(mi_series.index[::-1], mi_series.values[::-1])
    plt.xlabel("Mutual Information (estimated)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


# -------------------------
# Model runners
# -------------------------

@dataclass
class ModelResult:
    name: str
    metrics: Dict[str, float]
    model: object


def try_xgboost():
    try:
        from xgboost import XGBRegressor
        return XGBRegressor
    except Exception:
        return None


def fit_and_eval(model, X_train, X_test, y_train, y_test) -> ModelResult:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    m = regression_performance_report(y_test, y_pred)
    return ModelResult(name=type(model).__name__, metrics=m, model=model)


def maybe_run_shap(model, X_background: pd.DataFrame, X_explain: pd.DataFrame, outpath: str, max_samples: int = 500):
    """
    Optional SHAP summary plot.
    Works best for tree models; we keep it robust with try/except.
    """
    try:
        import shap

        # downsample to keep it fast
        if len(X_background) > max_samples:
            Xb = X_background.sample(max_samples, random_state=42)
        else:
            Xb = X_background

        if len(X_explain) > max_samples:
            Xe = X_explain.sample(max_samples, random_state=42)
        else:
            Xe = X_explain

        # Prefer TreeExplainer when possible
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(Xe)
        except Exception:
            explainer = shap.Explainer(model.predict, Xb)
            shap_values = explainer(Xe)

        # Create and save plot
        plt.figure()
        shap.summary_plot(shap_values, Xe, show=False)
        plt.tight_layout()
        plt.savefig(outpath, dpi=220)
        plt.close()
    except Exception as e:
        # If SHAP is missing or fails, just skip
        with open(outpath.replace(".png", "_SHAP_SKIPPED.txt"), "w", encoding="utf-8") as f:
            f.write(f"SHAP skipped/failed: {repr(e)}\n")


# -------------------------
# Main
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, help="Fold number (e.g., 1)")
    parser.add_argument("--csv", type=str, default="", help="Path to Features_foldX.csv")
    parser.add_argument("--data-dir", type=str, default="", help="Directory containing Features_foldX.csv")
    parser.add_argument("--target", type=str, default="ERR_nrmse_rms_gt_C", help="Target column to predict")
    parser.add_argument("--outdir", type=str, default="", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout split fraction")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.csv:
        if not args.data_dir:
            raise SystemExit("Provide --csv or --data-dir")
        args.csv = os.path.join(args.data_dir, f"Features_fold{args.fold}.csv")

    if not args.outdir:
        args.outdir = f"results_fold{args.fold}"

    os.makedirs(args.outdir, exist_ok=True)

    # Load
    df = pd.read_csv(args.csv)

    # Keep metadata safely
    meta_cols = [c for c in ["fold", "scene"] if c in df.columns]
    meta = df[meta_cols].copy() if meta_cols else None

    # Work df (for stats)
    df_num = df.copy()

    # Save column stats (numeric only, consistent)
    df_stats = df_num.select_dtypes(include=[np.number]).copy()
    stats_txt = print_column_statistics(df_stats, list(df_stats.columns))
    with open(os.path.join(args.outdir, "summary_stats.txt"), "w", encoding="utf-8") as f:
        f.write(stats_txt + "\n")

    # Basic histograms for a few columns (you can add/remove)
    example_hists = []
    for c in ["IN_solid_fraction", "IN_total_wall_perimeter", args.target]:
        if c in df_num.columns:
            example_hists.append(c)
    for c in example_hists:
        save_histogram(df_num, c, os.path.join(args.outdir, f"hist_{c}.png"), bins=25)

    # Scatter examples (one geom vs target)
    if "IN_total_wall_perimeter" in df_num.columns and args.target in df_num.columns:
        save_scatter(df_num, "IN_total_wall_perimeter", args.target, os.path.join(args.outdir, "scatter_wallperim_vs_target.png"))

    # Build ML matrices
    # Remove fold/scene from ML set
    drop_cols = [c for c in ["fold", "scene"] if c in df_num.columns]
    df_ml = df_num.drop(columns=drop_cols, errors="ignore")

    # X = IN_* only (like your Colab)
    X = df_ml.filter(regex=r"^IN_").copy()
    y = df_ml[args.target].copy() if args.target in df_ml.columns else None
    if y is None:
        raise SystemExit(f"Target column not found: {args.target}")

    # Remove non-numeric (just in case)
    X = X.select_dtypes(include=[np.number]).copy()
    y = y.astype(float)

    # Drop constant features
    vt = VarianceThreshold(threshold=0.0)
    X_v = vt.fit_transform(X)
    kept = X.columns[vt.get_support()].tolist()
    dropped = [c for c in X.columns if c not in kept]
    X = pd.DataFrame(X_v, columns=kept)

    with open(os.path.join(args.outdir, "dropped_constant_features.json"), "w", encoding="utf-8") as f:
        json.dump({"dropped": dropped, "kept": kept}, f, indent=2)

    # Correlation heatmap for (kept IN_ + target) if not too many
    heat_cols = kept[:40]  # cap to avoid unreadable huge plot
    df_for_corr = pd.concat([X[heat_cols], y.rename(args.target)], axis=1)
    save_corr_heatmap(df_for_corr, df_for_corr.columns.tolist(), os.path.join(args.outdir, "corr_heatmap.png"))

    # Mutual information: IN_* -> target
    # (MI is non-linear and good when Pearson is weak)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi = mutual_info_regression(X.values, y.values, n_neighbors=5, random_state=args.seed)
    mi_series = pd.Series(mi, index=X.columns)
    mi_series.to_csv(os.path.join(args.outdir, "mutual_information.csv"), header=["MI"])
    save_mi_barplot(mi_series, os.path.join(args.outdir, "mutual_information_bar.png"),
                    title=f"Mutual Information vs {args.target}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )

    # Models
    results: List[ModelResult] = []

    # Ridge baseline
    results.append(fit_and_eval(Ridge(alpha=1.0, random_state=args.seed), X_train, X_test, y_train, y_test))

    # RandomForest
    results.append(
        fit_and_eval(
            RandomForestRegressor(n_estimators=400, random_state=args.seed),
            X_train, X_test, y_train, y_test
        )
    )

    # ExtraTrees
    results.append(
        fit_and_eval(
            ExtraTreesRegressor(n_estimators=600, random_state=args.seed),
            X_train, X_test, y_train, y_test
        )
    )

    # AdaBoost
    results.append(
        fit_and_eval(
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=3, random_state=args.seed),
                n_estimators=300,
                learning_rate=0.8,
                random_state=args.seed
            ),
            X_train, X_test, y_train, y_test
        )
    )

    # OMP (can be a useful sparse baseline)
    results.append(
        fit_and_eval(
            OrthogonalMatchingPursuit(),
            X_train, X_test, y_train, y_test
        )
    )

    # Optional XGBoost if available
    XGBRegressor = try_xgboost()
    if XGBRegressor is not None:
        results.append(
            fit_and_eval(
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=args.seed,
                    n_estimators=800,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9
                ),
                X_train, X_test, y_train, y_test
            )
        )

    # Save results table
    rows = []
    for r in results:
        row = {"model": r.name}
        row.update(r.metrics)
        rows.append(row)
    res_df = pd.DataFrame(rows).sort_values(by="R2", ascending=False)
    res_df.to_csv(os.path.join(args.outdir, "model_results.csv"), index=False)

    # Print + save best model info
    best = res_df.iloc[0].to_dict()
    with open(os.path.join(args.outdir, "best_model.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    # Optional SHAP for best tree-ish model
    best_name = best["model"]
    best_obj = None
    for r in results:
        if r.name == best_name:
            best_obj = r.model
            break

    if best_obj is not None:
        maybe_run_shap(best_obj, X_train, X_test, os.path.join(args.outdir, "shap_summary.png"))

    # Also save a quick y_true vs y_pred plot for best model
    if best_obj is not None:
        y_pred_best = best_obj.predict(X_test)
        plt.figure(figsize=(7, 7))
        plt.scatter(y_test.values, y_pred_best, s=20, alpha=0.8)
        mn = float(min(y_test.min(), y_pred_best.min()))
        mx = float(max(y_test.max(), y_pred_best.max()))
        plt.plot([mn, mx], [mn, mx], linewidth=2)
        plt.xlabel("y_true")
        plt.ylabel("y_pred")
        plt.title(f"Best model: {best_name} | target={args.target}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "ytrue_vs_ypred_best.png"), dpi=220)
        plt.close()

    print(f"\nDone. Results saved in: {os.path.abspath(args.outdir)}")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()