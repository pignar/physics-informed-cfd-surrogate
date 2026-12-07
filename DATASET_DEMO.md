# Demonstration dataset: 15 original fold-1 test scenes

This repository contains **15 demonstration scenes**, not the complete 1,000-scene dataset, 900-scene train/validation pool or 100-scene test set. All 15 were selected from the original **model_3 fold-1 fixed test list**. There are exactly three scenes for each of the five urban presets.

## Selection rule

For each preset, the 100 fold-1 test entries were grouped by the preset in their preprocessed meta.json. Within each group, scenes were ordered by the per-scene plume F1 stored in PIPN/model_3/viz/fold1/metrics_fold1.json. The lowest, lower central order statistic and highest were selected as **worst**, **median** and **best**. For groups with an even number of scenes, “median” means the lower of the two central ranked scenes. The criterion describes plume segmentation performance for the fold-1 checkpoint, not a ranking across all possible scientific metrics.

| Preset | Group size in test | Rank | Preprocessed scene | Original raw scene | Fold-1 plume F1 |
|---|---:|---|---|---|---:|
| centro_citta | 19 | best | Simulazione_0365 | Simulazione_centro_citta_0165 | 0.980198 |
| centro_citta | 19 | median | Simulazione_0203 | Simulazione_centro_citta_0003 | 0.958746 |
| centro_citta | 19 | worst | Simulazione_0335 | Simulazione_centro_citta_0135 | 0.897166 |
| piazza | 14 | best | Simulazione_0912 | Simulazione_piazza_0112 | 0.969802 |
| piazza | 14 | median | Simulazione_0966 | Simulazione_piazza_0166 | 0.946507 |
| piazza | 14 | worst | Simulazione_0923 | Simulazione_piazza_0123 | 0.922750 |
| periferia_viali | 24 | best | Simulazione_0777 | Simulazione_periferia_viali_0177 | 0.975269 |
| periferia_viali | 24 | median | Simulazione_0771 | Simulazione_periferia_viali_0171 | 0.943206 |
| periferia_viali | 24 | worst | Simulazione_0615 | Simulazione_periferia_viali_0015 | 0.870420 |
| canyon_stradale | 19 | best | Simulazione_0178 | Simulazione_canyon_stradale_0178 | 0.975183 |
| canyon_stradale | 19 | median | Simulazione_0190 | Simulazione_canyon_stradale_0190 | 0.951619 |
| canyon_stradale | 19 | worst | Simulazione_0039 | Simulazione_canyon_stradale_0039 | 0.841099 |
| industriale_sparse | 24 | best | Simulazione_0539 | Simulazione_industriale_sparse_0139 | 0.973909 |
| industriale_sparse | 24 | median | Simulazione_0502 | Simulazione_industriale_sparse_0102 | 0.935146 |
| industriale_sparse | 24 | worst | Simulazione_0555 | Simulazione_industriale_sparse_0155 | 0.830434 |

The raw set directories are:

- Dataset_centro_citta_20251204_163446_n200_steady_12000
- Dataset_piazza_20251204_163446_n200_steady_12000
- Dataset_periferia_viali_20251204_181846_n200_steady_12000
- Dataset_canyon_stradale_20251204_163446_n200_steady_12000
- Dataset_industriale_sparse_20251204_163446_n200_steady_12000

For each table row, the raw files are at Data/Dati_3_20251204/{raw set directory}/{original raw scene}/. The matching preprocessed files are at Data/Dati_3_20251204_preprocessed/{preprocessed scene}/. Fold-1 result images are at PIPN/model_3/viz/fold1/viz_test_scene_{four-digit preprocessed number}/. The scene identifiers have not been changed.

## File content

Each selected **raw** scene has 15 original files:

- internal.csv and boundary.csv: flow, pressure and concentration samples with two-row headers and boundary labels;
- mask.npy and mask.png: geometry and source marker;
- meta.json and sanity.json: scene parameters and numerical diagnostics;
- cv_U.npy, cv_p.npy, cv_C.npy: spatial coefficient-of-variation arrays;
- cv_U.png, cv_p.png, cv_C.png and cv_U_hist.png, cv_p_hist.png, cv_C_hist.png: diagnostic plots.

Each selected **preprocessed** scene has seven files: internal.csv, boundary.csv, features.npz, mask.npy, mask.png, meta.json and sanity.json. The original source documents the preprocessing algorithm; the NPZ holds geometry and sampling masks. Each selected **visualized** scene has seven original fold-1 PNGs: Ux.png, Uy.png, p.png, C.png, plume_overlay.png, divergence.png and C_histogram.png. The field images show ground truth, prediction and error.

The five experiment_meta.json files are retained beside the raw scenes. The original 1,000-entry mapping.json is deliberately excluded because it contains local absolute paths and references 985 absent scenes. This document supplies the complete mapping for the demonstration subset.

The five metrics_foldN.json and C_metrics_foldN.csv files still describe the **full original 100-scene test set** for each fold, not only the 15 scenes copied here. They are archival experiment results. Their old absolute path metadata was rewritten to relative repository paths in this copy; numeric metrics were left unchanged.
