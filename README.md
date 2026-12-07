# Physics-Informed CFD Surrogate for Urban Pollutant Transport

![Python](https://img.shields.io/badge/Python-3.13.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.0%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Scientific ML](https://img.shields.io/badge/Scientific-ML-455A64)
![CFD](https://img.shields.io/badge/CFD-2D%20urban%20flow-00695C)
![LBM](https://img.shields.io/badge/Lattice%20Boltzmann-D2Q9-6A1B9A)

A master's thesis project connecting **procedural urban CFD** with a **Physics-Informed Point Network (PIPN)**. Given sparse measurements and geometry, the network reconstructs two velocity components, pressure, and pollutant concentration across a 2D scene. The repository includes an interactive simulator, pretrained models, a curated demonstration dataset, and the original evaluation artifacts.

| Original experiment | Evaluation | Included here |
|---|---|---|
| **1,000** CFD scenes; **5** urban presets | **5-fold** cross-validation with the same held-out **100-scene** test set; mean plume F1 **0.9428** | **15** demonstration scenes; **5** pretrained checkpoints; **4** reconstructed fields |

![Ground-truth, PIPN prediction and signed error for pollutant concentration in scene 0365](PIPN/model_3/viz/fold1/viz_test_scene_0365/C.png)

*Original fold-1 concentration comparison for a high-performing test scene (centro_citta, plume F1 = 0.9802). The three panels show ground truth, prediction, and signed error.*

**Navigate:** [Motivation](#motivation) · [Pipeline](#project-pipeline) · [Simulator](#cfd-simulator) · [PIPN](#physics-informed-point-network) · [Method](#experimental-methodology) · [Results](#results) · [Visuals](#visual-results) · [Quick start](#quick-start) · [Limitations](#limitations)

## Motivation

Urban buildings redirect airflow and shape where airborne pollutants accumulate. CFD can resolve these interactions, but generating many scenarios is computationally demanding. This project investigates whether a learned surrogate can reconstruct stationary CFD fields from **sparse scene observations plus geometric context**, while encouraging physically plausible behavior through soft penalties. No quantitative speedup claim is made because a comparable runtime benchmark has not been established.

The work spans numerical simulation, dataset generation, feature engineering, deep learning, and evaluation on scenes held out from training. It is an end-to-end research pipeline rather than a standalone trained network.

## Project pipeline

~~~mermaid
flowchart LR
    A["Procedural urban geometry"] --> B["D2Q9 lattice Boltzmann flow<br/>+ passive scalar transport"]
    B --> C["CFD dataset generation"]
    C --> D["Preprocessing<br/>+ geometric features"]
    D --> E["Physics-Informed Point Network"]
    E --> F["Training and validation<br/>across five folds"]
    F --> G["Dense field reconstruction"]
    G --> H["Scientific evaluation<br/>on the fixed test set"]
~~~

## CFD simulator

The Python simulator generates synthetic obstacle layouts and a pollutant source, then advances **2D D2Q9 lattice Boltzmann flow** and **passive scalar advection–diffusion**. It uses a prescribed inlet velocity, pressure outlet with an outlet sponge region, bounce-back at solid obstacles, and free-slip conditions at the top and bottom. Outputs include sampled fields, geometry masks, metadata, and numerical diagnostics.

The generator records rolling-window coefficient-of-variation diagnostics for velocity, pressure, and concentration and uses a 99th-percentile spatial criterion for stationarity. Sanity reports include flow and transport indicators and checks such as density deviation; these diagnostics must be inspected for each run. A completed step count alone does not establish a stationary or scientifically valid solution.

| Urban preset | Original geometry mask |
|---|---|
| **centro_citta** | ![Centro citta geometry](Data/Dati_3_20251204/Dataset_centro_citta_20251204_163446_n200_steady_12000/Simulazione_centro_citta_0165/mask.png) |
| **piazza** | ![Piazza geometry](Data/Dati_3_20251204/Dataset_piazza_20251204_163446_n200_steady_12000/Simulazione_piazza_0112/mask.png) |
| **periferia_viali** | ![Periferia viali geometry](Data/Dati_3_20251204/Dataset_periferia_viali_20251204_181846_n200_steady_12000/Simulazione_periferia_viali_0177/mask.png) |
| **canyon_stradale** | ![Canyon stradale geometry](Data/Dati_3_20251204/Dataset_canyon_stradale_20251204_163446_n200_steady_12000/Simulazione_canyon_stradale_0178/mask.png) |
| **industriale_sparse** | ![Industriale sparse geometry](Data/Dati_3_20251204/Dataset_industriale_sparse_20251204_163446_n200_steady_12000/Simulazione_industriale_sparse_0139/mask.png) |

*The masks are original files from five included demonstration scenes; they illustrate the preset families rather than all generated variations.*

## Physics-Informed Point Network

The implemented PIPN takes **sparse observations of Ux, Uy, pressure p, and concentration C**, their coordinates, and geometric descriptors. The descriptors include distances to walls and domain boundaries, source-relative features, local region encoding, and wall normals. A shared pointwise MLP encodes each observation; pooling produces a global scene embedding. A query-based MLP combines that embedding with query coordinates and local geometry to predict **Ux, Uy, p, C** at dense locations. The default configuration uses mean pooling and a 128-dimensional embedding.

~~~mermaid
flowchart LR
    O["Sparse observed points<br/>coordinates + geometry + Ux, Uy, p, C"] --> E["Shared pointwise encoder"]
    E --> Z["Global scene embedding<br/>mean pooling"]
    Z --> H["Query-based field decoder"]
    Q["Query coordinates<br/>+ local geometry"] --> H
    H --> Y["Dense Ux, Uy, p, C"]
~~~

Training combines weighted supervised mean-squared errors for the four fields with **soft penalties** for velocity divergence, normal flow near walls, concentration-gradient smoothness, top/bottom free-slip behavior, and outlet backflow. These terms guide the fit; the implementation does **not** impose the full Navier–Stokes and scalar-transport PDE residuals. The model requires sparse field observations at inference and is therefore **not** a geometry-only predictor.

## Experimental methodology

The original experiment contains **1,000 independent scenes: 200 for each of five presets**. A fixed **100-scene test set** is held out. The remaining 900 scenes form five folds, each with **720 training** and **180 validation** scenes. Splits are made at the scene level, and the normalization statistics for each fold are computed from that fold's training scenes only. These choices keep observations from a test scene out of training and prevent validation or test targets from entering normalization.

Each of the five trained models is evaluated on the **same fixed 100-scene test set**. Fold variation below measures variation among the five trained models on that shared set; it is not uncertainty from five independent test samples. The included 15-scene subset is a demonstration selection from the original fold-1 test scenes, with best, median, and worst plume F1 examples **within each preset**. See [DATASET_DEMO.md](DATASET_DEMO.md) for all scene IDs and the exact ranking rule.

## Results

The following values were read from the five archived fold metrics. **Plume detection** uses a per-scene threshold on valid ground-truth concentration: **max(0.1 * P90(C_GT), 1e-6)**. The same threshold is applied to ground truth and prediction; precision, recall, and F1 are micro-aggregated across the 100 test scenes. **Field regression** compares continuous Ux, Uy, p, and C using normalized RMSE (RMSE divided by the RMS ground-truth value), micro-aggregated over valid cells. These measure different tasks. The reported sample SD is calculated across the five fold values.

| Model | Precision ↑ | Recall ↑ | Plume F1 ↑ |
|---|---:|---:|---:|
| Fold 1 | 0.9389 | 0.9463 | 0.9426 |
| Fold 2 | 0.9359 | 0.9538 | 0.9448 |
| Fold 3 | 0.9372 | 0.9508 | 0.9440 |
| Fold 4 | 0.9286 | 0.9560 | 0.9421 |
| Fold 5 | 0.9278 | 0.9539 | 0.9406 |
| **Mean** | **0.9337** | **0.9522** | **0.9428** |
| **Sample SD** | **0.0051** | **0.0038** | **0.0016** |

| Model | Ux NRMSE ↓ | Uy NRMSE ↓ | p NRMSE ↓ | C NRMSE ↓ |
|---|---:|---:|---:|---:|
| Fold 1 | 0.1496 | 0.4959 | 0.1935 | 0.2469 |
| Fold 2 | 0.1524 | 0.4951 | 0.2046 | 0.2341 |
| Fold 3 | 0.1490 | 0.5008 | 0.2094 | 0.2478 |
| Fold 4 | 0.1516 | 0.5008 | 0.2076 | 0.2390 |
| Fold 5 | 0.1495 | 0.4919 | 0.2024 | 0.2404 |
| **Mean** | **0.1504** | **0.4969** | **0.2035** | **0.2416** |
| **Sample SD** | **0.0015** | **0.0039** | **0.0062** | **0.0057** |

The evaluation also archives a **weighted vertical-slice Wasserstein-1 distance** and **Jensen–Shannon distance** for concentration-distribution comparisons. Their five-fold means are **0.02436 ± 0.00033** and **0.14806 ± 0.00212** (mean ± sample SD), respectively; lower is better. The metrics above describe the **full original 100-scene test set per fold**, not the 15 scenes shipped here.

## Visual results

All figures below are original fold-1 outputs. For field comparisons, panels are ordered **ground truth → prediction → signed error**; white regions mark obstacles.

| Reconstructed field | Original comparison |
|---|---|
| **Streamwise velocity Ux** — periferia_viali, scene 0777 | ![Ground truth, prediction and error for Ux](PIPN/model_3/viz/fold1/viz_test_scene_0777/Ux.png) |
| **Pressure p** — piazza, scene 0912 | ![Ground truth, prediction and error for pressure](PIPN/model_3/viz/fold1/viz_test_scene_0912/p.png) |

The concentration comparison near the top shows the **high-performing** centro_citta case. These two examples show the spread within the selected demo scenes:

| Example | Original concentration comparison |
|---|---|
| **Intermediate:** piazza scene 0966, median within its preset; plume F1 **0.9465** | ![Intermediate concentration example](PIPN/model_3/viz/fold1/viz_test_scene_0966/C.png) |
| **Lower:** industriale_sparse scene 0555, lowest within its preset; plume F1 **0.8304** | ![Lower-performing concentration example](PIPN/model_3/viz/fold1/viz_test_scene_0555/C.png) |

| Diagnostic | Original figure |
|---|---|
| **Plume detection overlay** — true positives (green), false positives (blue), false negatives (orange) | ![Plume detection overlay for scene 0365](PIPN/model_3/viz/fold1/viz_test_scene_0365/plume_overlay.png) |
| **Predicted velocity divergence** — spatial diagnostic, not a proof of exact incompressibility | ![Predicted velocity divergence for scene 0365](PIPN/model_3/viz/fold1/viz_test_scene_0365/divergence.png) |

The archived per-scene image folders also contain Uy comparisons and concentration histograms.

## Quick start

The validated local setup was **Windows, Python 3.13.13, PyTorch 2.9.0+cpu**. The project uses NumPy, pandas, SciPy, Matplotlib, tqdm, scikit-learn, and Pillow; dependency versions are not pinned in [requirements.txt](requirements.txt). A GPU is not needed for the demonstrated inference. Commands below assume the repository root as the working directory.

### Windows PowerShell

~~~powershell
git clone https://github.com/pignar/physics-informed-cfd-surrogate.git
cd physics-informed-cfd-surrogate
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Installing the CPU PyTorch wheel first lets the unpinned requirement use that installed build. If the Python launcher is unavailable, create the environment with an installed Python 3.13 executable. The virtual environment and generated **outputs/** are excluded by [.gitignore](.gitignore).

### Linux/macOS

These instructions are **not verified** on Linux or macOS. Choose a CPU PyTorch installation compatible with your platform, then install the remaining requirements:

~~~bash
git clone https://github.com/pignar/physics-informed-cfd-surrogate.git
cd physics-informed-cfd-surrogate
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

A working interactive Matplotlib backend is required for the simulator GUI. The Python, PyTorch, and package versions listed above describe the verified Windows environment; other platform combinations have not been tested.

## Interactive CFD simulation

**Simulazione/Test.py** creates a fresh urban geometry and displays the evolving speed, velocity components, pressure, concentration, or vorticity. It runs **without the original dataset**. The author manually opened the GUI on Windows and completed this 1,000-step functional check with **TkAgg**:

~~~powershell
$env:PYTHONIOENCODING = "utf-8"
$env:MPLBACKEND = "TkAgg"
.\.venv\Scripts\python.exe .\Simulazione\Test.py --preset piazza --steps 1000 --seed 42 --update-every 20
~~~

The window opened and updated, and the run completed all 1,000 steps. **It did not reach stationarity and its density deviation exceeded the configured threshold.** This validates the interactive workflow, not the physical quality of that short simulation. A longer example, **not run in this validated copy**, is:

~~~powershell
.\.venv\Scripts\python.exe .\Simulazione\Test.py --preset piazza --steps 12000 --seed 42 --update-every 20
~~~

Choose **centro_citta**, **piazza**, **periferia_viali**, **canyon_stradale**, or **industriale_sparse** with **--preset**. The CLI also exposes grid dimensions (**--nx**, **--ny**), inlet speed (**--u0**), viscosity (**--nu**), scalar diffusivity (**--D**), source strength/radius/profile, obstacle scale, source-placement bounds, inlet ramp, outlet sponge, random seed, plot update interval, and optional output saving (**--save-dir**, **--save-csv**). Run **--help** for current argument defaults.

| Key | Action |
|---|---|
| **u / x / y / p / c / v** | Speed / Ux / Uy / pressure / concentration / vorticity |
| **m / b** | Change colormap / toggle colorbar |
| **+ / -** | Change refresh interval |
| **Space** | Pause or resume |
| **s / q / h** | Save screenshot / quit / show help |

For headless generation and feature preparation, the code provides **Simulazione/data_generator.py** and **preprocessing.py**. They can generate new scenes, but recreating the original 1,000-scene experiment and its training results has not been verified in this copy.

## Pretrained model inference

The following command was **executed successfully** with the fold-1 checkpoint, its matching normalization statistics, and demonstration scene 0912. It performs inference only; no retraining is required.

~~~powershell
.\.venv\Scripts\python.exe .\PIPN\viz_pipn.py --scene .\Data\Dati_3_20251204_preprocessed\Simulazione_0912 --checkpoint .\PIPN\model_3\ckpts\fold1_best.pt --stats .\PIPN\model_3\stats\stats_fold1.json --outdir .\outputs\inference_fold1
~~~

The script loads the preprocessed scene, samples sparse observations, predicts dense fields, and writes **Ux.png**, **Uy.png**, **p.png**, **C.png** (ground truth/prediction/error), **divergence.png**, and **metrics.json** to the ignored **outputs/inference_fold1/** directory. The observation sample is not fixed by this command, so the newly generated figures and numbers need not exactly match the archived fold-1 images.

## Dataset and repository structure

~~~text
physics-informed-cfd-surrogate/
├── Simulazione/                 # interactive GUI, generator, stored-scene viewer
├── Data/
│   ├── Dati_3_20251204/        # 15 original raw scenes across five presets
│   └── Dati_3_20251204_preprocessed/  # matching 15 prepared scenes
├── PIPN/
│   ├── model_pipn.py           # point encoder and field decoder
│   ├── data_pipn.py            # scene loading and observation sampling
│   ├── losses_pipn.py          # supervised and soft physics penalties
│   ├── cli_pipn.py             # training, statistics, and evaluation CLI
│   ├── viz_pipn.py             # pretrained inference and comparison plots
│   └── model_3/
│       ├── ckpts/              # five final fold checkpoints
│       ├── stats/              # five fold-specific normalization files
│       ├── splits/             # original full-dataset scene lists
│       ├── viz/                # full-test metrics and selected original PNGs
│       ├── logs/               # training logs
│       └── Figures_Cap_6*/    # archived analysis figures
├── preprocessing.py           # geometric feature generation
├── sanity_report.py            # numerical diagnostics
├── DATASET_DEMO.md             # exact mapping of the 15 included scenes
└── requirements.txt
~~~

Each raw demo scene includes CFD sample CSVs, masks, metadata, and numerical diagnostic files; each preprocessed scene includes CSVs, **features.npz**, masks, and metadata. Five final checkpoints and their fold-specific statistics are included, along with full-test metrics, training logs, and selected research plots. The **full 1,000-scene dataset is excluded**. Original split lists and archived full-test metrics remain as experiment records and cannot be used directly as a 15-scene training split. The simulator can generate new synthetic scenes, but this does not by itself reproduce the original experiment. See [DATASET_DEMO.md](DATASET_DEMO.md) for the subset inventory and scene mapping.

## Limitations

- The solver and surrogate are **2D**, use **synthetic** urban geometries, and target **stationary** field reconstruction; results do not establish accuracy on real-city or transient data.
- PIPN needs **sparse measurements of the target scene**. Its physics terms are **soft penalties**, not exact PDE enforcement.
- Only **15 representative scenes** accompany the repository; the full training set is absent, and end-to-end training reproducibility has not been verified here.
- There is **no measured end-to-end speedup benchmark** against the CFD simulator.
- Some historical analysis/viewer scripts retain assumptions about the original full-dataset layout. **simulate_view.py** now passes Python parsing and **--help**, but a full stored-scene rerun has not been verified.
- The GUI's 1,000-step check was functional only; its stationarity and density diagnostics did not pass.

## Academic context

Created by **Riccardo Pignatelli** for the **Master's thesis in Physics** at the **University of Milano-Bicocca**, academic year **2024/2025**. Supervisor: **Prof. Gabriele Gianini**. Co-supervisor: **Prof. Davide Chicco**.

The academic thesis documents and presentation are not included in this repository. No repository license has yet been selected.
