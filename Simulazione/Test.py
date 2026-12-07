"""
Test.py — Genera una scena random e la visualizza (interattivo) usando le utility di data_generator
==================================================================================================

COSA FA
-------
- Crea una geometria 2D “urbana” casuale (SOLO rettangoli) in base a un preset.
- Simula il flusso con LBM D2Q9 (inlet a u=(u0,0), outlet a pressione) + trasporto-diffusione di scalare passivo.
- Visualizza |u|, Ux, Uy, p=(rho-1)/3, Conc, vorticità con solidi neri (maschera).
- (Opzionale) salva scena (mask + meta), sanity.json e CSV (formato ML con header a due righe).

COMANDI TIPICI
--------------
# 0) Attivo venv : 
# PowerShell: .\\.venv\\Scripts\\Activate.ps1

# 1) Preview interattiva (senza salvataggi)
python Test.py --preset piazza --steps 8000

# 2) Salva scena + CSV
python Test.py --preset piazza --steps 8000 --save-dir Esperimento_preview --save-csv

TASTI
-----
u=|u|, x=Ux, y=Uy, p=pressione, c=concentrazione, v=vorticità
m=colormap, b=colorbar, +=più frequente, -=meno frequente,
spazio=pause/play, s=screenshot, q=quit, h=help

NOTE
----
- **Free-slip** su top/bottom (shear-free) è già nella apply_boundaries importata.
- **Clamp**: SOLO la **concentrazione** viene clampata a >=0 per OUTPUT/PLOT (non p o U).
- CSV: header a due righe con spazi sotto p e Conc, come richiesto dal parser ML.
"""

from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import matplotlib.pyplot as plt

# Importiamo TUTTE le utility/patche da data_generator
from data_generator import (
    PRESETS, set_seed,
    _place_obstacles, _place_source, _ensure_channel, save_mask_files,
    equilibrium, macroscopic, collide, stream, bounce_back, apply_boundaries,
    update_scalar, export_for_training,
    _sanity_report as sanity_report
)

# Parametri per stazionarietà (come in data_generator)
STEADY_WINDOW = 500          # numero massimo di step usati per std/mean
STEADY_THRESH = 1e-2         # soglia su max(std/mean)
STEADY_CHECK_EVERY = 200     # controlla ogni N step


def print_help():
    print("\n[Controlli]  u=|u|, x=Ux, y=Uy, p=pressione, c=concentrazione, v=vorticità")
    print("             m=colormap, b=colorbar, +=più frequente, -=meno frequente, spazio=pause, s=snapshot, q=quit, h=help")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(PRESETS.keys()))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--nx", type=int, default=200)
    ap.add_argument("--ny", type=int, default=80)
    ap.add_argument("--u0", type=float, default=0.06)
    ap.add_argument("--nu", type=float, default=0.025)
    ap.add_argument("--D", type=float, default=0.015)
    ap.add_argument("--source-strength", type=float, default=0.020)
    ap.add_argument("--source-radius", type=int, default=4)
    ap.add_argument("--source-profile", choices=["gaussian","top-hat"], default="gaussian")
    ap.add_argument("--obstacle-scale", type=float, default=1.2)
    ap.add_argument("--source-ymin", type=float, default=None)
    ap.add_argument("--source-ymax", type=float, default=None)
    ap.add_argument("--save-dir", type=str, default=None, help="Se impostata, salva scena, meta, sanity e (opz) CSV")
    ap.add_argument("--save-csv", action="store_true")
    ap.add_argument("--update-every", type=int, default=50, help="Aggiorna grafica ogni N step")
    ap.add_argument("--ramp-steps", type=int, default=1200, help="Step di rampa 0→u0 (0=off)")
    ap.add_argument("--sponge-w", type=int, default=None)
    ap.add_argument("--sponge-k", type=float, default=None)
    args = ap.parse_args()

    set_seed(args.seed)

    NX, NY = args.nx, args.ny
    # Parametri sponge con override da CLI
    sponge_w = args.sponge_w if args.sponge_w is not None else max(30, NX // 6)
    sponge_k = args.sponge_k if args.sponge_k is not None else 0.75
    cfg = PRESETS[args.preset]
    # Parametri sponge coerenti con data_generator v2
    # (larga e assorbente; verrà esclusa nel preprocessing CSV)

    # Banda verticale sorgente
    y_band = cfg.get("source_y_band", (0.15,0.85))
    if args.source_ymin is not None or args.source_ymax is not None:
        ymin = 0.15 if args.source_ymin is None else float(args.source_ymin)
        ymax = 0.85 if args.source_ymax is None else float(args.source_ymax)
        y_band = (ymin, ymax)

    # --- Geometria casuale (SOLO rettangoli) + corridoio fluido L→R ---
    tries = 0
    while True:
        tries += 1
        solid, obstacles = _place_obstacles(cfg, NY, NX, cfg["gap_min"], scale=args.obstacle_scale)
        if not _ensure_channel(solid, corridor_px=3):
            if tries > 200:
                raise RuntimeError("Impossibile creare un corridoio fluido")
            continue
        src_xy = _place_source(solid, cfg["source_clearance"], y_band=y_band)
        break

    barrier = solid.astype(bool)
    sx = min(NX-1, max(0, int(round(src_xy[0] * NX))))
    sy = min(NY-1, max(0, int(round(src_xy[1] * NY))))

    # --- Stato iniziale LBM ---
    rho = np.ones((NY,NX), dtype=np.float64)
    ux  = np.zeros_like(rho); uy = np.zeros_like(rho)
    conc   = np.zeros_like(rho)

    tau = 3.0*args.nu + 0.5
    omega = 1.0 / tau

    # --- STORICI per stazionarietà (come in data_generator) ---
    
    # medie bulk di |u| e c (ultimi 500 step)
    u_mean_hist = []
    c_mean_hist = []
    p_mean_hist = []

    # maschera "bulk": esclude 5% sx/dx e 3% top/bottom (solo fluido)
    xb = max(1, int(0.05 * NX))
    yb = max(1, int(0.03 * NY))
    bulk_mask = np.zeros((NY, NX), dtype=bool)
    bulk_mask[yb:NY - yb, xb:NX - xb] = True

    # buffer circolare per U, p, c punto-per-punto
    win = min(STEADY_WINDOW, args.steps)
    hist_U = np.zeros((win, NY, NX), dtype=np.float64)
    hist_p = np.zeros_like(hist_U)
    hist_c = np.zeros_like(hist_U)
    hist_count = 0      # step effettivamente riempiti (≤ win)
    hist_pos   = 0      # indice circolare di scrittura

    # valori finali di max std/mean sul dominio
    cv_U_max = float("nan")
    cv_p_max = float("nan")
    cv_c_max = float("nan")

    # per ricordare a che step ci siamo fermati (early stop o no)
    steps_done = args.steps


    f = equilibrium(rho, ux, uy)

    # --- Visual setup ---
    plt.figure(figsize=(8,3.5))
    fig = plt.gcf()
    quit_requested = False
    ax = plt.gca()
    mode = "u"  # "u","ux","uy","p","c","v"
    paused = False
    cmap_i = 0
    CMAPS = ["viridis", "magma", "plasma", "inferno", "turbo"]
    show_cbar = True
    update_every = max(1, int(args.update_every))

    def compute_fields():
        U = np.sqrt(ux**2 + uy**2)
        p = (rho - 1.0)/3.0
        # vorticità ω = ∂Uy/∂x - ∂Ux/∂y (differenze centrate)
        dUydx = np.zeros_like(ux); dUydx[:,1:-1] = (uy[:,2:] - uy[:,:-2])*0.5
        dUxdy = np.zeros_like(ux); dUxdy[1:-1,:] = (ux[2:,:] - ux[:-2,:])*0.5
        vort = dUydx - dUxdy
        return U, p, vort

    def mask_field(field):
        f = field.copy()
        f[barrier] = np.nan    # solidi neri
        return f

    print_help()
    U0, p0, vort0 = compute_fields()
    field = mask_field(U0)
    cmap = plt.get_cmap(CMAPS[cmap_i]).copy(); cmap.set_bad('black')
    im = ax.imshow(field, origin="lower", cmap=cmap, interpolation='nearest')
    ax.contour(barrier, levels=[0.5], colors="white", linewidths=0.6)
    src_dot = ax.plot([sx],[sy], 'o', ms=5, mfc='red', mec='white', mew=0.6, alpha=0.9)[0]
    cbar = plt.colorbar(im, ax=ax) if show_cbar else None
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
    title = ax.set_title(f"{mode.upper()}  |  t=0/{args.steps}  |  every={update_every}")

    def update_image(tcur: int):
        U, p, vort = compute_fields()
        if mode == "u":
            vis = U
        elif mode == "ux":
            vis = ux
        elif mode == "uy":
            vis = uy
        elif mode == "p":
            vis = p
        elif mode == "c":
            # SOLO per output/plot: clamp concentrazione a >= 0
            vis = np.maximum(conc, 0.0)
        else:
            vis = vort
        im.set_data(mask_field(vis))
        # ricalcola limiti colormap e colorbar solo ogni "update_every" step
        if (tcur % update_every) == 0:
            arr = im.get_array()
            arr = np.ma.filled(arr, np.nan) if np.ma.isMaskedArray(arr) else arr
            finite = np.isfinite(arr)
            if np.any(finite):
                vmin = float(np.nanpercentile(arr[finite], 2))
                vmax = float(np.nanpercentile(arr[finite], 98))
                if vmin == vmax:
                    vmin -= 1e-9; vmax += 1e-9
                im.set_clim(vmin, vmax)
            if show_cbar and cbar is not None:
                cbar.mappable = im
                cbar.update_normal(im)

        title.set_text(f"{mode.upper()}  |  t={tcur}/{args.steps}  |  every={update_every}")

    def on_key(event):
        nonlocal mode, paused, cmap_i, show_cbar, cbar, update_every, quit_requested
        if event.key == 'q':
            quit_requested = True
            plt.close(fig); return
        elif event.key == ' ':
            paused = not paused
        elif event.key == 'h':
            print_help()
        elif event.key == 'm':
            cmap_i = (cmap_i + 1) % len(CMAPS)
            cm = plt.get_cmap(CMAPS[cmap_i]).copy(); cm.set_bad('black')
            im.set_cmap(cm)
        elif event.key == 'b':
            show_cbar = not show_cbar
            if show_cbar and cbar is None:
                cbar = plt.colorbar(im, ax=ax)
            elif (not show_cbar) and cbar is not None:
                cbar.remove(); cbar = None
        elif event.key == '+':
            update_every = max(1, update_every//2)
        elif event.key == '-':
            update_every = min(100, update_every*2)
        elif event.key in ('u','x','y','p','c','v'):
            mode_map = {'u':'u','x':'ux','y':'uy','p':'p','c':'c','v':'v'}
            mode = mode_map[event.key]
        elif event.key == 's':
            out = Path(args.save_dir or "."); out.mkdir(parents=True, exist_ok=True)
            png = out / f"screenshot_{int(time.time())}.png"
            plt.savefig(png, dpi=180); print(f"[screenshot] {png}")
        update_image(t)

    t = 0
    plt.connect('key_press_event', on_key)

    # --- Loop temporale ---
    while plt.fignum_exists(fig.number) and not quit_requested:
        if t < args.steps:
            # collide → stream → bounce-back → BC (free-slip top/bottom + inlet/outlet) → macro → scalare
            collide(f, omega)
            stream(f)
            bounce_back(f, barrier)

            # rampa d’ingresso: 0→u0 in args.ramp_steps
            u_in = args.u0 * (t / args.ramp_steps) if args.ramp_steps and args.ramp_steps > 0 else args.u0
            u_in = min(u_in, args.u0)
            apply_boundaries(f, u0=u_in, rho_out=1.0,
                             sponge_w=sponge_w, sponge_k=sponge_k)

            # macro
            rho, ux, uy = macroscopic(f, barrier)

            # scalare passivo
            conc[:] = update_scalar(conc, ux, uy, barrier, args.D,
                                    (sx, sy), args.source_strength, args.source_radius,
                                    pulse=False, source_profile=args.source_profile)

            # ======= aggiornamento stazionarietà =======
            fluid = ~barrier
            bulk = bulk_mask & fluid

            U = np.sqrt(ux**2 + uy**2)
            p = (rho - 1.0) / 3.0

            # medie bulk di U, c e p (per delta/std sulle medie)
            if np.any(bulk):
                u_mean_hist.append(float(np.nanmean(U[bulk])))
                c_mean_hist.append(float(np.nanmean(conc[bulk])))
                p_mean_hist.append(float(np.nanmean(p[bulk])))
            else:
                u_mean_hist.append(float(np.nanmean(U[fluid])))
                c_mean_hist.append(float(np.nanmean(conc[fluid])))
                p_mean_hist.append(float(np.nanmean(p[fluid])))

            if len(u_mean_hist) > 500:
                u_mean_hist.pop(0)
                c_mean_hist.pop(0)
                p_mean_hist.pop(0)


            # riempi buffer circolare U,p,c punto-per-punto
            hist_U[hist_pos] = U
            hist_p[hist_pos] = p
            hist_c[hist_pos] = conc
            hist_pos = (hist_pos + 1) % win
            hist_count = min(hist_count + 1, win)

            # === early stopping: controlla ogni STEADY_CHECK_EVERY step ===
            if (hist_count == win
                and (t + 1) >= max(args.ramp_steps, win)
                and ((t + 1) % STEADY_CHECK_EVERY) == 0):

                # usiamo gli ultimi 'win' step dal buffer (già circolare)
                U_hist = hist_U
                p_hist = hist_p
                c_hist = hist_c

                U_mean = U_hist.mean(axis=0)
                U_std  = U_hist.std(axis=0)
                p_mean = p_hist.mean(axis=0)
                p_std  = p_hist.std(axis=0)
                c_mean = c_hist.mean(axis=0)
                c_std  = c_hist.std(axis=0)

                eps = 1e-12
                cv_U = np.zeros_like(U_mean)
                cv_p = np.zeros_like(p_mean)
                cv_c = np.zeros_like(c_mean)

                cv_U[fluid] = U_std[fluid] / (np.abs(U_mean[fluid]) + eps)
                cv_p[fluid] = p_std[fluid] / (np.abs(p_mean[fluid]) + eps)
                cv_c[fluid] = c_std[fluid] / (np.abs(c_mean[fluid]) + eps)

                # valori solo sui punti fluidi e finiti
                vals_U = cv_U[fluid]; vals_U = vals_U[np.isfinite(vals_U)]
                vals_p = cv_p[fluid]; vals_p = vals_p[np.isfinite(vals_p)]
                vals_c = cv_c[fluid]; vals_c = vals_c[np.isfinite(vals_c)]

                if vals_U.size > 0:
                    cv_U_max_tmp = float(np.nanmax(vals_U))
                    cv_U_p99_tmp = float(np.nanpercentile(vals_U, 99.0))
                else:
                    cv_U_max_tmp = cv_U_p99_tmp = float("nan")

                if vals_p.size > 0:
                    cv_p_max_tmp = float(np.nanmax(vals_p))
                    cv_p_p99_tmp = float(np.nanpercentile(vals_p, 99.0))
                else:
                    cv_p_max_tmp = cv_p_p99_tmp = float("nan")

                if vals_c.size > 0:
                    cv_c_max_tmp = float(np.nanmax(vals_c))
                    cv_c_p99_tmp = float(np.nanpercentile(vals_c, 99.0))
                else:
                    cv_c_max_tmp = cv_c_p99_tmp = float("nan")

                print(
                    f"[SteadyCheck] t={t+1}  p99 std/mean -> "
                    f"U={cv_U_p99_tmp:.3e}, p={cv_p_p99_tmp:.3e}, c={cv_c_p99_tmp:.3e}  "
                    f"(max: U={cv_U_max_tmp:.3e}, p={cv_p_max_tmp:.3e}, c={cv_c_max_tmp:.3e})"
                )

                # se il 99% dei punti è molto stabile → early stop
                if (cv_U_p99_tmp < STEADY_THRESH
                    and cv_p_p99_tmp < STEADY_THRESH
                    and cv_c_p99_tmp < STEADY_THRESH):
                    steps_done = t + 1
                    cv_U_max, cv_p_max, cv_c_max = cv_U_max_tmp, cv_p_max_tmp, cv_c_max_tmp
                    print(
                        f"[SteadyCheck] EARLY STOP a t={steps_done}: "
                        f"p99 std/mean (U,p,c) = ({cv_U_p99_tmp:.3e}, {cv_p_p99_tmp:.3e}, {cv_c_p99_tmp:.3e}) "
                        f"(max= {cv_U_max:.3e}, {cv_p_max:.3e}, {cv_c_max:.3e})"
                    )
                    # ultimo refresh e uscita dal loop
                    update_image(steps_done)
                    plt.pause(0.001)
                    break


            # avanzamento tempo + update grafico
            t += 1
            if (t % update_every) == 0:
                update_image(t); plt.pause(0.001)

        else:
            # finito → resta in pausa finché chiudi
            plt.pause(0.02)
        if t >= args.steps:
            break

    # un ultimo update
    update_image(t); plt.pause(0.001)

    # ====== METRICHE DI STAZIONARIETÀ (come data_generator.run_simulation) ======
    def _delta_std_last(arr):
        if len(arr) == 0:
            return float("nan"), float("nan")
        last = arr[-1]
        ref  = arr[0] if len(arr) < 500 else arr[-500]
        delta = abs(last - ref)
        std   = float(np.std(arr[-min(500, len(arr)):], ddof=0))
        return float(delta), float(std)

    # bulk time series (U, C, P)
    delta_u, std_u = _delta_std_last(u_mean_hist)
    delta_c, std_c = _delta_std_last(c_mean_hist)
    delta_p, std_p = _delta_std_last(p_mean_hist)

    # === calcolo cv_U, cv_p, cv_c per ogni cella sugli ultimi step ===
    cv_U = np.full((NY, NX), np.nan, dtype=np.float64)
    cv_p = np.full((NY, NX), np.nan, dtype=np.float64)
    cv_c = np.full((NY, NX), np.nan, dtype=np.float64)

    used = 0  # numero di step usati per le mappe cv

    # medie spaziali dei CV (solo punti fluidi)
    cv_U_mean = float("nan")
    cv_p_mean = float("nan")
    cv_c_mean = float("nan")

    # p99 spaziali dei CV (solo punti fluidi)
    cv_U_p99 = float("nan")
    cv_p_p99 = float("nan")
    cv_c_p99 = float("nan")


    if hist_count >= 2:
        # se la finestra non è piena usiamo solo gli step realmente riempiti
        if hist_count < win:
            U_hist = hist_U[:hist_count]
            p_hist = hist_p[:hist_count]
            c_hist = hist_c[:hist_count]
            used = hist_count
        else:
            U_hist = hist_U
            p_hist = hist_p
            c_hist = hist_c
            used = win

        U_mean = U_hist.mean(axis=0)
        U_std  = U_hist.std(axis=0)
        p_mean = p_hist.mean(axis=0)
        p_std  = p_hist.std(axis=0)
        c_mean = c_hist.mean(axis=0)
        c_std  = c_hist.std(axis=0)

        eps = 1e-12
        fluid = ~barrier

        cv_U = np.zeros_like(U_mean)
        cv_p = np.zeros_like(p_mean)
        cv_c = np.zeros_like(c_mean)

        cv_U[fluid] = U_std[fluid] / (np.abs(U_mean[fluid]) + eps)
        cv_p[fluid] = p_std[fluid] / (np.abs(p_mean[fluid]) + eps)
        cv_c[fluid] = c_std[fluid] / (np.abs(c_mean[fluid]) + eps)

        cv_U_max = float(np.nanmax(cv_U[fluid])) if np.any(fluid) else float("nan")
        cv_p_max = float(np.nanmax(cv_p[fluid])) if np.any(fluid) else float("nan")
        cv_c_max = float(np.nanmax(cv_c[fluid])) if np.any(fluid) else float("nan")

        if np.any(fluid):
            cv_U_mean = float(np.nanmean(cv_U[fluid]))
            cv_p_mean = float(np.nanmean(cv_p[fluid]))
            cv_c_mean = float(np.nanmean(cv_c[fluid]))

        if np.any(fluid):
            vals_U = cv_U[fluid]; vals_U = vals_U[np.isfinite(vals_U)]
            vals_p = cv_p[fluid]; vals_p = vals_p[np.isfinite(vals_p)]
            vals_c = cv_c[fluid]; vals_c = vals_c[np.isfinite(vals_c)]

            cv_U_p99 = float(np.nanpercentile(vals_U, 99.0)) if vals_U.size > 0 else float("nan")
            cv_p_p99 = float(np.nanpercentile(vals_p, 99.0)) if vals_p.size > 0 else float("nan")
            cv_c_p99 = float(np.nanpercentile(vals_c, 99.0)) if vals_c.size > 0 else float("nan")

        print(f"[SteadyCheck] max std/mean U sugli ultimi {used} step: {cv_U_max:.3e}")
        print(f"[SteadyCheck] max std/mean p sugli ultimi {used} step: {cv_p_max:.3e}")
        print(f"[SteadyCheck] max std/mean c sugli ultimi {used} step: {cv_c_max:.3e}")
        print(f"[SteadyCheck] p99 std/mean U sugli ultimi {used} step: {cv_U_p99:.3e}")
        print(f"[SteadyCheck] p99 std/mean p sugli ultimi {used} step: {cv_p_p99:.3e}")
        print(f"[SteadyCheck] p99 std/mean c sugli ultimi {used} step: {cv_c_p99:.3e}")

    else:
        cv_U_max = cv_p_max = cv_c_max = float("nan")
        print("[SteadyCheck] meno di 2 step utili: non posso calcolare std/mean sui campi")

    # stampa riassunto stazionarietà (bulk + locali)
    print("\n[Stazionarietà] (ultimi ~500 step)")
    print(f"  U_bulk_delta_500 = {delta_u:.3e},  U_bulk_std_500 = {std_u:.3e}")
    print(f"  C_bulk_delta_500 = {delta_c:.3e},  C_bulk_std_500 = {std_c:.3e}")
    print(f"  P_bulk_delta_500 = {delta_p:.3e},  P_bulk_std_500 = {std_p:.3e}")
    print(f"  U_max_std_over_mean_500   = {cv_U_max:.3e}")
    print(f"  p_max_std_over_mean_500   = {cv_p_max:.3e}")
    print(f"  C_max_std_over_mean_500   = {cv_c_max:.3e}")
    print(f"  U_p99_std_over_mean_500   = {cv_U_p99:.3e}")
    print(f"  p_p99_std_over_mean_500   = {cv_p_p99:.3e}")
    print(f"  C_p99_std_over_mean_500   = {cv_c_p99:.3e}")
    print(f"  U_mean_std_over_mean_500  = {cv_U_mean:.3e}")
    print(f"  p_mean_std_over_mean_500  = {cv_p_mean:.3e}")
    print(f"  C_mean_std_over_mean_500  = {cv_c_mean:.3e}")

    steady_ok_all = (
        (cv_U_p99 < STEADY_THRESH) and
        (cv_p_p99 < STEADY_THRESH) and
        (cv_c_p99 < STEADY_THRESH)
    )

    print(f"  soglia = {STEADY_THRESH:.1e}, steady_ok_all = {steady_ok_all}")
    print(f"  steps_effettivi = {steps_done}/{args.steps}")

    # --- Heatmap cv_U, cv_p, cv_c sugli ultimi step salvati ---
    if hist_count >= 2 and args.save_dir is not None:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        fluid = ~barrier

        def _save_cv_field(cv_map: np.ndarray, name: str):
            arr = cv_map.copy()
            arr[~fluid] = np.nan

            # salva .npy
            np.save(out_dir / f"cv_{name}.npy", arr)

            # salva PNG con una colormap ragionevole (percentile 99.5)
            fig, ax = plt.subplots()
            if np.any(fluid):
                vmax = float(np.nanpercentile(arr[fluid], 99.5))
            else:
                vmax = 1e-1
            im = ax.imshow(arr, origin="lower", cmap="plasma", vmax=vmax)
            fig.colorbar(im, ax=ax, label=f"CV {name}")
            ax.set_title(f"Stazionarietà: CV {name} (max={np.nanmax(cv_map):.3e}, passi={used})")
            fig.savefig(out_dir / f"cv_{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        def _save_cv_hist(cv_map: np.ndarray, name: str):
            vals = cv_map[fluid]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return

            fig, ax = plt.subplots()
            ax.hist(vals.ravel(), bins=80, log=True)
            ax.set_xlabel(f"CV {name} (std/mean)")
            ax.set_ylabel("conteggio (log)")
            ax.set_title(f"Istogramma CV {name} (N={vals.size})")
            fig.savefig(out_dir / f"cv_{name}_hist.png", dpi=150, bbox_inches="tight")
            plt.close(fig)


        _save_cv_field(cv_U, "U")
        _save_cv_field(cv_p, "p")
        _save_cv_field(cv_c, "C")

        _save_cv_hist(cv_U, "U")
        _save_cv_hist(cv_p, "p")
        _save_cv_hist(cv_c, "C")

        print(f"[cv] Heatmap std/mean + istogrammi salvati in: {out_dir}")


    # --- Sanity report a fine simulazione ---
    p = (rho - 1.0)/3.0
    rep, expected, checks = sanity_report(ux, uy, rho, conc, barrier, args.u0, args.nu, args.D)

    # AGGIUNGIAMO LA SEZIONE STATIONARITY AL SANITY REPORT
    rep.update({
        "stationarity": {
            "U_bulk_delta_500": float(delta_u),
            "U_bulk_std_500":   float(std_u),
            "C_bulk_delta_500": float(delta_c),
            "C_bulk_std_500":   float(std_c),
            "P_bulk_delta_500": float(delta_p),
            "P_bulk_std_500":   float(std_p),
            "U_max_std_over_mean_500": float(cv_U_max),
            "p_max_std_over_mean_500": float(cv_p_max),
            "C_max_std_over_mean_500": float(cv_c_max),
            "U_mean_std_over_mean_500": float(cv_U_mean),
            "p_mean_std_over_mean_500": float(cv_p_mean),
            "C_mean_std_over_mean_500": float(cv_c_mean),
            "U_p99_std_over_mean_500": float(cv_U_p99),
            "p_p99_std_over_mean_500": float(cv_p_p99),
            "C_p99_std_over_mean_500": float(cv_c_p99),
            "steady_threshold": float(STEADY_THRESH),
            "steady_ok_all": bool(steady_ok_all),
            "steps_done": int(steps_done),
            "steps_target": int(args.steps)
        }
    })


    print("\n[Sanity]")
    print(json.dumps({"metrics": rep, "expected": expected, "checks": checks}, indent=2))

    if not checks["mach_ok"]:
        print(f"[WARN] Mach medio {rep['Ma_mean']:.3f} > {expected['Ma_mean_max']}")
    if not checks["div_ok"]:
        print(f"[WARN] Divergenza media {rep['div_abs_mean']:.3e} > {expected['div_abs_mean_max']}")
    rho_dev = max(abs(rep["rho"]["max"]-1.0), abs(rep["rho"]["min"]-1.0))
    if not checks["rho_ok"]:
        print(f"[WARN] Rho dev {rho_dev:.3f} > {expected['rho_deviation_max']}")

    # --- Salvataggi opzionali ---
    if args.save_dir is not None:
        out_dir = Path(args.save_dir); out_dir.mkdir(parents=True, exist_ok=True)

        # mask.npy/png
        save_mask_files(out_dir, solid, src_xy)

        # meta.json (arricchito con nondimensional + profilo sorgente)
        meta = {
            "scene_id": f"{args.preset}_preview",
            "preset": args.preset,
            "seed": args.seed,
            "domain": [1.0, 1.0],
            "obstacles": obstacles,
            "source": {"x": float(src_xy[0]), "y": float(src_xy[1]),
                       "strength": args.source_strength, "radius": args.source_radius,
                       "profile": args.source_profile},
            "sim": {"steps": args.steps, "u0": args.u0, "nu": args.nu, "D": args.D, "ramp_steps": args.ramp_steps},
            "grid": {"nx": NX, "ny": NY},
            "sponge": {"width": int(sponge_w), "k": float(sponge_k)},
            "nondimensional": {
                "Ma_mean": rep["Ma_mean"],
                "Re": rep["Re"],
                "Pe": rep["Pe"],
                "L_def": rep["L_def"],
                "Uref": rep["Uref"]
            }
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # sanity.json
        (out_dir / "sanity.json").write_text(
            json.dumps({"metrics": rep, "expected": expected, "checks": checks}, indent=2),
            encoding="utf-8"
        )

        if args.save_csv:
            # SOLO per output: clamp concentrazione ≥ 0
            conc_out = np.maximum(conc, 0.0)
            export_for_training(out_dir, ux, uy, p, conc_out, barrier, u0=args.u0)
            print(f"[save] CSV salvati in: {out_dir}")

    print("\n[Done] Chiudi la finestra o premi 'q' per uscire.")
    plt.show()

if __name__ == "__main__":
    main()
