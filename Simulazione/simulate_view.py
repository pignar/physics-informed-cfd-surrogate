
r"""
simulate_view.py — Ricarica una scena (mask.npy + meta.json), riesegue la simulazione e visualizza
=================================================================================================

USO TIPICO
----------
python simulate_view.py --scene Esperimento_piazza/Simulazione_piazza_0010 --steps 8000
python simulate_view.py --scene Esperimento_piazza/Simulazione_piazza_0010 --steps 8000 --save-csv
python simulate_view.py --scene "Data/Dati_3_20251204/Dataset_piazza_20251204_163446_n200_steady_12000/Simulazione_piazza_0112" --steps 10000

- Visualizza: |u|, p=(rho-1)/3, Conc (solidi neri).
- Tasti: u=|u|, p=pressione, c=concentrazione, m=colormap, b=colorbar, s=screenshot, spazio=pause, q=quit, h=help
- Salva (se richiesto): internal.csv + boundary.csv (header a due righe), sanity.json, meta.json (con Ma/Re/Pe).
- Top/Bottom **free-slip** (shear-free) via apply_boundaries importata da data_generator.
- Concentrazione clampata ≥0 **solo** per output/plot (oltre all’eventuale stabilizzazione numerica interna).
"""

from __future__ import annotations
import argparse, json, time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt

# Importiamo tutto dal generatore (già con patch)
from data_generator import (
    equilibrium, macroscopic, collide, stream, bounce_back, apply_boundaries,
    update_scalar, export_for_training,
    _sanity_report as sanity_report
)

def load_scene(scene_dir: Path):
    mask = np.load(scene_dir / "mask.npy")
    barrier = (mask == 1)
    # Sorgente da meta.json se presente
    meta_path = scene_dir / "meta.json"
    src_xy = None
    u0 = 0.10; nu = 0.02; D = 0.010
    source_strength = 0.020; source_radius = 4; source_profile = "gaussian"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src = meta.get("source", {})
        if {"x","y"} <= set(src.keys()):
            src_xy = (float(src["x"]), float(src["y"]))
        sim = meta.get("sim", {})
        u0 = float(sim.get("u0", u0))
        nu = float(sim.get("nu", nu))
        D  = float(sim.get("D",  D))
        source_strength = float(src.get("strength", source_strength))
        source_radius   = int(src.get("radius", source_radius))
        source_profile  = str(src.get("profile", source_profile))
    else:
        # fallback: prova a inferire la sorgente dalla mask (valore 2)
        where2 = np.argwhere(mask == 2)
        if where2.size > 0:
            iy, ix = where2[0]
            NY, NX = mask.shape
            src_xy = (ix / max(1, NX-1), iy / max(1, NY-1))
    return mask, barrier, src_xy, u0, nu, D, source_strength, source_radius, source_profile

def print_help():
    print("\n[Controlli]  u=|u|, p=pressione, c=concentrazione")
    print("             m=colormap, b=colorbar, +=più freq, -=meno freq")
    print("             spazio=pause/play, s=screenshot, q=quit, h=help")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="Cartella scena (contiene mask.npy e meta.json)")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--u0", type=float, default=None, help="Override inlet speed (default: da meta.json)")
    ap.add_argument("--nu", type=float, default=None, help="Override viscosità (default: da meta.json)")
    ap.add_argument("--D", type=float, default=None, help="Override diffusività scalare (default: da meta.json)")
    ap.add_argument("--source-strength", type=float, default=None, help="Override massa sorgente/step")
    ap.add_argument("--source-radius", type=int, default=None, help="Override raggio sorgente (celle)")
    ap.add_argument("--source-profile", choices=["gaussian","top-hat"], default=None)
    ap.add_argument("--update-every", type=int, default=50)
    ap.add_argument("--save-csv", action="store_true", help="Scrive internal.csv e boundary.csv nella cartella scena")
    ap.add_argument("--ramp-steps", type=int, default=800, help="Step di rampa 0→u0 (0=off)")
    ap.add_argument("--sponge-w", type=int, default=None,
                help="Override larghezza sponge (default: da meta.json o max(30, NX//6))")
    ap.add_argument("--sponge-k", type=float, default=None,
                help="Override forza sponge (default: da meta.json o 0.75)")

    args = ap.parse_args()

    scene_dir = Path(args.scene)
    if not (scene_dir / "mask.npy").exists():
        raise FileNotFoundError("mask.npy non trovato nella cartella scena")
    mask, barrier, src_xy, u0_m, nu_m, D_m, src_str_m, src_rad_m, src_prof_m = load_scene(scene_dir)

    # Override da CLI se presenti
    u0 = u0_m if args.u0 is None else float(args.u0)
    nu = nu_m if args.nu is None else float(args.nu)
    D  = D_m  if args.D  is None else float(args.D)
    source_strength = src_str_m if args.source_strength is None else float(args.source_strength)
    source_radius   = src_rad_m if args.source_radius   is None else int(args.source_radius)
    source_profile  = src_prof_m if args.source_profile is None else str(args.source_profile)

    NY, NX = mask.shape
    if src_xy is None:
        # posiziona sorgente di fallback: metà tra left e primo ostacolo, centro verticale
        cols_with_solid = np.where(barrier.any(axis=0))[0]
        x = 0.10 if cols_with_solid.size == 0 else max(0.06, (cols_with_solid.min()/NX) - 0.05)
        x = min(x, 0.35)
        src_xy = (x, 0.5)
    sx = min(NX-1, max(0, int(round(src_xy[0] * NX))))
    sy = min(NY-1, max(0, int(round(src_xy[1] * NY))))
    # Sponge: prova a leggere da meta.json; altrimenti fallback; poi override CLI
    sponge_w_m = None
    sponge_k_m = None
    meta_from_disk = (scene_dir / "meta.json")
    if meta_from_disk.exists():
        try:
            _m = json.loads(meta_from_disk.read_text(encoding="utf-8"))
            if "sponge" in _m:
                sponge_w_m = int(_m["sponge"].get("width", 0)) or None
                sponge_k_m = float(_m["sponge"].get("k", 0.0)) or None
        except Exception:
            pass

    # fallback se non definiti
    sponge_w = sponge_w_m if sponge_w_m is not None else max(30, NX // 6)
    sponge_k = sponge_k_m if sponge_k_m is not None else 0.75

    # override da CLI (prevale sempre)
    if args.sponge_w is not None:
        sponge_w = int(args.sponge_w)
    if args.sponge_k is not None:
        sponge_k = float(args.sponge_k)

    # Stato iniziale LBM
    rho = np.ones((NY, NX), dtype=np.float64)
    ux  = np.zeros_like(rho); uy = np.zeros_like(rho)
    conc = np.zeros_like(rho)
    f = equilibrium(rho, ux, uy)
    omega = 1.0 / (3.0*nu + 0.5)

    # Visual
    plt.figure(figsize=(8,3.5))
    fig = plt.gcf()
    quit_requested = False
    ax = plt.gca()
    mode = "u"  # "u","p","c"
    paused = False
    cmap_i = 0
    CMAPS = ["viridis", "magma", "plasma", "inferno", "turbo"]
    show_cbar = True
    update_every = max(1, int(args.update_every))

    def mask_field(field):
        f = field.copy()
        f[barrier] = np.nan
        return f

    def compute_fields():
        U = np.sqrt(ux**2 + uy**2)
        p = (rho - 1.0)/3.0
        return U, p

    print_help()
    U0, p0 = compute_fields()
    field = mask_field(U0)
    cmap = plt.get_cmap(CMAPS[cmap_i]).copy(); cmap.set_bad('black')
    im = ax.imshow(field, origin="lower", cmap=cmap, interpolation='nearest')
    ax.contour(barrier, levels=[0.5], colors="white", linewidths=0.6)
    ax.plot([sx],[sy], 'o', ms=5, mfc='red', mec='white', mew=0.6, alpha=0.9)
    cbar = plt.colorbar(im, ax=ax) if show_cbar else None
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
    title = ax.set_title(f"{mode.upper()}  |  t=0/{args.steps}  |  every={update_every}")

    def update_image(tcur:int):
        U, p = compute_fields()
        if mode == "u":
            vis = U
        elif mode == "p":
            vis = p
        else:  # "c"
            vis = np.maximum(conc, 0.0)  # clamp SOLO per output/plot
        im.set_data(mask_field(vis))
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
        title.set_text(
            f"{mode.upper()} | t={tcur}/{args.steps} | every={update_every} | "
            f"{NX}x{NY} | u0={u0:.3f} nu={nu:.3f} D={D:.3f} | sponge w={sponge_w} k={sponge_k}"
        )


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
        elif event.key in ('u','p','c'):
            mode = event.key
        elif event.key == 's':
            png = scene_dir / f"screenshot_{int(time.time())}.png"
            plt.savefig(png, dpi=180); print(f"[screenshot] {png}")
        update_image(t)

    t = 0
    plt.connect('key_press_event', on_key)

    # Loop temporale 
    while plt.fignum_exists(fig.number) and not quit_requested:
        if t < args.steps:
            collide(f, omega)
            stream(f)
            bounce_back(f, barrier)
            # rampa d’ingresso: 0→u0 in args.ramp_steps
            u_in = u0 * (t / args.ramp_steps) if args.ramp_steps and args.ramp_steps > 0 else u0
            u_in = min(u_in, u0)
            apply_boundaries(f, u0=u_in, rho_out=1.0, sponge_w=sponge_w, sponge_k=sponge_k)  # free-slip + outlet + sponge
            rho, ux, uy = macroscopic(f, barrier)
            conc[:] = update_scalar(conc, ux, uy, barrier, D,
                                    (sx, sy), source_strength, source_radius,
                                    pulse=False, source_profile=source_profile)
            t += 1
            if (t % update_every) == 0:
                update_image(t); plt.pause(0.001)
        else:
            plt.pause(0.02)
        if t >= args.steps:
            break

    # Ultimo update
    update_image(t); plt.pause(0.001)

    # Sanity + warning
    rep, expected, checks = sanity_report(ux, uy, rho, conc, barrier, u0, nu, D)
    print("\n[Sanity]")
    print(json.dumps({"metrics": rep, "expected": expected, "checks": checks}, indent=2))
    if not checks["mach_ok"]:
        print(f"[WARN] Mach medio {rep['Ma_mean']:.3f} > {expected['Ma_mean_max']}")
    if not checks["div_ok"]:
        print(f"[WARN] Divergenza media {rep['div_abs_mean']:.3e} > {expected['div_abs_mean_max']}")
    rho_dev = max(abs(rep["rho"]["max"]-1.0), abs(rep["rho"]["min"]-1.0))
    if not checks["rho_ok"]:
        print(f"[WARN] Rho dev {rho_dev:.3f} > {expected['rho_deviation_max']}")

    # meta.json: aggiorna/aggiungi nondimensional
    meta_path = scene_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta.setdefault("sim", {})["u0"] = u0
    meta["sim"]["nu"] = nu
    meta["sim"]["D"]  = D
    meta["sim"]["ramp_steps"] = args.ramp_steps
    meta.setdefault("grid", {})["nx"] = NX
    meta["grid"]["ny"] = NY
    meta.setdefault("source", {})
    meta["source"]["x"] = float(src_xy[0]); meta["source"]["y"] = float(src_xy[1])
    meta["source"]["strength"] = float(source_strength)
    meta["source"]["radius"]   = int(source_radius)
    meta["source"]["profile"]  = str(source_profile)
    meta["nondimensional"] = {
        "Ma_mean": rep["Ma_mean"],
        "Re": rep["Re"],
        "Pe": rep["Pe"],
        "L_def": rep["L_def"],
        "Uref": rep["Uref"]
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # sanity.json
    (scene_dir / "sanity.json").write_text(
        json.dumps({"metrics": rep, "expected": expected, "checks": checks}, indent=2),
        encoding="utf-8"
    )

    # CSV (opzionale) — clamp Conc >= 0 SOLO in output
    if args.save_csv:
        p = (rho - 1.0)/3.0
        conc_out = np.maximum(conc, 0.0)
        export_for_training(scene_dir, ux, uy, p, conc_out, barrier, u0=u0)
        print(f"[save] CSV salvati in: {scene_dir}")

    print("\n[Done] Chiudi la finestra o premi 'q' per uscire.")
    plt.show()

if __name__ == "__main__":
    main()
