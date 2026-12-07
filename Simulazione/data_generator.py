# data_generator.py — Generatore + simulatore headless (LBM + scalare) per dataset ML
# ================================================================================

"""
CHE COSA FA (in breve)
- Crea N scene 2D “urbane” casuali secondo un *preset* (edifici = rettangoli con rotazioni/scale).
- Simula il flusso con LBM D2Q9 (inlet a velocità costante u0, outlet a pressione) + trasporto-diffusione di scalare passivo.
- Salva per ogni scena: geometria (mask.npy/png, meta.json) e dati per ML (internal.csv, boundary.csv con header a 2 righe con spazi in p/Conc).

COME FUNZIONA
1) Geometria: posiziona rettangoli senza sovrapporsi (gap minimo), verificando un corridoio fluido sinistra→destra.
2) Sorgente: a sinistra del primo ostacolo (con margine) e dentro una fascia verticale (default 0.15–0.85) per evitare top/bottom.
3) LBM: ad ogni passo → collide → stream → bounce-back (solidi) → condizioni al contorno (inlet u0, outlet pressione) → macro.
4) Scalare: advezione upwind + diffusione; sorgente su disco (profilo gaussian/top-hat) normalizzata alla massa totale per passo.
5) Export: CSV con colonne region,x,y,Ux,Uy,p,Conc e **header su due righe** con spazi sotto p/Conc.

VARIABILI FONDAMENTALI (CLI)
- --preset {centro_citta,piazza,periferia_viali,canyon_stradale,industriale_sparse}
- --n INT, --out PATH, --steps INT, --nx INT, --ny INT
- --u0 FLOAT (velocità ingresso), --nu FLOAT (τ = 3*nu + 0.5), --D FLOAT (diffusività scalare)
- --source-strength FLOAT (massa totale per passo), --source-radius INT, --source-profile {gaussian,top-hat}
- --source-ymin/--source-ymax FLOAT (banda verticale [0-1] per la sorgente), --obstacle-scale FLOAT, --seed INT

PRESET (cosa rappresentano)
- centro_citta: molti edifici compatti, strade strette; plume tortuoso e ricircoli.
- piazza: edifici attorno, vuoto centrale; la scia si allarga nell’area libera.
- periferia_viali: pochi edifici grandi e distanziati; canali ampi e flusso più pulito.
- canyon_stradale: due quinte verticali tipo canyon; plume canalizzato e confinato.
- industriale_sparse: ostacoli grandi e più radi (rettangoli), scie pulite dietro i singoli oggetti.

ESEMPI DI LANCIO
# 50 scene “piazza”, edifici +30%, sorgente centrata verticalmente
python data_generator.py --preset piazza --n 50 --out Esperimento_piazza \
  --steps 6000 --obstacle-scale 1.3 --source-profile gaussian --source-radius 4 \
  --source-ymin 0.2 --source-ymax 0.8

# 30 scene “canyon” con plume uniforme e simulazione più lunga
python data_generator.py --preset canyon_stradale --n 30 --out Esperimento_canyon \
  --steps 10000 --source-profile top-hat --source-radius 6
"""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# PRESETS URBANI (SOLO RETTANGOLI)
# ----------------------------
PRESETS: Dict[str, dict] = {
    "centro_citta": {
        "n_obs_min": 5, "n_obs_max": 12,
        "rect_prob": 1.0,
        "rect_w": (0.04, 0.12), "rect_h": (0.04, 0.12), "theta_max_deg": 10.0,
        "gap_min": 0.08,
        "topbot_clearance": 0.08,
        "source_clearance": 0.03,
        "source_y_band": (0.15, 0.85)
    },
    "piazza": {
        "n_obs_min": 4, "n_obs_max": 8,
        "rect_prob": 1.0,
        "rect_w": (0.06, 0.17), "rect_h": (0.06, 0.17), "theta_max_deg": 15.0,
        "gap_min": 0.08,
        "topbot_clearance": 0.08,
        "source_clearance": 0.03,
        "reserve_central_void": (0.40, 0.60),
        "source_y_band": (0.15, 0.85)
    },
    "periferia_viali": {
        "n_obs_min": 2, "n_obs_max": 6,
        "rect_prob": 1.0,
        "rect_w": (0.09, 0.23), "rect_h": (0.09, 0.23), "theta_max_deg": 8.0,
        "gap_min": 0.08,
        "topbot_clearance": 0.08,
        "source_clearance": 0.04,
        "source_y_band": (0.15, 0.85)
    },
    "canyon_stradale": {
        "n_obs_min": 2, "n_obs_max": 2,
        "rect_prob": 1.0,
        "rect_w": (0.02, 0.04), "rect_h": (0.45, 0.70), "theta_max_deg": 5.0,
        "gap_min": 0.08,
        "topbot_clearance": 0.10,
        "source_clearance": 0.03,
        "source_y_band": (0.15, 0.85)
    },
    "industriale_sparse": {
        "n_obs_min": 2, "n_obs_max": 5,
        "rect_prob": 1.0,
        "rect_w": (0.12, 0.28), "rect_h": (0.10, 0.24), "theta_max_deg": 20.0,
        "gap_min": 0.08,
        "topbot_clearance": 0.08,
        "source_clearance": 0.05,
        "source_y_band": (0.15, 0.85)
    }
}

# ----------------------------
# RNG, MORFOLOGIA
# ----------------------------
def set_seed(seed: Optional[int]):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

def _dilate_binary(mask_bool: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0: return mask_bool
    out = mask_bool.copy()
    H, W = out.shape
    for _ in range(radius_px):
        pad = np.pad(out, 1, mode="edge")
        out = (
            pad[1:-1,1:-1] | pad[ :-2,1:-1] | pad[2:  ,1:-1] |
            pad[1:-1, :-2] | pad[1:-1,2:  ] |
            pad[ :-2, :-2] | pad[ :-2,2:  ] | pad[2:  , :-2] | pad[2:  ,2:  ]
        )
    return out

def _bfs_left_to_right(free_bool: np.ndarray) -> bool:
    H, W = free_bool.shape
    from collections import deque
    q = deque()
    seen = np.zeros_like(free_bool, dtype=bool)
    for y in range(H):
        if free_bool[y,0]:
            q.append((y,0)); seen[y,0] = True
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    while q:
        y,x = q.popleft()
        if x == W-1:
            return True
        for dy,dx in dirs:
            ny, nx = y+dy, x+dx
            if 0 <= ny < H and 0 <= nx < W and free_bool[ny,nx] and not seen[ny,nx]:
                seen[ny,nx] = True
                q.append((ny,nx))
    return False

def _draw_rect(mask_solid: np.ndarray, cx: float, cy: float, w: float, h: float, theta_rad: float):
    H, W = mask_solid.shape
    yy, xx = np.mgrid[0:H, 0:W]
    X = (xx + 0.5) / W
    Y = (yy + 0.5) / H
    c, s = math.cos(-theta_rad), math.sin(-theta_rad)
    Xr = (X - cx) * c - (Y - cy) * s
    Yr = (X - cx) * s + (Y - cy) * c
    inside = (np.abs(Xr) <= w/2) & (np.abs(Yr) <= h/2)
    mask_solid[inside] = 1

def _place_obstacles(preset_cfg: dict, H: int, W: int, gap_min: float, scale: float = 1.0, max_tries:int=300):
    gap_px = max(1, int(round(gap_min * min(H,W))))
    topbot_clear = float(preset_cfg.get("topbot_clearance", 0.08))
    n_obs = random.randint(preset_cfg["n_obs_min"], preset_cfg["n_obs_max"])
    theta_max = math.radians(preset_cfg["theta_max_deg"])
    rect_w_min, rect_w_max = preset_cfg["rect_w"]
    rect_h_min, rect_h_max = preset_cfg["rect_h"]
    rect_w_min *= scale; rect_w_max *= scale
    rect_h_min *= scale; rect_h_max *= scale

    mask_solid = np.zeros((H,W), dtype=np.uint8)
    occ = np.zeros((H,W), dtype=bool)
    placed = []
    tries = 0
    while len(placed) < n_obs and tries < max_tries:
        tries += 1
        # Buffer fisso a destra: non posizionare ostacoli oltre l'85% della larghezza
        x_max_buf = 0.80
        cx = random.uniform(0.10, x_max_buf)
        cy = random.uniform(0.08, 0.92)
        temp = np.zeros_like(mask_solid)

        w = random.uniform(rect_w_min, rect_w_max)
        h = random.uniform(rect_h_min, rect_h_max)
        th = random.uniform(-theta_max, theta_max)
        # vincolo orizzontale (gap_min) e verticale (gap_min + topbot_clearance)
        if not (
            (w/2 + gap_min) < cx < (x_max_buf - (w/2 + gap_min))
            and
            (h/2 + gap_min + topbot_clear) < cy < (1 - (h/2 + gap_min + topbot_clear))
        ):
            continue
        _draw_rect(temp, cx, cy, w, h, th)

        inflated = _dilate_binary(temp.astype(bool), gap_px)
        if np.any(occ & inflated):
            continue
        mask_solid[temp.astype(bool)] = 1
        occ = occ | inflated
        placed.append({"type":"rect","cx":cx,"cy":cy,"w":w,"h":h,"theta_deg":math.degrees(th)})
    return mask_solid, placed

def _place_source(mask_solid: np.ndarray, clearance: float, y_band=(0.15,0.85)) -> Tuple[float,float]:
    H, W = mask_solid.shape
    clear_px = max(1, int(round(clearance * min(H,W))))
    cols_with_solid = np.where(mask_solid.any(axis=0))[0]
    if cols_with_solid.size > 0:
        j_first = int(cols_with_solid.min())
        x_max = max(0.06, (j_first / W) - 0.05)
        x_max = min(x_max, 0.35)
    else:
        x_max = 0.30
    x_min = 0.04
    y_min, y_max = float(y_band[0]), float(y_band[1])
    y_min = max(0.05, min(0.95, y_min)); y_max = max(y_min+0.05, min(0.95, y_max))

    for _ in range(400):
        x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(y_min, y_max)
        ix = min(W-1, max(0, int(x * W)))
        iy = min(H-1, max(0, int(y * H)))
        y0 = max(0, iy-clear_px); y1 = min(H, iy+clear_px+1)
        x0 = max(0, ix-clear_px); x1 = min(W, ix+clear_px+1)
        if np.all(mask_solid[y0:y1, x0:x1] == 0):
            return (x,y)
    return (min(0.10, x_max-0.02), (y_min+y_max)/2.0)

def _ensure_channel(mask_solid: np.ndarray, corridor_px: int=3) -> bool:
    inflated = _dilate_binary(mask_solid.astype(bool), corridor_px)
    free = ~inflated
    return _bfs_left_to_right(free)

def save_mask_files(scene_dir: Path, mask_solid: np.ndarray, src_xy: Tuple[float,float]):
    H,W = mask_solid.shape
    out = mask_solid.copy()
    sx, sy = src_xy
    ix = min(W-1, max(0, int(round(sx * W))))
    iy = min(H-1, max(0, int(round(sy * H))))
    out[iy, ix] = 2
    np.save(scene_dir / "mask.npy", out)
    try:
        plt.imsave(scene_dir / "mask.png", out, cmap="gray", vmin=0, vmax=2)
    except Exception:
        pass

# ----------------------------
# LBM D2Q9 + utilities
# ----------------------------
E  = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]], dtype=np.int32)
EX = E[:,0]; EY = E[:,1]
WQ = np.array([4/9,1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36], dtype=np.float64)

def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    NY, NX = ux.shape
    u2 = ux**2 + uy**2
    eu = np.empty((9, NY, NX), dtype=np.float64)
    for i in range(9):
        eu[i] = EX[i]*ux + EY[i]*uy
    feq = WQ[:,None,None] * rho[None,:,:] * (1.0 + 3.0*eu + 4.5*eu**2 - 1.5*u2)
    return feq

def macroscopic(f: np.ndarray, barrier: np.ndarray):
    rho = f.sum(axis=0)
    rho_safe = np.where(rho<=0, 1e-12, rho)
    ux = (f[1] + f[5] + f[8] - (f[3] + f[6] + f[7])) / rho_safe
    uy = (f[2] + f[5] + f[6] - (f[4] + f[7] + f[8])) / rho_safe
    ux[barrier] = 0.0; uy[barrier] = 0.0
    return rho, ux, uy

def collide(f: np.ndarray, omega: float):
    rho, ux, uy = macroscopic(f, barrier=np.zeros_like(f[0], dtype=bool))
    feq = equilibrium(rho, ux, uy)
    f[:] = (1.0 - omega) * f + omega * feq
    return rho, ux, uy

def stream(f: np.ndarray):
    f[1] = np.roll(f[1], +1, axis=1)
    f[3] = np.roll(f[3], -1, axis=1)
    f[2] = np.roll(f[2], +1, axis=0)
    f[4] = np.roll(f[4], -1, axis=0)
    f[5] = np.roll(np.roll(f[5], +1, axis=0), +1, axis=1)
    f[6] = np.roll(np.roll(f[6], +1, axis=0), -1, axis=1)
    f[7] = np.roll(np.roll(f[7], -1, axis=0), -1, axis=1)
    f[8] = np.roll(np.roll(f[8], -1, axis=0), +1, axis=1)

def bounce_back(f: np.ndarray, barrier: np.ndarray):
    bb = barrier
    f1, f3 = f[1].copy(), f[3].copy()
    f2, f4 = f[2].copy(), f[4].copy()
    f5, f7 = f[5].copy(), f[7].copy()
    f6, f8 = f[6].copy(), f[8].copy()
    f[1][bb] = f3[bb]; f[3][bb] = f1[bb]
    f[2][bb] = f4[bb]; f[4][bb] = f2[bb]
    f[5][bb] = f7[bb]; f[7][bb] = f5[bb]
    f[6][bb] = f8[bb]; f[8][bb] = f6[bb]

def set_equilibrium_at(f: np.ndarray, x_slice: slice, y_slice: slice, ux, uy, rho):
    if np.isscalar(ux):
        ny = y_slice.stop - y_slice.start
        nx = x_slice.stop - x_slice.start
        ux = np.full((ny, nx), float(ux), dtype=np.float64)
        uy = np.full((ny, nx), float(uy), dtype=np.float64)
        rho = np.full((ny, nx), float(rho), dtype=np.float64)
    feq = equilibrium(rho, ux, uy)
    f[:, y_slice, x_slice] = feq

def apply_boundaries(f: np.ndarray, u0: float, rho_out: float, sponge_w: int, sponge_k: float):
    NY, NX = f.shape[1:]
    # macro dai campi correnti (senza barriera) per BC consistenti
    rho, ux, uy = macroscopic(f, barrier=np.zeros((NY,NX), dtype=bool))

    # --- Top/Bottom free-slip (shear-free): uy=0 e ux copiato da righe interne ---
    ux_top  = ux[1:2, :]           ; uy_top  = np.zeros_like(ux_top)   ; rho_top  = rho[1:2, :]
    ux_bot  = ux[NY-2:NY-1, :]     ; uy_bot  = np.zeros_like(ux_bot)   ; rho_bot  = rho[NY-2:NY-1, :]
    f[:, 0:1,    :] = equilibrium(rho_top, ux_top, uy_top)
    f[:, NY-1:NY, :] = equilibrium(rho_bot, ux_bot, uy_bot)

    # Inlet: u=(u0,0), rho=1
    set_equilibrium_at(f, slice(0,1), slice(0, NY), u0, 0.0, 1.0)

    # Outlet (pressione): rho=rho_out, u_x copiato (clippato ≥0), u_y = 0 (niente penetrazione)
    ux_right = ux[:, -2].reshape(NY, 1)
    uy_right = np.zeros_like(ux_right)  # ← imponiamo u_y = 0 in uscita
    ux_right = np.maximum(ux_right, 0.0)  # blocca il backflow in ingresso all'outlet
    rho_r = np.full((NY, 1), float(rho_out), dtype=np.float64)
    feq_right = equilibrium(rho_r, ux_right, uy_right)
    f[:, :, -1] = feq_right[:, :, 0]
    # --- Sponge layer (assorbente) nelle ultime colonne (preset-agnostico)
    #     Misceliamo progressivamente le distribuzioni verso feq(rho=1, u_x>=0, u_y=0)
    #     su un piccolo spessore vicino all'uscita per ridurre riflessioni/onde di densità.
    # sponge parametrica (arriva da run_simulation)
    j0 = NX - sponge_w
    if j0 >= 1:
        # Macro locali AGGIORNATE (dopo aver fissato l'ultima colonna)
        rho_loc, ux_loc, uy_loc = macroscopic(f, barrier=np.zeros((NY, NX), dtype=bool))
        for j in range(j0, NX):
            # blending che cresce linearmente verso l'uscita
            sigma = sponge_k * (j - j0 + 1) / (NX - j0)
            # target: rho=1, u_x non negativo, u_y=0
            ux_t = np.maximum(ux_loc[:, j:j+1], 0.0)
            uy_t = np.zeros_like(ux_t)
            feq_t = equilibrium(np.ones((NY,1), dtype=np.float64), ux_t, uy_t)
            f[:, :, j] = (1.0 - sigma) * f[:, :, j] + sigma * feq_t[:, :, 0]



def first_barrier_x(barrier: np.ndarray) -> int:
    xs = np.where(barrier)[1]
    if xs.size == 0:
        return barrier.shape[1] // 3
    return int(xs.min())

# ----------------------------
# SCALARE PASSIVO
# ----------------------------
def update_scalar(c: np.ndarray, ux: np.ndarray, uy: np.ndarray, barrier: np.ndarray,
                  D: float, source_xy: Optional[Tuple[int,int]], source_strength: float,
                  source_radius: int, pulse: bool=False, source_profile: str = "gaussian") -> np.ndarray:
    """
    Upwind + diffusione centrale (coerente con la versione a loop).
    Sorgente distribuita su disco ('gaussian' o 'top-hat'), iniettata PRIMA dei flussi.
    'source_strength' = massa TOTALE per passo.
    """
    NY, NX = c.shape
    fluid = ~barrier

    # -----------------------
    # 1) Iniezione SORGENTE (come nel codice a loop: PRIMA dei flussi)
    # -----------------------
    if source_xy is None:
        # usa il primo ostacolo come riferimento
        xs = np.where(barrier)[1]
        bx = int(xs.min()) if xs.size > 0 else NX // 3
        sx = int(round((0 + bx) / 2))
        sy = NY // 2
    else:
        sx, sy = source_xy

    r = max(1, min(20, int(round(source_radius))))
    S = source_strength * (5.0 if pulse else 1.0)

    yy, xx = np.mgrid[0:NY, 0:NX]
    rr2 = (xx - sx) ** 2 + (yy - sy) ** 2
    in_disk = rr2 <= (r * r)

    # vieta sorgente su bordi estremi e nei solidi (come a loop)
    on_border = (xx < 1) | (xx >= NX - 1) | (yy < 1) | (yy >= NY - 1)
    src_mask = in_disk & fluid & (~on_border)

    if source_profile.lower() == "gaussian":
        sig2 = max(1.0, (0.5 * r) ** 2)
        w = np.exp(-rr2 / (2.0 * sig2)) * src_mask.astype(float)
        s = w.sum()
        if s > 0:
            c = c + (S / s) * w
    else:  # top-hat
        w = src_mask.astype(float)
        s = w.sum()
        if s > 0:
            c = c + (S / s) * w

    # Usa c0 per i flussi (stesso time-level)
    c0 = c

    # -----------------------
    # 2) Flussi vettorizzati (upwind + diffusione centrale)
    #    Segni coerenti con:
    #    Fxl = u_w*cup_w + D*(c_w - c)
    #    Fxr = u_e*cup_e + D*(c - c_e)
    #    Fyb = v_s*cup_s + D*(c_s - c)
    #    Fyt = v_n*cup_n + D*(c - c_n)
    #    (vedi -D*(...) nel codice originale a loop per Est/Nord). 
    # -----------------------
    # celle vicine
    c_e = np.roll(c0, -1, axis=1)
    c_w = np.roll(c0, 1, axis=1)
    c_n = np.roll(c0, -1, axis=0)
    c_s = np.roll(c0, 1, axis=0)

    # velocità ai volti (media semplice)
    ux_e = 0.5 * (ux + np.roll(ux, -1, axis=1))
    ux_w = 0.5 * (ux + np.roll(ux, 1, axis=1))
    uy_n = 0.5 * (uy + np.roll(uy, -1, axis=0))
    uy_s = 0.5 * (uy + np.roll(uy, 1, axis=0))

    # volti "aperti" (entrambi fluidi)
    fluid_e = fluid & np.roll(fluid, -1, axis=1)
    fluid_w = fluid & np.roll(fluid,  1, axis=1)
    fluid_n = fluid & np.roll(fluid, -1, axis=0)
    fluid_s = fluid & np.roll(fluid,  1, axis=0)

    # upwind
    cup_e = np.where(ux_e >= 0.0, c0,  c_e)  # Est: se u>=0 prendo c centro, altrimenti c_e
    cup_w = np.where(ux_w >= 0.0, c_w, c0)  # Ovest: se u>=0 prendo c_w, altrimenti c centro
    cup_n = np.where(uy_n >= 0.0, c0,  c_n)  # Nord
    cup_s = np.where(uy_s >= 0.0, c_s, c0)  # Sud

    # diffusione (segni corretti)
    diff_e = D * (c0 - c_e)   # F_e:  D*(c - c_e)
    diff_w = D * (c_w - c0)   # F_w:  D*(c_w - c)
    diff_n = D * (c0 - c_n)   # F_n:  D*(c - c_n)
    diff_s = D * (c_s - c0)   # F_s:  D*(c_s - c)

    F_e = (ux_e * cup_e + diff_e) * fluid_e
    F_w = (ux_w * cup_w + diff_w) * fluid_w
    F_n = (uy_n * cup_n + diff_n) * fluid_n
    F_s = (uy_s * cup_s + diff_s) * fluid_s

    # -----------------------
    # 3) Bordi NON periodici (nessun wrap)
    #    - sinistra: nessun flusso in ingresso valutato qui (inlet lo gestisce LBM)
    #    - destra: outflow convettivo solo se u>0, no diffusione
    #    - top/bottom: no-flux
    # -----------------------
    F_w[:, 0] = 0.0
    F_e[:, NX - 1] = np.where(ux[:, NX - 1] > 0.0, ux[:, NX - 1] * c0[:, NX - 1], 0.0)
    F_n[NY - 1, :] = 0.0
    F_s[0, :] = 0.0

    # nessun flusso attraverso i solidi (già garantito dai mask fluid_*)
    # update solo nelle celle fluide
    rhs = - (F_e - F_w + F_n - F_s)
    cnew = c0 + rhs
    cnew[barrier] = c0[barrier]

    # come nel tuo originale: nessun clamp interno
    return cnew


# ----------------------------
# EXPORT CSV (formato ML con header a 2 righe)
# ----------------------------
def export_for_training(scene_dir: Path, ux: np.ndarray, uy: np.ndarray, p: np.ndarray, c: np.ndarray,
                        barrier: np.ndarray, u0: float):
    NY, NX = ux.shape
    yy, xx = np.mgrid[0:NY, 0:NX]
    X = xx / (NX - 1)
    Y = yy / (NY - 1)

    fluid = ~barrier

    # celle di parete (solidi adiacenti al fluido)
    adj = (
        np.roll(fluid,1,0) | np.roll(fluid,-1,0) |
        np.roll(fluid,1,1) | np.roll(fluid,-1,1) |
        np.roll(np.roll(fluid,1,0),1,1) | np.roll(np.roll(fluid,1,0),-1,1) |
        np.roll(np.roll(fluid,-1,0),1,1) | np.roll(np.roll(fluid,-1,0),-1,1)
    )
    walls = barrier & adj

    inlet   = (xx == 0)      & fluid
    outlet  = (xx == NX - 1) & fluid
    bottom  = (yy == 0)      & fluid
    top     = (yy == NY - 1) & fluid

    # INTERNAL
    int_rows = np.column_stack([
        np.full(fluid.sum(), "internal", dtype=object),
        X[fluid], Y[fluid],
        ux[fluid], uy[fluid],
        p[fluid], c[fluid]
    ])

    # BOUNDARY
    def pack(mask, region, u_bc=None, v_bc=None, p_bc=None, c_bc=None):
        n = int(mask.sum())
        if n == 0:
            return np.empty((0,7), dtype=object)
        arr = np.empty((n,7), dtype=object)
        arr[:,0] = region
        arr[:,1] = X[mask].ravel()
        arr[:,2] = Y[mask].ravel()
        def fill(col, val):
            if val is None:
                arr[:,col] = np.nan
            else:
                vv = val if isinstance(val, np.ndarray) else np.full(n, val)
                arr[:,col] = vv
        fill(3, u_bc)
        fill(4, v_bc)
        fill(5, p_bc)
        fill(6, c_bc)
        return arr

    bnd_rows = []
    bnd_rows.append(pack(inlet,  "inlet",  u_bc=u0,  v_bc=0.0, p_bc=None, c_bc=0.0))
    bnd_rows.append(pack(outlet, "outlet", u_bc=None, v_bc=None, p_bc=0.0, c_bc=None))
    bnd_rows.append(pack(bottom, "bottom", u_bc=None, v_bc=0.0, p_bc=None, c_bc=None))
    bnd_rows.append(pack(top,    "top",    u_bc=None, v_bc=0.0, p_bc=None, c_bc=None))
    bnd_rows.append(pack(walls,  "wall",   u_bc=0.0, v_bc=0.0, p_bc=None, c_bc=None))
    bnd_rows = np.vstack([r for r in bnd_rows if r.size > 0]) if bnd_rows else np.empty((0,7), dtype=object)

    # Scrittura CSV con header su due righe (spazi sotto p e Conc)
    def write_csv(path: Path, rows: np.ndarray):
        with open(path, "w", encoding="utf-8") as f:
            f.write(",C,C,U,U,p,Conc\n")
            f.write("region,x,y,x,y, , \n")
            for r in rows:
                f.write(f"{r[0]}," + ",".join(f"{float(x):.8g}" for x in r[1:]) + "\n")

    write_csv(scene_dir / "internal.csv", int_rows)
    write_csv(scene_dir / "boundary.csv", bnd_rows)

# ----------------------------
# DIAGNOSTICA / SANITY
# ----------------------------
def _sanity_report(ux, uy, rho, c, barrier, u0, nu, D, L_choice="channel_height"):
    cs = 1.0/np.sqrt(3.0)
    fluid = ~barrier
    U = np.sqrt(ux**2 + uy**2)
    Ma_mean = float(np.nanmean(U[fluid]) / cs)

    # divergenza (differenze centrate)
    dudx_c = (ux[1:-1, 2:]  - ux[1:-1, :-2]) * 0.5
    dvdy_c = (uy[2:, 1:-1]  - uy[:-2, 1:-1]) * 0.5
    div = np.full_like(ux, np.nan)
    div[1:-1, 1:-1] = dudx_c + dvdy_c
    div[barrier] = np.nan
    div_mean_abs = float(np.nanmean(np.abs(div)))

    # scala L: altezza fluida approssimata (in LU)
    NY, NX = ux.shape
    L = float(NY - 2)
    Uref = float(np.nanmean(U[fluid]))
    Re = float(Uref * L / nu) if nu > 0 else float('inf')
    Pe = float(Uref * L / D)  if D  > 0 else float('inf')

    rho_stats = {"min": float(np.nanmin(rho[fluid])),
                 "max": float(np.nanmax(rho[fluid])),
                 "std": float(np.nanstd(rho[fluid]))}

    # --- BULK mask: escludi 5% a sinistra/destra e 3% top/bottom; SOLO fluido
    NY, NX = ux.shape  # (NX già usato per flux_out più sotto)
    xb = max(1, int(0.05 * NX))
    yb = max(1, int(0.03 * NY))
    bulk = np.zeros_like(fluid, dtype=bool)
    bulk[yb:NY - yb, xb:NX - xb] = True
    bulk &= fluid

    if np.any(bulk):
        rho_stats_bulk = {"min": float(np.nanmin(rho[bulk])),
                          "max": float(np.nanmax(rho[bulk])),
                          "std": float(np.nanstd(rho[bulk]))}
        rho_dev_bulk = max(abs(rho_stats_bulk["max"] - 1.0),
                           abs(rho_stats_bulk["min"] - 1.0))
    else:
        rho_stats_bulk = {"min": float("nan"), "max": float("nan"), "std": float("nan")}
        rho_dev_bulk = float("nan")

    # flusso scalare in uscita (colonna NX-2, solo ux>0)
    j = NX - 2
    flux_out = float(np.nansum(np.maximum(ux[:, j], 0.0) * c[:, j] * fluid[:, j]))

    rep = {
        "Ma_mean": Ma_mean,
        "div_abs_mean": div_mean_abs,
        "Re": Re, "Pe": Pe, "L_def": L_choice, "Uref": Uref,
        "rho": rho_stats,
        "rho_bulk": rho_stats_bulk,      # <-- nuovo: stats bulk
        "rho_dev_bulk": rho_dev_bulk,    # <-- nuovo: max|rho-1| in bulk
        "scalar_flux_out_approx": flux_out
    }


    # soglie attese + pass/fail
    THRESH = {
        "Ma_mean_max": 0.30,
        "div_abs_mean_max": 1e-2,
        "rho_dev_max": 0.03,        # criterio SEVERO (globale)
        "rho_dev_bulk_max": 0.04    # criterio bulk (più fisico)
    }
    rho_dev = max(abs(rho_stats["max"] - 1.0), abs(rho_stats["min"] - 1.0))
    checks = {
        "mach_ok": rep["Ma_mean"] <= THRESH["Ma_mean_max"],
        "div_ok":  rep["div_abs_mean"] <= THRESH["div_abs_mean_max"],
        "rho_ok":  rho_dev <= THRESH["rho_dev_max"],
        "rho_bulk_ok": (np.isfinite(rho_dev_bulk) and (rho_dev_bulk <= THRESH["rho_dev_bulk_max"])),
        "rho_positive_ok": bool(rho_stats["min"] > 0.02)
    }
    # Cast esplicito: numpy.bool_ -> bool Python (JSON-safe)
    checks = {k: bool(v) for k, v in checks.items()}
    expected = {
        "Ma_mean_max": THRESH["Ma_mean_max"],
        "div_abs_mean_max": THRESH["div_abs_mean_max"],
        "rho_deviation_max": THRESH["rho_dev_max"],
        "rho_deviation_bulk_max": THRESH["rho_dev_bulk_max"]
    }
    return rep, expected, checks


# ----------------------------
# SIMULAZIONE (headless)
# ----------------------------
def run_simulation(NX:int, NY:int, steps:int, u0:float, nu:float, D:float,
                   barrier_mask: np.ndarray, source_xy_float: Optional[Tuple[float,float]],
                   source_strength: float, source_radius: int,
                   log_every:int=0, source_profile: str = "gaussian",
                   ramp_steps:int=0):
    barrier = barrier_mask.astype(bool)
    rho = np.ones((NY,NX), dtype=np.float64)
    ux  = np.zeros_like(rho); uy = np.zeros_like(rho)
    conc = np.zeros_like(rho)

    f = equilibrium(rho, ux, uy)
    omega = 1.0 / (3.0*nu + 0.5)

    # sorgente (indice da coord. [0..1])
    if source_xy_float is None:
        bx = first_barrier_x(barrier)
        sx = int(round((0 + bx) / 2)); sy = NY // 2
    else:
        sx = min(NX-1, max(0, int(round(source_xy_float[0] * NX))))
        sy = min(NY-1, max(0, int(round(source_xy_float[1] * NY))))

    # scelte sponge globali per la simulazione
    sponge_w = max(30, NX // 6)   # ~30–33 su NX=200
    sponge_k = 0.75
 
    # storici per stazionarietà (medie bulk)
    u_mean_hist = []
    c_mean_hist = []
    p_mean_hist = []

    # === NEW: buffer per stazionarietà punto-per-punto ===
    # useremo al massimo 500 step recenti (o meno, se steps < 500)
    STEADY_WINDOW = min(500, steps)
    STEADY_THRESH = 1e-2          # soglia su max(std/mean) per dire "steady"
    STEADY_CHECK_EVERY = 200      # controlla ogni 200 step

    # history per U, p, c su ogni cella (NY, NX)
    hist_U = np.zeros((STEADY_WINDOW, NY, NX), dtype=np.float64)
    hist_p = np.zeros_like(hist_U)
    hist_c = np.zeros_like(hist_U)

    hist_count = 0    # quanti step realmente riempiti (≤ STEADY_WINDOW)
    hist_pos   = 0    # indice "circolare" dove scrivere il prossimo step

    # valore finale dei massimi std/mean (li calcoliamo a fine simulazione)
    cv_U_max = float("nan")
    cv_p_max = float("nan")
    cv_c_max = float("nan")

    # per sapere a quanti step ci siamo fermati (early stop o fine naturale)
    steps_done = steps

    # maschera bulk (solo fluido, esclude 5% sx/dx e 3% top/bot)
    xb = max(1, int(0.05 * NX))
    yb = max(1, int(0.03 * NY))
    bulk_mask = np.zeros((NY, NX), dtype=bool)
    bulk_mask[yb:NY - yb, xb:NX - xb] = True

    for t in range(steps):
        collide(f, omega)
        stream(f)
        bounce_back(f, barrier)

        # rampa d’ingresso: 0→u0 in ramp_steps
        u_in = u0 * (t / ramp_steps) if ramp_steps and ramp_steps > 0 else u0
        u_in = min(u_in, u0)

        apply_boundaries(f, u0=u_in, rho_out=1.0, sponge_w=sponge_w, sponge_k=sponge_k)
        rho, ux, uy = macroscopic(f, barrier)

        # aggiorna bulk (fluido soltanto)
        fluid = ~barrier
        bulk = bulk_mask & fluid

        # aggiorna serie temporali (medie bulk, come prima)
        U = np.sqrt(ux**2 + uy**2)
        p = (rho - 1.0) / 3.0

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


        # aggiorna scalare
        conc[:] = update_scalar(conc, ux, uy, barrier, D,
                                (sx, sy), source_strength, source_radius,
                                pulse=False, source_profile=source_profile)
        
        # === NEW: salva U, p, c negli ultimi STEADY_WINDOW step ===
        U_now = np.sqrt(ux**2 + uy**2)
        p_now = (rho - 1.0) / 3.0
        c_now = conc

        # scriviamo nel buffer "circolare"
        hist_U[hist_pos] = U_now
        hist_p[hist_pos] = p_now
        hist_c[hist_pos] = c_now
        hist_pos = (hist_pos + 1) % STEADY_WINDOW
        hist_count = min(hist_count + 1, STEADY_WINDOW)

        # === NEW: early stopping per stazionarietà ===
        # controlliamo solo se:
        # - abbiamo riempito tutta la finestra (hist_count == STEADY_WINDOW)
        # - non siamo più nella rampa (dopo ramp_steps)
        # - siamo su uno step multiplo di STEADY_CHECK_EVERY
        if (hist_count == STEADY_WINDOW
            and (t + 1) >= max(ramp_steps, STEADY_WINDOW)
            and ((t + 1) % STEADY_CHECK_EVERY) == 0):

            U_hist = hist_U
            p_hist = hist_p
            c_hist = hist_c

            # media e deviazione standard per ogni cella (x,y)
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

            fluid = ~barrier  # solo celle fluide

            cv_U[fluid] = U_std[fluid] / (np.abs(U_mean[fluid]) + eps)
            cv_p[fluid] = p_std[fluid] / (np.abs(p_mean[fluid]) + eps)
            cv_c[fluid] = c_std[fluid] / (np.abs(c_mean[fluid]) + eps)

            # estrai valori solo sui punti fluidi e finiti
            vals_U = cv_U[fluid]; vals_U = vals_U[np.isfinite(vals_U)]
            vals_p = cv_p[fluid]; vals_p = vals_p[np.isfinite(vals_p)]
            vals_c = cv_c[fluid]; vals_c = vals_c[np.isfinite(vals_c)]

            if vals_U.size > 0:
                cv_U_max_tmp  = float(np.nanmax(vals_U))
                cv_U_p99_tmp  = float(np.nanpercentile(vals_U, 99.0))
            else:
                cv_U_max_tmp = cv_U_p99_tmp = float("nan")

            if vals_p.size > 0:
                cv_p_max_tmp  = float(np.nanmax(vals_p))
                cv_p_p99_tmp  = float(np.nanpercentile(vals_p, 99.0))
            else:
                cv_p_max_tmp = cv_p_p99_tmp = float("nan")

            if vals_c.size > 0:
                cv_c_max_tmp  = float(np.nanmax(vals_c))
                cv_c_p99_tmp  = float(np.nanpercentile(vals_c, 99.0))
            else:
                cv_c_max_tmp = cv_c_p99_tmp = float("nan")

            # se il 99% dei punti è "molto stabile" → early stop
            if (cv_U_p99_tmp < STEADY_THRESH
                and cv_p_p99_tmp < STEADY_THRESH
                and cv_c_p99_tmp < STEADY_THRESH):
                steps_done = t + 1   # ci siamo fermati qui
                # salviamo i max che hanno fatto scattare lo stop (per logging finale)
                cv_U_max, cv_p_max, cv_c_max = cv_U_max_tmp, cv_p_max_tmp, cv_c_max_tmp
                print(
                    f"[SteadyCheck] EARLY STOP a t={steps_done}: "
                    f"p99 std/mean (U,p,c) = ({cv_U_p99_tmp:.3e}, {cv_p_p99_tmp:.3e}, {cv_c_p99_tmp:.3e}) "
                    f"(max= {cv_U_max:.3e}, {cv_p_max:.3e}, {cv_c_max:.3e})"
                )
                break


        if log_every and ((t+1) % log_every) == 0:
            print(f"[t={t+1}/{steps}] mean|u|={np.nanmean(np.sqrt(ux**2+uy**2)):.4f}")

    # ===== FINE LOOP TEMPORALE =====

    p = (rho - 1.0)/3.0

    # metriche stazionarietà (bulk, come prima)
    def _delta_std_last(arr):
        if len(arr) == 0:
            return float("nan"), float("nan")
        last = arr[-1]
        ref  = arr[0] if len(arr) < 500 else arr[-500]
        delta = abs(last - ref)
        std   = float(np.std(arr[-min(500,len(arr)):] , ddof=0))
        return float(delta), float(std)

    delta_u, std_u = _delta_std_last(u_mean_hist)
    delta_c, std_c = _delta_std_last(c_mean_hist)
    delta_p, std_p = _delta_std_last(p_mean_hist)

    # prima del blocco `if hist_count >= 2:`
    cv_U = np.full((NY, NX), np.nan, dtype=np.float64)
    cv_p = np.full((NY, NX), np.nan, dtype=np.float64)
    cv_c = np.full((NY, NX), np.nan, dtype=np.float64)

    # === NEW: max std/mean per cella sugli ultimi STEADY_WINDOW step ===
    if hist_count >= 2:
        # se la finestra non è piena usiamo solo gli step realmente riempiti
        if hist_count < STEADY_WINDOW:
            U_hist = hist_U[:hist_count]
            p_hist = hist_p[:hist_count]
            c_hist = hist_c[:hist_count]
        else:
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

        print(f"[SteadyCheck] max std/mean U sugli ultimi {hist_count} step: {cv_U_max:.3e}")
        print(f"[SteadyCheck] max std/mean p sugli ultimi {hist_count} step: {cv_p_max:.3e}")
        print(f"[SteadyCheck] max std/mean c sugli ultimi {hist_count} step: {cv_c_max:.3e}")
    else:
        cv_U_max = cv_p_max = cv_c_max = float("nan")
        print("[SteadyCheck] meno di 2 step utili: non posso calcolare std/mean sui campi")

    return (
        rho, ux, uy, p, conc, barrier,
        (sx, sy),
        (sponge_w, sponge_k),
        (delta_u, std_u, delta_c, std_c, delta_p, std_p, cv_U_max, cv_p_max, cv_c_max),
        steps_done,
        (cv_U, cv_p, cv_c)
            )


# ----------------------------
# MAIN — generazione batch dataset
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(PRESETS.keys()))
    ap.add_argument("--n", type=int, required=True, help="Numero di scene da generare")
    ap.add_argument("--out", type=str, required=True, help="Cartella di output (verrà creata)")

    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--ramp-steps", type=int, default=1200, help="Step di rampa 0→u0 (0=off)")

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

    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    set_seed(args.seed)

    NX, NY = args.nx, args.ny
    cfg = PRESETS[args.preset]

    # Banda verticale sorgente
    y_band = cfg.get("source_y_band", (0.15,0.85))
    if args.source_ymin is not None or args.source_ymax is not None:
        ymin = 0.15 if args.source_ymin is None else float(args.source_ymin)
        ymax = 0.85 if args.source_ymax is None else float(args.source_ymax)
        y_band = (ymin, ymax)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # meta dell'esperimento
    (out_root / "experiment_meta.json").write_text(json.dumps({
        "preset": args.preset,
        "N": args.n,
        "sim": {"steps": args.steps, "u0": args.u0, "nu": args.nu, "D": args.D, "ramp_steps": args.ramp_steps},
        "grid": {"nx": NX, "ny": NY},
        "generation": {"obstacle_scale": args.obstacle_scale, "source_y_band": list(y_band)}
    }, indent=2), encoding="utf-8")

    for i in range(1, args.n+1):
        # Genera geometria con corridoio fluido
        tries = 0
        while True:
            tries += 1
            solid, obstacles = _place_obstacles(cfg, NY, NX, cfg["gap_min"], scale=args.obstacle_scale)
            if not _ensure_channel(solid, corridor_px=3):
                if tries > 300:
                    raise RuntimeError("Impossibile creare un corridoio fluido")
                continue
            src_xy = _place_source(solid, cfg["source_clearance"], y_band=y_band)
            break

        scene_dir = out_root / f"Simulazione_{args.preset}_{i:04d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        # Simula
        # Simula
        (rho, ux, uy, p, conc, barrier,
         (sx, sy),
         (sponge_w, sponge_k),
         (delta_u, std_u, delta_c, std_c, delta_p, std_p, cv_U_max, cv_p_max, cv_c_max),
         steps_done,
         (cv_U, cv_p, cv_c)) = run_simulation(
            NX, NY, args.steps, args.u0, args.nu, args.D,
            solid, src_xy, args.source_strength, args.source_radius,
            log_every=0, source_profile=args.source_profile,
            ramp_steps=args.ramp_steps
        )

        # Salva mask (0 fluido, 1 solido, 2 cella sorgente)
        save_mask_files(scene_dir, solid, src_xy)

        # Sanity + meta
        rep, expected, checks = _sanity_report(ux, uy, rho, conc, barrier, args.u0, args.nu, args.D)

        # medie spaziali dei CV (solo punti fluidi)
        fluid = ~barrier
        if np.any(fluid):
            cv_U_mean = float(np.nanmean(cv_U[fluid]))
            cv_p_mean = float(np.nanmean(cv_p[fluid]))
            cv_c_mean = float(np.nanmean(cv_c[fluid]))
        else:
            cv_U_mean = cv_p_mean = cv_c_mean = float("nan")

                # p99 spaziale dei CV (solo punti fluidi)
        if np.any(fluid):
            vals_U = cv_U[fluid]; vals_U = vals_U[np.isfinite(vals_U)]
            vals_p = cv_p[fluid]; vals_p = vals_p[np.isfinite(vals_p)]
            vals_c = cv_c[fluid]; vals_c = vals_c[np.isfinite(vals_c)]

            cv_U_p99 = float(np.nanpercentile(vals_U, 99.0)) if vals_U.size > 0 else float("nan")
            cv_p_p99 = float(np.nanpercentile(vals_p, 99.0)) if vals_p.size > 0 else float("nan")
            cv_c_p99 = float(np.nanpercentile(vals_c, 99.0)) if vals_c.size > 0 else float("nan")
        else:
            cv_U_p99 = cv_p_p99 = cv_c_p99 = float("nan")


        # arricchisci report con stazionarietà (ultimi 500 step)
        rep.update({
            "stationarity": {
                "U_bulk_delta_500": float(delta_u),
                "U_bulk_std_500":   float(std_u),
                "C_bulk_delta_500": float(delta_c),
                "C_bulk_std_500":   float(std_c),
                "P_bulk_delta_500": float(delta_p),
                "P_bulk_std_500":   float(std_p),
                # max std/mean sui campi (diagnostica)
                "U_max_std_over_mean_500": float(cv_U_max),
                "p_max_std_over_mean_500": float(cv_p_max),
                "C_max_std_over_mean_500": float(cv_c_max),
                # medie spaziali dei CV
                "U_mean_std_over_mean_500": float(cv_U_mean),
                "p_mean_std_over_mean_500": float(cv_p_mean),
                "C_mean_std_over_mean_500": float(cv_c_mean),
                # NEW: 99-esimo percentile spaziale dei CV
                "U_p99_std_over_mean_500": float(cv_U_p99),
                "p_p99_std_over_mean_500": float(cv_p_p99),
                "C_p99_std_over_mean_500": float(cv_c_p99),
                "steady_threshold": 1e-2,
                # NEW: steady_ok_all basato sui p99, non sui max
                "steady_ok_all": bool(
                    (cv_U_p99 < 1e-2) and (cv_p_p99 < 1e-2) and (cv_c_p99 < 1e-2)
                ),
                "steps_done": int(steps_done),
                "steps_target": int(args.steps),
            }
        })


        (scene_dir / "sanity.json").write_text(
            json.dumps({"metrics": rep, "expected": expected, "checks": checks}, indent=2),
            encoding="utf-8")

        meta = {
            "scene_id": f"{args.preset}_{i:04d}",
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
        (scene_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # CSV (clamp Conc SOLO in output)
        conc_out = np.maximum(conc, 0.0)
        export_for_training(scene_dir, ux, uy, p, conc_out, barrier, u0=args.u0)

        # --- Heatmap Coefficiente di Variazione (CV = std/mean) ---
        # Salvataggio delle mappe 2D di instabilità (sugli ultimi 500 step)
        fluid = ~barrier

        def _save_cv_field(cv_map: np.ndarray, name: str):
            # Maschera i solidi con NaN per visualizzazione pulita
            arr = cv_map.copy()
            arr[~fluid] = np.nan
            
            # 1) Salva .npy (dati grezzi)
            np.save(scene_dir / f"cv_{name}.npy", arr)

            # 2) Salva PNG (heatmap)
            fig, ax = plt.subplots()
            
            # Usa un percentile 99.5 per il vmax per ignorare outlier estremi di CV
            # (soprattutto in p dove mean può essere vicino a zero)
            vmax = np.nanpercentile(arr[fluid], 99.5) if np.any(fluid) else 1e-1
            
            im = ax.imshow(arr, origin="lower", cmap='plasma', vmax=vmax)
            fig.colorbar(im, ax=ax, label=f"CV {name}")
            ax.set_title(f"Stazionarietà: CV {name} (Max: {np.nanmax(cv_map):.3e})")
            # Salva in alta risoluzione
            fig.savefig(scene_dir / f"cv_{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)


        # --- FINE BLOCCO HEATMAP ---

        def _save_cv_hist(cv_map: np.ndarray, name: str):
            # Prendi solo i valori nei punti fluidi e finiti
            vals = cv_map[fluid]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return

            fig, ax = plt.subplots()
            ax.hist(vals.ravel(), bins=80, log=True)
            ax.set_xlabel(f"CV {name} (std/mean)")
            ax.set_ylabel("conteggio (log)")
            ax.set_title(f"Istogramma CV {name} (N={vals.size})")
            fig.savefig(scene_dir / f"cv_{name}_hist.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        _save_cv_field(cv_U, "U")
        _save_cv_field(cv_p, "p")
        _save_cv_field(cv_c, "C")
        _save_cv_hist(cv_U, "U")
        _save_cv_hist(cv_p, "p")
        _save_cv_hist(cv_c, "C")

        print(f"[CV] Heatmap std/mean CV_U, CV_p, CV_C salvate in: {scene_dir}")

        print(f"[OK] {scene_dir}  |  rho[min,max]=({rep['rho']['min']:.3f},{rep['rho']['max']:.3f})  "
              f"Ma~{rep['Ma_mean']:.3f}  Re~{rep['Re']:.1f}")

if __name__ == "__main__":
    main()