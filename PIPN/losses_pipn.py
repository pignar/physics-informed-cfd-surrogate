# losses_pipn.py
# Perdite per PIPN: supervised + termini fisici "leggeri"
#
# Include:
#  - loss_supervised: MSE pesata su (Ux,Uy,p,C)
#  - divergence_penalty: || dUx/dx + dUy/dy ||^2
#  - bc_freeslip_penalty: (U·n)^2 su punti near-wall (richiede normali nei feature)
#  - smooth_c_penalty: || ∇C ||^2 (leggera regolarizzazione)
#
# NOTE OPERATIVE
#  - Per usare divergence/smooth è necessario che Q_xy abbia requires_grad=True
#    PRIMA del forward del modello (così la dipendenza pred(Q_xy) è tracciata).
#  - Le normali murarie si assumono presenti in Q_feat (colonne note), come da preprocessing:
#        normal_wall_x, normal_wall_y
#  - Le coordinate (x,y) sono in [0,1]. Le derivate sono in unità "normali".
#    Se vuoi scalare rispetto a dimensioni fisiche, usa il fattore 'deriv_scale'
#    (es. deriv_scale = [nx, ny] o [Lx, Ly] a seconda della tua scelta).
#
# Default pesi consigliati:
#   λu=1.0, λp=0.5, λc=1.0, λdiv=0.1, λBC=0.1, λsmooth=0.01

from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F

# -----------------------------
# Utility: gradienti per-sample
# -----------------------------
def _grad_wrt_xy(
    y: torch.Tensor,        # (N,1) o (N,)
    xy: torch.Tensor,       # (N,2) con requires_grad=True
    grad_outputs: Optional[torch.Tensor] = None,
    create_graph: bool = True,
    retain_graph: bool = True
) -> torch.Tensor:
    """
    Ritorna d y / d (x,y) per-sample: shape (N,2)
    Usa autograd.grad con grad_outputs = ones(N,1) per evitare collasso a somma.
    """
    if y.dim() == 1:
        y = y.unsqueeze(1)  # (N,1)
    if grad_outputs is None:
        grad_outputs = torch.ones_like(y)
    grad = torch.autograd.grad(
        outputs=y,
        inputs=xy,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
        retain_graph=retain_graph,
        only_inputs=True,
        allow_unused=True  # Consente di non lanciare errore se y non dipende da xy
    )[0]

    if grad is None or torch.any(torch.isnan(grad)):
        grad = torch.zeros_like(xy)

    return grad  # (N,2)

# -----------------------------
# 1) Loss supervisionata (MSE pesata)
# -----------------------------
def loss_supervised(
    pred_Q: torch.Tensor,   # (N_q, 4) -> [Ux,Uy,p,C] standardizzati
    target_Q: torch.Tensor, # (N_q, 4) -> standardizzati
    lambdas: Dict[str, float] = None
) -> torch.Tensor:
    """
    Calcola MSE pesata sui quattro campi.
    lambdas: dict con chiavi 'u','p','c' (float)
             default: {'u':1.0, 'p':0.5, 'c':1.0}
    """
    if lambdas is None:
        lambdas = {"u": 1.0, "p": 0.5, "c": 1.0}

    # Fix: sostituisci eventuali NaN o inf con numeri finiti (PRIMA dello split)
    pred_Q = torch.nan_to_num(pred_Q, nan=0.0, posinf=1e6, neginf=-1e6)
    target_Q = torch.nan_to_num(target_Q, nan=0.0, posinf=1e6, neginf=-1e6)

    # split componenti
    Ux_pred, Uy_pred, p_pred, C_pred = pred_Q[:,0], pred_Q[:,1], pred_Q[:,2], pred_Q[:,3]
    Ux_tgt,  Uy_tgt,  p_tgt,  C_tgt  = target_Q[:,0], target_Q[:,1], target_Q[:,2], target_Q[:,3]

    mse = lambda a,b: F.mse_loss(a, b)

    loss_u = mse(Ux_pred, Ux_tgt) + mse(Uy_pred, Uy_tgt)
    loss_p = mse(p_pred,  p_tgt)
    loss_c = mse(C_pred,  C_tgt)

    return lambdas.get("u",1.0)*loss_u + lambdas.get("p",0.5)*loss_p + lambdas.get("c",1.0)*loss_c


# -----------------------------
# 2) Penalità di divergenza (∂x Ux + ∂y Uy)
# -----------------------------
def divergence_penalty(
    pred_Q: torch.Tensor,    # (N_q, 4)
    Q_xy: torch.Tensor,      # (N_q, 2) con requires_grad=True
    deriv_scale: Optional[Tuple[float, float]] = None,
    reduction: str = "mean"
) -> torch.Tensor:
    """
    Calcola la divergenza del campo U predetto ai punti di query.
    - pred_Q dipende da Q_xy (serve che Q_xy.requires_grad=True prima del forward).
    - deriv_scale: opzionale fattore di scala per convertire derivate da coordinata normalizzata
      (es. deriv_scale=(nx, ny) o (1/Lx, 1/Ly) a seconda della scelta).
      Se None, non scala.
    """
    Ux, Uy = pred_Q[:, 0], pred_Q[:, 1]
    dUx_dxy = _grad_wrt_xy(Ux, Q_xy)
    dUy_dxy = _grad_wrt_xy(Uy, Q_xy)

    # --- Fix robusto: fallback a zero se grad è None ---
    if dUx_dxy is None:
        dUx_dxy = torch.zeros((Ux.shape[0], 2), device=Ux.device)
    if dUy_dxy is None:
        dUy_dxy = torch.zeros((Uy.shape[0], 2), device=Uy.device)

    div = dUx_dxy[:, 0] + dUy_dxy[:, 1]  # dUx/dx + dUy/dy

    if deriv_scale is not None:
        sx, sy = float(deriv_scale[0]), float(deriv_scale[1])
        # Se Q_xy è in [0,1], la derivata fisica può essere ~ derivata_norm * [sx oppure sy]
        # Qui applichiamo la scala più naturale: dUx/dx *= sx, dUy/dy *= sy
        # (equivalente a scalare dUx_dxy[:,0] e dUy_dxy[:,1] prima della somma)
        div = dUx_dxy[:, 0]*sx + dUy_dxy[:, 1]*sy

    div2 = div*div
    if reduction == "mean":
        return div2.mean()
    elif reduction == "sum":
        return div2.sum()
    else:
        return div2  # (N,)


# -----------------------------
# 3) Penalità BC free-slip: (U·n)^2 sui near-wall
# -----------------------------
def bc_freeslip_penalty(
    pred_Q: torch.Tensor,     # (N_q, 4)
    Q_feat: torch.Tensor,     # (N_q, F)
    masks: Dict[str, torch.Tensor],  # deve contenere 'Q_near_wall' (bool) shape (N_q,)
    normal_idx: Tuple[int, int],     # indici colonna di (normal_wall_x, normal_wall_y) in Q_feat
    reduction: str = "mean"
) -> torch.Tensor:
    """
    Penalizza la componente normale della velocità sui punti marcati come near-wall.
    - normal_idx: (ix_nx, ix_ny) posizioni nelle feature di normal_wall_x / normal_wall_y
    - masks['Q_near_wall']: bool (N_q,)
    """
    mask = masks.get("Q_near_wall", None)
    if mask is None:
        raise KeyError("Manca maschera 'Q_near_wall' in masks")

    if mask.sum() == 0:
        # nessun punto near-wall nel batch -> penalità nulla
        return pred_Q.new_tensor(0.0)

    Ux = pred_Q[:, 0]
    Uy = pred_Q[:, 1]

    nx_col, ny_col = normal_idx
    nx = Q_feat[:, nx_col]
    ny = Q_feat[:, ny_col]

    # sottinsieme near-wall
    m = mask.bool()
    U_n = Ux[m] * nx[m] + Uy[m] * ny[m]  # prodotto scalare U·n

    val = (U_n * U_n)
    if reduction == "mean":
        return val.mean()
    elif reduction == "sum":
        return val.sum()
    else:
        return val  # (M,)
    
# -----------------------------
# 3b) Penalità backflow outlet: u_x < 0
# -----------------------------
def backflow_outlet_penalty(
    pred_Q: torch.Tensor,     # (N_q, 4)
    masks: Dict[str, torch.Tensor],  # deve contenere 'Q_outlet' (bool)
    reduction: str = "mean"
) -> torch.Tensor:
    """
    Penalizza il backflow all'outlet: u_x < 0.
    """
    mask = masks.get("Q_outlet", None)
    if mask is None or mask.sum() == 0:
        return pred_Q.new_tensor(0.0)
    Ux = pred_Q[:, 0]
    m = mask.bool()
    neg = torch.relu(-Ux[m])  # max(0, -Ux)
    val = neg * neg
    if reduction == "mean":
        return val.mean()
    elif reduction == "sum":
        return val.sum()
    else:
        return val


# -----------------------------
# 4) Penalità smooth per C: ||∇C||^2
# -----------------------------
def smooth_c_penalty(
    pred_Q: torch.Tensor,     # (N_q, 4)
    Q_xy: torch.Tensor,       # (N_q, 2) con requires_grad=True
    deriv_scale: Optional[Tuple[float, float]] = None,
    subset_ratio: float = 1.0,
    rng: Optional[torch.Generator] = None,
    reduction: str = "mean"
) -> torch.Tensor:
    """
    Penalizza la norma del gradiente di C.
    - subset_ratio: se < 1.0, valuta la penalità su un sottoinsieme casuale per risparmiare
    - deriv_scale: come in divergence_penalty (per portare alle scale fisiche)
    """
    C = pred_Q[:, 3]  # (N,)

    N = C.shape[0]
    if subset_ratio < 1.0 and N > 1:
        k = max(1, int(round(N * subset_ratio)))
        idx = torch.randperm(N, generator=rng, device=C.device)[:k]
        C_sub = C[idx]
        xy_sub = Q_xy[idx]
    else:
        C_sub = C
        xy_sub = Q_xy

    dC_dxy = _grad_wrt_xy(C_sub, xy_sub)  # (k,2)

    if deriv_scale is not None:
        sx, sy = float(deriv_scale[0]), float(deriv_scale[1])
        dC_dxy = torch.stack([dC_dxy[:,0]*sx, dC_dxy[:,1]*sy], dim=1)

    norm2 = (dC_dxy[:,0]**2 + dC_dxy[:,1]**2)
    if reduction == "mean":
        return norm2.mean()
    elif reduction == "sum":
        return norm2.sum()
    else:
        return norm2  # (k,)


# -----------------------------
# 5) Combinatore: total_loss
# -----------------------------
def total_loss(
    pred_Q: torch.Tensor,      # (N_q, 4) standardizzati
    target_Q: torch.Tensor,    # (N_q, 4) standardizzati
    Q_xy: torch.Tensor,        # (N_q, 2) requires_grad=True per divergence/smooth e dux/dy
    Q_feat: torch.Tensor,      # (N_q, F)
    masks: Dict[str, torch.Tensor],  # deve contenere 'Q_near_wall'; ora anche 'Q_topbottom', 'Q_outlet'
    normal_idx: Optional[Tuple[int,int]] = None,     # colonne normali in Q_feat (nx, ny) per BC su muri/ostacoli
    lambdas: Dict[str, float] = None,                # pesi: 'u','p','c','div','bc','smooth','tb','backflow'  # NEW
    deriv_scale: Optional[Tuple[float, float]] = None,  # scala derivate (sx, sy)
    smooth_subset_ratio: float = 1.0,
    rng: Optional[torch.Generator] = None
) -> Dict[str, torch.Tensor]:
    if lambdas is None:
        lambdas = {'u':1.0, 'p':0.5, 'c':1.0, 'div':0.1, 'bc':0.1, 'smooth':0.01,
                   'tb':0.05, 'backflow':0.05}  # NEW

    # supervised
    L_sup = loss_supervised(pred_Q, target_Q, lambdas=lambdas)

    # divergence
    L_div = divergence_penalty(pred_Q, Q_xy, deriv_scale=deriv_scale, reduction="mean")

    # bc no-penetration su muri/ostacoli (richiede normali nelle feature)
    if normal_idx is not None:
        L_bc = bc_freeslip_penalty(pred_Q, Q_feat, masks, normal_idx=normal_idx, reduction="mean")
    else:
        L_bc = pred_Q.new_tensor(0.0)

    # smooth C
    L_smooth = smooth_c_penalty(
        pred_Q, Q_xy, deriv_scale=deriv_scale,
        subset_ratio=smooth_subset_ratio, rng=rng, reduction="mean"
    )

    # NEW: free-slip top/bottom — u_y≈0 e (d u_x / d y)≈0 su Q_topbottom
    L_tb = pred_Q.new_tensor(0.0)
    if masks.get("Q_topbottom", None) is not None:
        Uy = pred_Q[:, 1]
        m = masks["Q_topbottom"].bool()
        term1 = (Uy[m] * Uy[m]).mean() if m.any() else pred_Q.new_tensor(0.0)

        # serve grad per dUx/dy
        #Q_xy.requires_grad_(True)
        Ux = pred_Q[:, 0]
        dUx_dxy = _grad_wrt_xy(Ux, Q_xy)  # (N,2)
        dUx_dy = dUx_dxy[:, 1]
        term2 = (dUx_dy[m] * dUx_dy[m]).mean() if m.any() else pred_Q.new_tensor(0.0)
        L_tb = term1 + term2

    # NEW: backflow outlet — penalizza u_x<0 su Q_outlet
    L_back = pred_Q.new_tensor(0.0)
    if masks.get("Q_outlet", None) is not None:
        L_back = backflow_outlet_penalty(pred_Q, masks, reduction="mean")

    # somma pesata
    loss = (
        L_sup
        + lambdas.get('div', 0.0)   * L_div
        + lambdas.get('bc',  0.0)   * L_bc
        + lambdas.get('smooth',0.0) * L_smooth
        + lambdas.get('tb', 0.0)    * L_tb       # NEW
        + lambdas.get('backflow', 0.0) * L_back  # NEW
    )

    return {
        "loss": loss,
        "L_sup": L_sup.detach(),
        "L_div": L_div.detach(),
        "L_bc":  L_bc.detach(),
        "L_smooth": L_smooth.detach(),
        "L_tb": L_tb.detach(),      # NEW
        "L_back": L_back.detach()   # NEW
    }

