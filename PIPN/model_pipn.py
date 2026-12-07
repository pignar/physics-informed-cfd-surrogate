# model_pipn.py
# Modello PIPN (PointNet-inspired Physics Network) per campi 2D (Ux, Uy, p, C)
# Autore: [tuo nome]
#
# Architettura:
#  - EncoderMLP (shared) sulle osservazioni: [x,y,geom_feat, Ux,Uy,p,C] -> h_i
#  - Pooling su {h_i} -> z (embedding globale di scena)
#  - FieldHead MLP: [x,y,geom_feat,z] -> (Ux,Uy,p,C) standardizzati
#
# NOTE:
#  - Attivazioni tanh per stabilità dei gradienti su derivate (utile per loss fisiche)
#  - Output senza attivazione finale (regressione su target standardizzati)
#  - Progettato per batch_size=1 (una scena per volta). Se servono batch più grandi,
#    si può implementare una collate_fn che raggruppa scenari con padding e maschere.

from typing import List, Literal, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------
# Utility: costruttore MLP
# ---------------------------------------------------------
def mlp(
    in_dim: int,
    hidden_dims: List[int],
    out_dim: int,
    activation: Literal["tanh","relu"] = "tanh",
    dropout: float = 0.0,
    layer_norm: bool = False
) -> nn.Sequential:
    """
    Crea un MLP standard: [Linear -> Act -> (LayerNorm) -> Dropout] x (L-1) + Linear(out)
    """
    layers: List[nn.Module] = []
    act_layer: nn.Module = nn.Tanh() if activation == "tanh" else nn.ReLU(inplace=True)

    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(act_layer)
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)

# ---------------------------------------------------------
# Encoder PointNet-like (shared MLP + pooling)
# ---------------------------------------------------------
class EncoderMLP(nn.Module):
    """
    Encoder per le osservazioni:
      input per punto: [x, y, geom_features..., Ux, Uy, p, C]  (tutti standardizzati tranne geom)
      output per scena: z (embedding globale)
    """
    def __init__(
        self,
        in_dim: int,
        z_dim: int = 128,
        hidden: List[int] = [64, 64, 128],
        activation: Literal["tanh","relu"] = "tanh",
        pooling: Literal["mean","max","meanmax"] = "mean",
        dropout: float = 0.0,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.pooling = pooling
        # Se pooling "meanmax", proiettiamo i due vettori concatenati su z_dim
        self._proj_needed = (pooling == "meanmax")

        # MLP per feature per-punto
        # Output dimension = last hidden dim (hidden[-1])
        self.point_mlp = mlp(
            in_dim=in_dim,
            hidden_dims=hidden[:-1],
            out_dim=hidden[-1],
            activation=activation,
            dropout=dropout,
            layer_norm=layer_norm
        )

        proj_in = hidden[-1] if not self._proj_needed else (2 * hidden[-1])
        self.proj = nn.Linear(proj_in, z_dim)

        self._init_weights()

    def _init_weights(self):
        """
        Xavier init con gain coerente con l'attivazione del blocco encoder.
        Se troviamo nn.Tanh nelle attivazioni, usiamo gain('tanh'); altrimenti 'relu'.
        """
        # deduci il gain in base all'attivazione presente nel block
        has_tanh = any(isinstance(m, nn.Tanh) for m in self.modules())
        gain = nn.init.calculate_gain('tanh' if has_tanh else 'relu')

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


    def forward(self, O: torch.Tensor) -> torch.Tensor:
        """
        O: (N_obs, D_enc) tensore delle osservazioni già concatenato come [x,y,geom, Ux,Uy,p,C]
        Ritorna:
          z: (z_dim,) embedding globale
        """
        # (N_obs, H) feature per-punto
        H = self.point_mlp(O)  # [N_obs, Hlast]

        if self.pooling == "mean":
            pooled = H.mean(dim=0)                     # [H]
        elif self.pooling == "max":
            pooled, _ = H.max(dim=0)                   # [H]
        elif self.pooling == "meanmax":
            pooled = torch.cat([H.mean(dim=0), H.max(dim=0).values], dim=-1)  # [2H]
        else:
            raise ValueError(f"Pooling non supportato: {self.pooling}")

        z = self.proj(pooled)  # [z_dim]
        return z

# ---------------------------------------------------------
# Field head: predice (Ux, Uy, p, C) standardizzati per ogni query
# ---------------------------------------------------------
class FieldHead(nn.Module):
    """
    MLP che prende per ogni punto di query:
      [x, y, geom_features..., z]
    e produce (Ux,Uy,p,C) standardizzati.
    """
    def __init__(
        self,
        in_dim: int,          # 2 + F + z_dim
        hidden: List[int] = [256, 256, 128, 64],
        activation: Literal["tanh","relu"] = "tanh",
        dropout: float = 0.0,
        layer_norm: bool = False,
        out_dim: int = 4
    ):
        super().__init__()
        self.mlp = mlp(
            in_dim=in_dim,
            hidden_dims=hidden,
            out_dim=out_dim,
            activation=activation,
            dropout=dropout,
            layer_norm=layer_norm
        )
        self._init_weights()

    def _init_weights(self):
        """
        Xavier init:
        - layer hidden con gain coerente (tanh -> gain('tanh'), altrimenti 'relu')
        - ultimo layer (out_features == 4) con gain = 1.0 (output lineare)
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # se è l'ultimo layer (output a 4 canali: Ux, Uy, p, C) -> gain 1.0
                if m.out_features == 4:
                    nn.init.xavier_uniform_(m.weight, gain=1.0)
                else:
                    # deduci attivazione del blocco head (di solito tanh)
                    has_tanh = any(isinstance(a, nn.Tanh) for a in self.modules())
                    gain = nn.init.calculate_gain('tanh' if has_tanh else 'relu')
                    nn.init.xavier_uniform_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """
        Q: (N_q, 2+F+z_dim)
        Ritorna:
          pred: (N_q, 4) -> target standardizzati
        """
        return self.mlp(Q)

# ---------------------------------------------------------
# Modello completo PIPN
# ---------------------------------------------------------
class PIPN(nn.Module):
    """
    Modello PIPN:
      - Encoder sulle osservazioni O = [O_xy, O_feat, O_y]
      - FieldHead sulle query Q = [Q_xy, Q_feat, z]

    forward signature (pensata per batch=1 scena):
      pred_Q = model(O_xy, O_feat, O_y, Q_xy, Q_feat)

    Dove:
      O_xy   : (N_obs, 2)
      O_feat : (N_obs, F)
      O_y    : (N_obs, 4)  -- target standardizzati delle osservazioni
      Q_xy   : (N_q, 2)
      Q_feat : (N_q, F)
    """
    def __init__(
        self,
        feat_dim: int,                 # F: numero di feature geometriche per punto
        z_dim: int = 128,
        enc_hidden: List[int] = [64, 64, 128],
        head_hidden: List[int] = [256, 256, 128, 64],
        activation: Literal["tanh","relu"] = "tanh",
        pooling: Literal["mean","max","meanmax"] = "mean",
        enc_dropout: float = 0.0,
        head_dropout: float = 0.0,
        layer_norm: bool = False,
    ):
        super().__init__()

        # Encoder: input = [x,y] + geom(F) + targets(4) = F + 6
        enc_in_dim = 2 + feat_dim + 4
        self.encoder = EncoderMLP(
            in_dim=enc_in_dim,
            z_dim=z_dim,
            hidden=enc_hidden,
            activation=activation,
            pooling=pooling,
            dropout=enc_dropout,
            layer_norm=layer_norm
        )

        # Field head: input = [x,y] + geom(F) + z = F + 2 + z_dim
        head_in_dim = 2 + feat_dim + z_dim
        self.head = FieldHead(
            in_dim=head_in_dim,
            hidden=head_hidden,
            activation=activation,
            dropout= head_dropout,
            layer_norm=layer_norm,
            out_dim=4
        )

    @staticmethod
    def _concat(
        xy: torch.Tensor,
        feat: torch.Tensor,
        extra: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Concatena in modo sicuro lungo l'ultima dimensione.
        """
        parts = [xy, feat]
        if extra is not None:
            parts.append(extra)
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        O_xy: torch.Tensor,     # (N_obs, 2)
        O_feat: torch.Tensor,   # (N_obs, F)
        O_y: torch.Tensor,      # (N_obs, 4)  -- standardizzati
        Q_xy: torch.Tensor,     # (N_q, 2)
        Q_feat: torch.Tensor,   # (N_q, F)
        return_z: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Ritorna:
          pred_Q: (N_q, 4)  -- standardizzati
          (opz.) z: (z_dim,)
        """
        # Assicurati che siano float (no int/bool accidentalmente)
        O_xy   = O_xy.float()
        O_feat = O_feat.float()
        O_y    = O_y.float()
        Q_xy   = Q_xy.float()
        Q_feat = Q_feat.float()

        # ----- Encoder -----
        O_enc_in = self._concat(O_xy, O_feat, O_y)   # [N_obs, 2+F+4]
        z = self.encoder(O_enc_in)                   # [z_dim]

        # Ripeti z per tutti i punti di query
        N_q = Q_xy.shape[0]
        z_rep = z.unsqueeze(0).expand(N_q, -1)       # [N_q, z_dim]

        # ----- Head -----
        Q_in = self._concat(Q_xy, Q_feat, z_rep)     # [N_q, 2+F+z_dim]
        pred_Q = self.head(Q_in)                     # [N_q, 4]

        if return_z:
            return pred_Q, z
        return pred_Q, None

    # Comodo per logging
    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
