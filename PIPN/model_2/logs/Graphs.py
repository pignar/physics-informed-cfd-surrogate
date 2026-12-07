import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def plot_losses(log_path, out_dir="plots_fold1"):
    log_path = Path(log_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Carica il CSV
    df = pd.read_csv(log_path)

    # Verifica colonne disponibili (opzionale, per debug)
    print("Colonne trovate nel log:")
    print(df.columns.tolist())

    # -------------------------------
    # 1) Grafico: singoli contributi della loss
    # -------------------------------
    # Nomi delle colonne dei contributi (adatta se hai cambiato i nomi)
    loss_cols = [
        "train_L_sup",
        "train_L_div",
        "train_L_bc",
        "train_L_smooth",
        "train_L_tb",
        "train_L_back",
    ]

    plt.figure(figsize=(10, 6))

    for col in loss_cols:
        if col in df.columns:
            plt.plot(df["epoch"], df[col], label=col)
        else:
            print(f"ATTENZIONE: colonna {col} non trovata nel CSV, salto.")

    plt.xlabel("Epoch")
    plt.ylabel("Loss value")
    plt.title("Training loss components vs epoch (fold 1)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    comp_path = out_dir / "loss_components_fold1.png"
    plt.savefig(comp_path, dpi=200)
    plt.close()
    print(f"Salvato grafico componenti loss in: {comp_path}")

    # -------------------------------
    # 2) Grafico: loss totale vs epoca
    # -------------------------------
    if "train_loss" not in df.columns:
        raise ValueError("Colonna 'train_loss' non trovata nel CSV!")

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Total training loss")
    plt.title("Total training loss vs epoch (fold 1)")
    plt.grid(True)
    plt.tight_layout()

    tot_path = out_dir / "loss_total_fold1.png"
    plt.savefig(tot_path, dpi=200)
    plt.close()
    print(f"Salvato grafico loss totale in: {tot_path}")


if __name__ == "__main__":
    # Modifica il path se il file è in un’altra cartella
    plot_losses(Path(__file__).with_name("training_log_fold1.csv"))

