from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

#Esempi di utilizzo: python make_figures_cap6_new.py --fold 3 --scene 190


def build_scene_name(scene: str | int) -> str:
    """
    Converte la scena nel formato XXXX.
    Esempi:
      190   -> '0190'
      '190' -> '0190'
      '0190'-> '0190'
    """
    s = str(scene).strip()
    if s.lower().startswith("simulazione_"):
        s = s.split("_")[-1]
    return s.zfill(4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Esporta in PDF la figura C.png (GT / Pred / Error) "
            "da viz/foldX/viz_test_scene_XXXX/ verso Figures_Cap_6_New/."
        )
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=3,
        help="Fold da cui prendere la figura (default: 3).",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="0190",
        help="ID scena (es. 0190 oppure Simulazione_0190). Default: 0190.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI del PDF esportato (default: 300).",
    )
    args = parser.parse_args()

    model_dir = Path(__file__).resolve().parent
    scene_id = build_scene_name(args.scene)

    src_png = (
        model_dir
        / "viz"
        / f"fold{args.fold}"
        / f"viz_test_scene_{scene_id}"
        / "C.png"
    )

    out_dir = model_dir / "Figures_Cap_6_New"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_pdf = out_dir / f"C_fold{args.fold}_scene_{scene_id}.pdf"

    if not src_png.exists():
        raise FileNotFoundError(
            f"Immagine non trovata:\n{src_png}\n"
            "Controlla fold, scena e struttura delle cartelle."
        )

    # Apertura e conversione in RGB per esportazione PDF robusta
    with Image.open(src_png) as img:
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(out_pdf, "PDF", resolution=args.dpi)

    print("=== EXPORT COMPLETATO ===")
    print(f"Sorgente PNG : {src_png}")
    print(f"Output PDF   : {out_pdf}")


if __name__ == "__main__":
    main()