import os, sys, random
from pathlib import Path

# create_splits.py – versione senza docstring che crea:
# test.txt fisso + 5 fold distinti con train/val

def parse_args(argv):
    if len(argv) < 3:
        print("Uso: python create_splits.py <ROOT> <OUTDIR> [--k 5] [--test-frac 0.10] [--seed 42]")
        sys.exit(1)
    root = Path(argv[1])
    outdir = Path(argv[2])
    k = 5
    test_frac = 0.10
    seed = 42
    i = 3
    while i < len(argv):
        if argv[i] == "--k":
            k = int(argv[i+1]); i += 2
        elif argv[i] == "--test-frac":
            test_frac = float(argv[i+1]); i += 2
        elif argv[i] == "--seed":
            seed = int(argv[i+1]); i += 2
        else:
            print(f"Argomento sconosciuto: {argv[i]}")
            sys.exit(1)
    return root, outdir, k, test_frac, seed

def list_scenes(root: Path):
    # Cartelle tipo .../Simulazione_... contenenti i file della scena
    scenes = sorted([str(p) for p in root.rglob("Simulazione_*") if p.is_dir()])
    if not scenes:
        raise SystemExit(f"Nessuna scena trovata sotto {root}")
    return scenes

def write_list(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(it + "\n")

def main():
    root, outdir, k, test_frac, seed = parse_args(sys.argv)
    scenes = list_scenes(root)

    # Shuffle riproducibile
    random.seed(seed)
    random.shuffle(scenes)

    # Test fisso (test_frac del totale)
    n_total = len(scenes)
    n_test = max(1, int(round(n_total * test_frac)))
    test = scenes[:n_test]
    rest = scenes[n_test:]

    # Suddividi il restante in k blocchi ~uguali
    n_rest = len(rest)
    blocks = []
    block_size = (n_rest + k - 1) // k  # ceil
    for i in range(k):
        s = i * block_size
        e = min(n_rest, (i + 1) * block_size)
        if s < e:
            blocks.append(rest[s:e])

    # Scrivi test fisso
    write_list(outdir / "test.txt", test)

    # Per ogni fold i: val = blocco i, train = tutti gli altri blocchi
    for i in range(len(blocks)):
        fold_dir = outdir / f"fold{i+1}"
        val = blocks[i]
        train = [x for j, blk in enumerate(blocks) if j != i for x in blk]
        write_list(fold_dir / "train.txt", train)
        write_list(fold_dir / "val.txt", val)

    # Messaggio riepilogo
    print(f"Totale scene: {n_total}")
    print(f"Test fisso: {len(test)}  |  Restanti: {len(rest)}  |  k={k}  |  blocchi effettivi={len(blocks)}")
    for i in range(len(blocks)):
        print(f"fold{i+1}: train={sum(len(b) for j,b in enumerate(blocks) if j!=i)}  val={len(blocks[i])}")
    print(f"Output in: {outdir}")

if __name__ == "__main__":
    main()
