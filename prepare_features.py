"""Prepare per-protein features for TRIAGE-HL from single-record FASTA files."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from triage_hl.features import ESMEmbedder, read_fasta, sequence_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("expanded", "bernett", "surface"))
    parser.add_argument("--sequences", type=Path, metavar="...", required=True, help="One FASTA file per protein ID")
    parser.add_argument("--esm", type=Path, metavar="...", required=True, help="Official esm2_t33_650M_UR50D.pt weights")
    parser.add_argument("--output", type=Path, metavar="...", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pssm", type=Path, metavar="...", help="Per-protein 20-channel arrays for Bernett")
    parser.add_argument("--dssp", type=Path, metavar="...", help="Per-protein eight-state arrays for Bernett")
    args = parser.parse_args()
    if args.task == "bernett" and (not args.pssm or not args.dssp):
        parser.error("Bernett features require both --pssm and --dssp")
    files = sorted(p for p in args.sequences.iterdir() if p.suffix.lower() in {".fa", ".faa", ".fasta"})
    if not files or len(files) != len({p.stem for p in files}):
        parser.error("Supply one uniquely named FASTA file per protein")
    model = ESMEmbedder(args.esm, args.device, "float16" if args.task != "bernett" else "float32", "float32")
    written = set()
    for f in files:
        seq = read_fasta(f)
        uid = f.stem
        if args.task == "surface":
            digest = sequence_sha256(seq)
            dest = args.output / "by_sha256" / digest[:2] / (digest + ".npy")
            if dest in written:
                continue
        else:
            dest = args.output / (uid + (".npz" if args.task == "expanded" else ".npy"))
        if dest.exists():
            raise FileExistsError(f"Feature file already exists: {dest}")
        limits = {"expanded": 512, "bernett": 1022}
        seq_input = seq[:limits[args.task]] if args.task in limits else seq
        if args.task == "surface" and len(seq_input) > 1000:
            x = model.embed_long(digest, seq_input, 1000, 256)
        else:
            x = model.embed_short_batch([(uid, seq_input)])[0]
        if args.task == "bernett":
            n = min(512, len(seq))
            aa = np.load(args.pssm / (uid + ".npy"), allow_pickle=False)[:n]
            ss = np.load(args.dssp / (uid + ".npy"), allow_pickle=False)[:n]
            if aa.shape != (n, 20) or ss.shape != (n, 8):
                raise ValueError(f"Missing residue annotation rows or channels for {uid}")
            if not np.isin(ss, [0, 1]).all() or not np.all(ss.sum(1) == 1):
                raise ValueError(f"Expected HGIEBTSC one-hot DSSP rows for {uid}")
            x = np.concatenate([x[:n], aa, ss, np.zeros((n, 1))], axis=1).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite features for {uid}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            with part.open("wb") as stream:
                if args.task == "expanded":
                    np.savez_compressed(stream, sequence=np.asarray(seq_input), embedding=x)
                else:
                    np.save(stream, x, allow_pickle=False)
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
        written.add(dest)
    print(f"Wrote {len(written)} protein feature files.")


if __name__ == "__main__":
    main()

