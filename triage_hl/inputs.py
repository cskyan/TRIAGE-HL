"""Read prepared residue features and pair assignments."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


def pairs(folder, split):
    path = folder / f"{split}.tsv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    required = {"protein_A", "protein_B", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path.name} requires protein_A, protein_B and label")
    seen = set()
    for row in rows:
        a, b = row["protein_A"], row["protein_B"]
        if any(not uid or uid in (".", "..") or any(c in uid for c in "\\/:") for uid in (a, b)):
            raise ValueError("Expected plain protein identifiers")
        key = tuple(sorted((a, b)))
        if key in seen or row["label"] not in {"0", "1"}:
            raise ValueError(f"Invalid or duplicate pair in {path.name}: {key}")
        seen.add(key)
        row.setdefault("pair_id", "__".join((a, b)))
    return rows


class Embeddings:
    def __init__(self, folder, sequences=None):
        self.folder = folder
        self.sequences = sequences

    @lru_cache(maxsize=64)
    def __getitem__(self, uid):
        with np.load(self.folder / f"{uid}.npz", allow_pickle=False) as data:
            arr = np.asarray(data["embedding"], dtype=np.float32)
            sequence = str(data["sequence"].item())
        if arr.shape != (len(sequence), 1280) or not 1 <= len(sequence) <= 512 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid Expanded embedding for {uid}")
        lines = (self.sequences / f"{uid}.fa").read_text(encoding="ascii").splitlines()
        if sum(line.startswith(">") for line in lines) != 1 or not lines[0].startswith(">"):
            raise ValueError(f"Expected one FASTA record for {uid}")
        if "".join(line.strip().upper() for line in lines[1:])[:512] != sequence:
            raise ValueError(f"Sequence and embedding differ for {uid}")
        return arr


class BernettFeatures:
    def __init__(self, folder):
        self.folder = folder

    @lru_cache(maxsize=64)
    def get(self, uid):
        matrix = np.load(self.folder / f"{uid}.npy", allow_pickle=False)
        if matrix.ndim != 2 or matrix.shape[1] != 1309 or len(matrix) == 0:
            raise ValueError(f"Expected a nonempty 1309-column Bernett feature matrix for {uid}")
        matrix = np.asarray(matrix[:512], dtype=np.float32)
        if not np.isfinite(matrix).all() or np.any(matrix[:, -1] != 0):
            raise ValueError(f"Invalid Bernett features for {uid}")
        return torch.from_numpy(matrix)

