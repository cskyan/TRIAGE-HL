# -*- coding: utf-8 -*-
"""Leakage-safe loader for the audited DualSurface-RNA dataset.

The builder stores RNA labels on anchor residues and protein-interface labels
on both endpoints of each directed anchor-partner event.  It does not store a
residue-pair contact matrix, so this loader deliberately exposes endpoint
labels instead of manufacturing an outer-product target.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


_ESM_SEQUENCE_MAP_CACHE = {}


def _read_tsv(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _read_ids(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    return [line.strip().split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _resolve(root: Path, value: str) -> Path:
    path = Path(str(value))
    if path.exists():
        return path
    if not path.is_absolute():
        candidate = root / path
        if candidate.exists():
            return candidate
    # Manifests may have been synchronized from Linux to another machine.
    # Rebase by the stable dataset subdirectory rather than trusting the old
    # absolute prefix.
    parts = list(path.parts)
    for marker in (
        "seq",
        "coords",
        "labels_rna",
        "labels_protein",
        "label_masks",
        "entities",
        "partner_labels_anchor",
        "partner_labels_partner",
    ):
        if marker in parts:
            candidate = root.joinpath(*parts[parts.index(marker) :])
            if candidate.exists():
                return candidate
    return root / path.name


def _load_vector(root: Path, value: str, expected: int, name: str) -> np.ndarray:
    path = _resolve(root, value)
    if not path.exists():
        raise FileNotFoundError("%s is missing: %s" % (name, path))
    array = np.asarray(np.load(str(path)), dtype=np.float32).reshape(-1)
    if array.shape != (expected,):
        raise ValueError("%s length mismatch: expected=%d actual=%s path=%s" % (name, expected, array.shape, path))
    return array


def _load_coords(root: Path, value: str, expected: int, name: str) -> np.ndarray:
    path = _resolve(root, value)
    if not path.exists():
        raise FileNotFoundError("%s is missing: %s" % (name, path))
    array = np.asarray(np.load(str(path)), dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != expected or array.shape[1] < 3:
        raise ValueError("%s shape mismatch: expected=(%d,3+) actual=%s path=%s" % (name, expected, array.shape, path))
    return array[:, :3]


def _feature_candidates(esm_root: Path, identifiers: Iterable[str]) -> Iterable[Path]:
    seen = set()
    for identifier in identifiers:
        if not identifier:
            continue
        for name in (identifier, identifier.lower(), identifier.upper()):
            for suffix in (".npy", ".npz"):
                path = esm_root / (name + suffix)
                if path not in seen:
                    seen.add(path)
                yield path


def _load_esm_sequence_map(dataset_root: Path) -> Dict[str, str]:
    """Map manifest FASTA paths to the frozen full-sequence SHA-256 key."""
    map_path = dataset_root / "metadata" / "esm_sequence_map.tsv"
    cache_key = str(map_path.resolve()) if map_path.exists() else str(map_path)
    if cache_key in _ESM_SEQUENCE_MAP_CACHE:
        return _ESM_SEQUENCE_MAP_CACHE[cache_key]
    if not map_path.exists():
        _ESM_SEQUENCE_MAP_CACHE[cache_key] = {}
        return _ESM_SEQUENCE_MAP_CACHE[cache_key]
    rows = _read_tsv(map_path)
    mapping = {}
    stem_values = {}
    ambiguous_stems = set()
    for row in rows:
        digest = str(row.get("sequence_sha256", ""))
        if len(digest) != 64:
            raise ValueError("invalid sequence_sha256 in %s" % map_path)
        for key in (row.get("source_path", ""), row.get("resolved_path", "")):
            if key:
                mapping[str(key)] = digest
        stem = str(row.get("sequence_stem", ""))
        if stem:
            if stem in stem_values and stem_values[stem] != digest:
                ambiguous_stems.add(stem)
            else:
                stem_values[stem] = digest
    for stem, digest in stem_values.items():
        if stem not in ambiguous_stems:
            mapping[stem] = digest
    _ESM_SEQUENCE_MAP_CACHE[cache_key] = mapping
    return mapping


def _sha_embedding_path(esm_root: Path, digest: str) -> Path:
    return esm_root / "by_sha256" / digest[:2] / (digest + ".npy")


def _load_feature(
    esm_root: Path,
    identifiers: Iterable[str],
    length: int,
    d_res_in: int,
    strict: bool,
    sequence_sha256: str = "",
) -> np.ndarray:
    selected: Optional[Path] = None
    if sequence_sha256:
        candidate = _sha_embedding_path(esm_root, sequence_sha256)
        if candidate.exists():
            selected = candidate
    for candidate in _feature_candidates(esm_root, identifiers):
        if selected is not None:
            break
        if candidate.exists():
            selected = candidate
            break
    if selected is None:
        message = "missing DualSurface feature cache for identifiers=%s under %s" % (list(identifiers), esm_root)
        if strict:
            raise FileNotFoundError(message)
        return np.zeros((length, d_res_in), dtype=np.float32)
    loaded = np.load(str(selected), allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            key = "representations" if "representations" in loaded.files else loaded.files[0]
            feature = np.asarray(loaded[key], dtype=np.float32)
        finally:
            loaded.close()
    else:
        feature = np.asarray(loaded, dtype=np.float32)
    if feature.ndim == 3 and feature.shape[0] == 1:
        feature = feature[0]
    if feature.ndim != 2 or feature.shape[0] != length:
        raise ValueError("feature shape mismatch: expected=(%d,D) actual=%s path=%s" % (length, feature.shape, selected))
    if feature.shape[1] < d_res_in:
        feature = np.pad(feature, ((0, 0), (0, d_res_in - feature.shape[1])))
    elif feature.shape[1] > d_res_in:
        feature = feature[:, :d_res_in]
    return feature.astype(np.float32, copy=False)


class DualSurfaceDataset(Dataset):
    """Directed anchor-partner events from one frozen DualSurface fold."""

    def __init__(
        self,
        dataset_root: str,
        esm_dir: str,
        d_res_in: int,
        fold: int,
        split: str,
        max_len: int = 1024,
        max_items: int = 0,
        strict_features: bool = True,
        require_train_ready: bool = True,
        mode: str = "full",
    ):
        self.root = Path(dataset_root)
        self.esm_root = Path(esm_dir)
        self.d_res_in = int(d_res_in)
        self.max_len = int(max_len)
        self.strict_features = bool(strict_features)
        self.esm_sequence_map = _load_esm_sequence_map(self.root)
        if self.strict_features and not self.esm_sequence_map:
            raise RuntimeError(
                "DualSurface ESM sequence map is missing or empty: %s"
                % (self.root / "metadata" / "esm_sequence_map.tsv")
            )
        self.mode = str(mode)
        if self.mode not in {"full", "union"}:
            raise ValueError("DualSurface mode must be 'full' or 'union'")

        qc_path = self.root / "metadata" / "qc_report.json"
        if require_train_ready:
            if not qc_path.exists():
                raise RuntimeError("DualSurface audit is missing: %s" % qc_path)
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
            if not bool(qc.get("train_ready", False)) or qc.get("hard_errors"):
                raise RuntimeError("DualSurface is not train-ready according to %s" % qc_path)

        anchor_manifest = self.root / "metadata" / "dualsurface_manifest_clustered.tsv"
        partner_manifest = self.root / "metadata" / "partner_manifest_clustered.tsv"
        if not anchor_manifest.exists():
            anchor_manifest = self.root / "metadata" / "dualsurface_manifest.tsv"
        if not partner_manifest.exists():
            partner_manifest = self.root / "metadata" / "partner_manifest.tsv"
        anchors = {row["sample_id"]: row for row in _read_tsv(anchor_manifest)}
        partners = {row["pair_sample_id"]: row for row in _read_tsv(partner_manifest)}

        split_path = self.root / "splits" / ("fold_%d" % int(fold)) / ("partners_%s.txt" % split)
        ids = _read_ids(split_path)
        missing = [sample_id for sample_id in ids if sample_id not in partners]
        if missing:
            raise RuntimeError("%d split IDs are absent from partner manifest; first=%s" % (len(missing), missing[0]))
        self.rows = []
        for sample_id in ids:
            partner = partners[sample_id]
            anchor_id = partner["anchor_sample_id"]
            if anchor_id not in anchors:
                raise RuntimeError("anchor %s for event %s is absent from anchor manifest" % (anchor_id, sample_id))
            self.rows.append((anchors[anchor_id], partner))
        if max_items and int(max_items) > 0:
            self.rows = self.rows[: int(max_items)]
        if not self.rows:
            raise RuntimeError("DualSurface split is empty: fold=%d split=%s" % (int(fold), split))
        self.anchor_event_counts = Counter(partner["anchor_sample_id"] for _, partner in self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def _sequence_digest(self, manifest_path: str) -> str:
        digest = self.esm_sequence_map.get(str(manifest_path), "")
        if digest:
            return digest
        resolved = _resolve(self.root, manifest_path)
        digest = self.esm_sequence_map.get(str(resolved), "")
        if digest:
            return digest
        return self.esm_sequence_map.get(Path(str(manifest_path)).stem, "")

    def __getitem__(self, index: int) -> Dict:
        anchor, partner = self.rows[index]
        if int(partner["anchor_length"]) != int(anchor["sequence_length"]):
            raise ValueError(
                "anchor length mismatch for %s: anchor_manifest=%s partner_manifest=%s"
                % (partner["pair_sample_id"], anchor["sequence_length"], partner["anchor_length"])
            )
        la = min(int(anchor["sequence_length"]), self.max_len)
        lb = min(int(partner["partner_length"]), self.max_len)
        anchor_seq_stem = Path(anchor["sequence_path"]).stem
        partner_seq_stem = Path(partner["partner_sequence_path"]).stem
        anchor_digest = self._sequence_digest(anchor["sequence_path"])
        partner_digest = self._sequence_digest(partner["partner_sequence_path"])
        if self.strict_features and not anchor_digest:
            raise KeyError("anchor FASTA is absent from ESM sequence map: %s" % anchor["sequence_path"])
        if self.strict_features and not partner_digest:
            raise KeyError("partner FASTA is absent from ESM sequence map: %s" % partner["partner_sequence_path"])
        res_a = _load_feature(
            self.esm_root,
            (anchor["sample_id"], anchor_seq_stem, anchor.get("exact_sequence_group", "")),
            int(anchor["sequence_length"]),
            self.d_res_in,
            self.strict_features,
            anchor_digest,
        )[:la]
        res_b = _load_feature(
            self.esm_root,
            (partner_seq_stem, partner["partner_entity_id"]),
            int(partner["partner_length"]),
            self.d_res_in,
            self.strict_features,
            partner_digest,
        )[:lb]
        rna_a = _load_vector(self.root, anchor["rna_label_path"], int(anchor["sequence_length"]), "RNA label")[:la]
        union_a = _load_vector(self.root, anchor["protein_union_label_path"], int(anchor["sequence_length"]), "union label")[:la]
        interface_a = _load_vector(self.root, partner["anchor_label_path"], int(partner["anchor_length"]), "anchor interface label")[:la]
        interface_b = _load_vector(self.root, partner["partner_label_path"], int(partner["partner_length"]), "partner interface label")[:lb]
        label_mask_a = _load_vector(self.root, anchor["mask_path"], int(anchor["sequence_length"]), "anchor label mask")[:la]
        coords_a = _load_coords(self.root, anchor["coords_path"], int(anchor["sequence_length"]), "anchor coords")[:la]
        coords_b = _load_coords(self.root, partner["partner_coords_path"], int(partner["partner_length"]), "partner coords")[:lb]

        if self.mode == "union":
            # Union-surface ablation: one undifferentiated local target.  The
            # full mode keeps RNA and partner-interface endpoints separate.
            union_a = np.maximum(rna_a, union_a)

        metric_target_a = union_a if self.mode == "union" else rna_a
        return {
            "protein_A": anchor["sample_id"],
            "protein_B": partner_seq_stem,
            "pair_id": partner["pair_sample_id"],
            "pdb_id": partner["pdb_id"],
            "dualsurface_mode": self.mode,
            "resA": torch.from_numpy(res_a),
            "resB": torch.from_numpy(res_b),
            "coordsA": torch.from_numpy(coords_a.copy()),
            "coordsB": torch.from_numpy(coords_b.copy()),
            "maskA": torch.ones(la, dtype=torch.float32),
            "maskB": torch.ones(lb, dtype=torch.float32),
            "y_rna_A": torch.from_numpy(rna_a.copy()),
            "y_union_A": torch.from_numpy(union_a.copy()),
            "y_res_A": torch.from_numpy(metric_target_a.copy()),
            "y_res_A_mask": torch.from_numpy(label_mask_a.copy()),
            "y_interface_A": torch.from_numpy(interface_a.copy()),
            "y_interface_B": torch.from_numpy(interface_b.copy()),
            "y_dualsurface_A_mask": torch.from_numpy(label_mask_a.copy()),
            "anchor_weight": torch.tensor(float(anchor["sample_weight"]), dtype=torch.float32),
            "rna_weight": torch.tensor(
                float(anchor["sample_weight"]) / float(self.anchor_event_counts[anchor["sample_id"]]),
                dtype=torch.float32,
            ),
            "event_weight": torch.tensor(float(partner["event_weight"]), dtype=torch.float32),
        }
