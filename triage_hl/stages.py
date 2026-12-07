from __future__ import annotations
import csv
import gzip
import itertools
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from .dualsurface import DualSurfaceDataset
from .model import TRIAGEConfig, TriageHL
from .losses import compute_joint_loss
from .io import checkpoint_config
from .settings import dualsurface_formal_config, topk_engineering_data_config, feature_spec

DUALSURFACE_FORMAL_FOLDS = tuple(range(5))


STAGE_CKPT = {
    "debug": "triage_debug.pt",
    "struct_pretrain": "triage_stage1_struct.pt",
    "pair_fusion": "triage_stage2_pair.pt",
    "joint_finetune": "triage_final.pt",
    "l1_graphrbf": "triage_l1_dest.pt",
    "l1_rbp400": "triage_l1_rbp400_binary.pt",
    "l1_rbp400_topk": "triage_l1_rbp400_topk.pt",
    "rbp400_triage": "triage_rbp400_triage.pt",
    "dualsurface_pretrain": "triage_dualsurface_pretrain.pt",
}


TOPK_ENGINEERING_CKPT = {
    "struct_pretrain": "triage_topk_stage1_struct.pt",
    "pair_fusion": "triage_topk_stage2_pair.pt",
    "joint_finetune": "triage_topk_final.pt",
}


RBP400_L1_STAGES = ("l1_rbp400", "l1_rbp400_topk")


RBP400_TRIAGE_STAGES = ("rbp400_triage",)


RBP400_STAGES = RBP400_L1_STAGES + RBP400_TRIAGE_STAGES


TOPK_STAGES = ("l1_rbp400_topk",)


L1_STAGES = ("l1_graphrbf",) + RBP400_L1_STAGES


DUALSURFACE_STAGES = ("dualsurface_pretrain",)


AA20 = list("ARNDCQEGHILKMFPSTWYV")


SS8 = ["H", "G", "I", "E", "B", "T", "S", "C"]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_table(path: Path) -> pd.DataFrame:
    first = ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                first = line.strip()
                break
    if first.startswith("#") and "\t" not in first:
        header = first.lstrip("#").strip().split()
        return pd.read_csv(path, sep=r"\s+", comment="#", names=header, engine="python")
    df = pd.read_csv(path, sep="\t")
    if df.shape[1] == 1 and " " in str(df.columns[0]):
        return pd.read_csv(path, sep=r"\s+", engine="python")
    return df


def parse_fasta_lengths(path: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    cur = None
    seq = []
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    out[cur] = len("".join(seq))
                cur = line[1:].split()[0]
                seq = []
            else:
                seq.append(re.sub("[^A-Za-z]", "", line))
        if cur is not None:
            out[cur] = len("".join(seq))
    return out


def first_col(df: pd.DataFrame, names: List[str], default: Optional[str] = None) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return default


def load_pssm_map(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    df = read_table(path)
    uid_col = first_col(df, ["uid", "chain_uid", "protein", "protein_id", "id"], df.columns[0])
    val_cols = [c for c in AA20 if c in df.columns]
    if len(val_cols) != 20:
        skip = {uid_col.lower(), "idx", "pos", "aa", "residue"}
        val_cols = [c for c in df.columns if c.lower() not in skip and pd.api.types.is_numeric_dtype(df[c])][:20]
    if len(val_cols) < 20:
        raise RuntimeError(f"{path} has no 20-column PSSM representation.")
    out = {}
    for uid, sub in df.groupby(uid_col, sort=False):
        out[str(uid)] = sub[val_cols[:20]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return out


def load_esm_map(esm_dir: Path, max_len: int = 0) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    if not esm_dir or not Path(esm_dir).exists():
        return out
    for f in sorted(Path(esm_dir).glob("*.npy")):
        try:
            arr = np.load(f).astype(np.float32)
        except Exception as exc:
            print(f"[esm][warn] skip {f}: {exc}", flush=True)
            continue
        if arr.ndim != 2 or arr.shape[1] <= 0:
            print(f"[esm][warn] skip {f}: bad shape={arr.shape}", flush=True)
            continue
        if max_len > 0 and arr.shape[0] > max_len:
            arr = arr[:max_len]
        out[f.stem] = arr
    print(f"[esm] loaded={len(out)} dir={esm_dir}", flush=True)
    return out


def load_dssp_map(path: Path, use_rsa: bool = True, use_ss: bool = True) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    df = read_table(path)
    uid_col = first_col(df, ["chain_uid", "uid", "protein", "protein_id", "id"], df.columns[0])
    ss_col = first_col(df, ["ss", "sec", "secondary_structure"])
    rsa_col = first_col(df, ["rsa", "rasa", "rel_asa"])
    out = {}
    for uid, sub in df.groupby(uid_col, sort=False):
        parts = []
        if use_ss:
            ss = sub[ss_col].astype(str).str.strip().str.upper().tolist() if ss_col else ["C"] * len(sub)
            arr = np.zeros((len(sub), len(SS8)), dtype=np.float32)
            for i, s in enumerate(ss):
                s = s if s in SS8 else "C"
                arr[i, SS8.index(s)] = 1.0
            parts.append(arr)
        if use_rsa:
            rsa = pd.to_numeric(sub[rsa_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) if rsa_col else np.zeros(len(sub), dtype=np.float32)
            parts.append(rsa.reshape(-1, 1))
        if parts:
            out[str(uid)] = np.concatenate(parts, axis=1).astype(np.float32)
    return out


def make_residue_feature(
    uid: str,
    esm: Dict[str, np.ndarray],
    pssm: Dict[str, np.ndarray],
    dssp: Dict[str, np.ndarray],
    lengths: Dict[str, int],
    d_res_in: int,
) -> torch.Tensor:
    arrays = []
    if uid in esm:
        arrays.append(esm[uid])
    if uid in pssm:
        arrays.append(pssm[uid])
    if uid in dssp:
        arrays.append(dssp[uid])
    if arrays:
        L = max(a.shape[0] for a in arrays)
    else:
        L = int(lengths.get(uid, 1))
    fixed = []
    for a in arrays:
        if a.shape[0] < L:
            a = np.pad(a, ((0, L - a.shape[0]), (0, 0)))
        elif a.shape[0] > L:
            a = a[:L]
        fixed.append(a)
    feat = np.concatenate(fixed, axis=1) if fixed else np.zeros((L, 0), dtype=np.float32)
    if feat.shape[1] < d_res_in:
        feat = np.pad(feat, ((0, 0), (0, d_res_in - feat.shape[1])))
    elif feat.shape[1] > d_res_in:
        feat = feat[:, :d_res_in]
    return torch.from_numpy(feat.astype(np.float32))


def truncate_feature(feat: torch.Tensor, max_len: int) -> torch.Tensor:
    if max_len and max_len > 0 and feat.size(0) > max_len:
        return feat[:max_len].contiguous()
    return feat


class TriagePairDataset(Dataset):
    def __init__(self, cfg: TRIAGEConfig, max_items: int = 0):
        fourpack = Path(cfg.pair_fourpack_dir)
        shapes = read_table(fourpack / "tuna.shapes.tsv")
        self.a_col = first_col(shapes, ["A_uid", "protein_A", "uidA", "a", "protA"])
        self.b_col = first_col(shapes, ["B_uid", "protein_B", "uidB", "b", "protB"])
        self.pair_col = first_col(shapes, ["pair_id", "id", "pair"], shapes.columns[0])
        self.y_col = first_col(shapes, ["label", "y_pair", "has_contact", "target"])
        if not self.a_col or not self.b_col:
            raise RuntimeError(f"Cannot find pair columns in {fourpack / 'tuna.shapes.tsv'}: {list(shapes.columns)}")
        self.positive_pair_ids = set()
        contacts_path = fourpack / "tuna.contacts.tsv"
        if self.y_col is None and contacts_path.exists():
            contacts = read_table(contacts_path)
            c_pair = first_col(contacts, ["pair_id", "id", "pair"], contacts.columns[0])
            self.positive_pair_ids = set(contacts[c_pair].astype(str).tolist())
        if max_items and max_items > 0:
            shapes = shapes.iloc[:max_items].copy()
        self.rows = shapes.reset_index(drop=True)
        self.lengths = parse_fasta_lengths(fourpack / "tuna.seq.fasta")
        self.esm = load_esm_map(Path(cfg.pair_esm_dir), max_len=cfg.max_pair_len) if getattr(cfg, "use_esm", True) else {}
        self.pssm = load_pssm_map(fourpack / "tuna.all.pssm.tsv") if cfg.use_pair_pssm else {}
        self.dssp = load_dssp_map(fourpack / "tuna.all.dssp.tsv", use_rsa=cfg.use_pair_dssp_rsa, use_ss=cfg.use_pair_dssp_ss)
        self.coords_dir = fourpack.parent / "coords"
        self.cfg = cfg

    def __len__(self):
        return len(self.rows)

    def _coords(self, uid: str, length: int) -> torch.Tensor:
        if length <= 0:
            return torch.empty(0, 3, dtype=torch.float32)
        for name in (uid, uid.lower(), uid.upper()):
            path = self.coords_dir / f"{name}.npy"
            if not path.exists():
                continue
            try:
                arr = np.load(path).astype(np.float32)
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] < 3:
                continue
            arr = arr[:, :3]
            if arr.shape[0] >= length:
                return torch.from_numpy(arr[:length].copy())
            pad = np.full((length - arr.shape[0], 3), np.nan, dtype=np.float32)
            return torch.from_numpy(np.concatenate([arr, pad], axis=0))
        return torch.full((length, 3), float("nan"), dtype=torch.float32)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows.iloc[idx]
        a = str(r[self.a_col])
        b = str(r[self.b_col])
        pair_id = str(r[self.pair_col]) if self.pair_col else f"{a}__{b}"
        resA = truncate_feature(make_residue_feature(a, self.esm, self.pssm, self.dssp, self.lengths, self.cfg.d_res_in), self.cfg.max_pair_len)
        resB = truncate_feature(make_residue_feature(b, self.esm, self.pssm, self.dssp, self.lengths, self.cfg.d_res_in), self.cfg.max_pair_len)
        coordsA = self._coords(a, resA.size(0))
        coordsB = self._coords(b, resB.size(0))
        y = float(r[self.y_col]) if self.y_col else float(pair_id in self.positive_pair_ids)
        return {
            "protein_A": a,
            "protein_B": b,
            "pair_id": pair_id,
            "resA": resA,
            "resB": resB,
            "coordsA": coordsA,
            "coordsB": coordsB,
            "maskA": torch.ones(resA.size(0)),
            "maskB": torch.ones(resB.size(0)),
            "y_pair": torch.tensor(y, dtype=torch.float32),
        }


class TriageSiteDataset(Dataset):
    def __init__(self, cfg: TRIAGEConfig, max_items: int = 0):
        site = Path(cfg.site_global_dir)
        contacts = read_table(site / "contacts.tsv")
        self.pair_col = first_col(contacts, ["pair_id", "complex", "id"], contacts.columns[0])
        self.a_col = first_col(contacts, ["A_chain", "chainA", "A_uid", "uidA"])
        self.b_col = first_col(contacts, ["B_chain", "chainB", "B_uid", "uidB"])
        self.i_col = first_col(contacts, ["i", "i_idx", "residue_A_index", "resA_idx", "idxA", "A_idx"])
        self.j_col = first_col(contacts, ["j", "j_idx", "residue_B_index", "resB_idx", "idxB", "B_idx"])
        if not all([self.pair_col, self.i_col, self.j_col]):
            raise RuntimeError(f"Cannot find site contact columns in {site / 'contacts.tsv'}: {list(contacts.columns)}")
        pairs = []
        for pair_id, sub in contacts.groupby(self.pair_col, sort=False):
            first = sub.iloc[0]
            pair_s = str(pair_id)
            a_chain = str(first[self.a_col]) if self.a_col else f"{pair_s}_A"
            b_chain = str(first[self.b_col]) if self.b_col else f"{pair_s}_B"
            pairs.append((pair_s, a_chain, b_chain, sub[[self.i_col, self.j_col]].copy()))
        if max_items and max_items > 0:
            pairs = pairs[:max_items]
        self.pairs = pairs
        self.esm = load_esm_map(Path(cfg.site_esm_dir), max_len=cfg.max_site_len) if getattr(cfg, "use_esm", True) else {}
        self.pssm = load_pssm_map(site / "pssm.all.tsv") if cfg.use_site_pssm else {}
        self.dssp = load_dssp_map(site / "dssp.all.tsv", use_rsa=cfg.use_site_dssp_rsa, use_ss=cfg.use_site_dssp_ss)
        self.lengths = {uid: arr.shape[0] for uid, arr in self.dssp.items()}
        for uid, arr in self.esm.items():
            self.lengths.setdefault(uid, arr.shape[0])
        for uid, arr in self.pssm.items():
            self.lengths.setdefault(uid, arr.shape[0])
        self.cfg = cfg

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict:
        pair_id, a, b, contacts = self.pairs[idx]
        resA = truncate_feature(make_residue_feature(a, self.esm, self.pssm, self.dssp, self.lengths, self.cfg.d_res_in), self.cfg.max_site_len)
        resB = truncate_feature(make_residue_feature(b, self.esm, self.pssm, self.dssp, self.lengths, self.cfg.d_res_in), self.cfg.max_site_len)
        y2d = torch.zeros(resA.size(0), resB.size(0), dtype=torch.float32)
        ii = pd.to_numeric(contacts[self.i_col], errors="coerce").dropna().astype(int).tolist()
        jj = pd.to_numeric(contacts[self.j_col], errors="coerce").dropna().astype(int).tolist()
        for i, j in zip(ii, jj):
            i0, j0 = int(i) - 1, int(j) - 1
            if 0 <= i0 < y2d.size(0) and 0 <= j0 < y2d.size(1):
                y2d[i0, j0] = 1.0
        return {
            "complex": pair_id,
            "protein_A": a,
            "protein_B": b,
            "resA": resA,
            "resB": resB,
            "maskA": torch.ones(resA.size(0)),
            "maskB": torch.ones(resB.size(0)),
            "y2d": y2d,
            "y_res_A": y2d.max(dim=1).values,
            "y_res_B": y2d.max(dim=0).values,
            "y_pair": torch.tensor(float(y2d.sum() > 0), dtype=torch.float32),
        }


def collate_pad(batch):
    out = {}
    tensor_keys = [k for k, v in batch[0].items() if torch.is_tensor(v)]
    for k in batch[0]:
        if k not in tensor_keys:
            out[k] = [b[k] for b in batch]
    for k in tensor_keys:
        if k == "y_pair":
            out[k] = torch.stack([b[k] for b in batch]).view(-1)
        elif k == "y2d":
            la = max(b[k].shape[0] for b in batch)
            lb = max(b[k].shape[1] for b in batch)
            out[k] = torch.stack([torch.nn.functional.pad(b[k], (0, lb - b[k].shape[1], 0, la - b[k].shape[0])) for b in batch])
        elif batch[0][k].dim() == 1:
            L = max(b[k].shape[0] for b in batch)
            out[k] = torch.stack([torch.nn.functional.pad(b[k], (0, L - b[k].shape[0])) for b in batch])
        elif batch[0][k].dim() == 2:
            L = max(b[k].shape[0] for b in batch)
            out[k] = torch.stack([torch.nn.functional.pad(b[k], (0, 0, 0, L - b[k].shape[0])) for b in batch])
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def batch_to_device(batch: Dict, device: torch.device) -> Dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def residue_supervision_mask(batch: Dict, side: str) -> torch.Tensor:
    target = batch[f"y_res_{side}"]
    sequence_mask = batch.get(f"mask{side}", torch.ones_like(target)) > 0.5
    label_mask = batch.get(f"y_res_{side}_mask")
    if label_mask is not None:
        sequence_mask = sequence_mask & (label_mask > 0.5)
    return sequence_mask


def forward_batch(model: TriageHL, batch: Dict) -> Dict:
    return model(
        resA=batch["resA"],
        maskA=batch.get("maskA"),
        chainA=batch.get("chainA"),
        coordsA=batch.get("coordsA"),
        resB=batch["resB"],
        maskB=batch.get("maskB"),
        chainB=batch.get("chainB"),
        coordsB=batch.get("coordsB"),
    )


def binary_metrics(prob: torch.Tensor, y: torch.Tensor, thr: float = 0.5) -> Dict[str, float]:
    prob = prob.detach().float().cpu().view(-1)
    y = y.detach().float().cpu().view(-1)
    pred = (prob >= thr).float()
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1.0, tp + tn + fp + fn)
    prec = tp / max(1.0, tp + fp)
    rec = tp / max(1.0, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    denom = math.sqrt(max(1e-8, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0
    order = torch.argsort(prob, descending=True)
    yy = y[order]
    if yy.sum() > 0:
        precision_curve = torch.cumsum(yy, 0) / torch.arange(1, yy.numel() + 1, dtype=torch.float32)
        auprc = float((precision_curve * yy).sum() / yy.sum())
    else:
        auprc = 0.0
    n_pos = float(y.sum())
    n_neg = float(y.numel() - y.sum())
    if n_pos > 0 and n_neg > 0:
        tp_curve = torch.cumsum(yy, 0)
        fp_curve = torch.cumsum(1.0 - yy, 0)
        tpr = tp_curve / max(n_pos, 1.0)
        fpr = fp_curve / max(n_neg, 1.0)
        tpr = torch.cat([torch.tensor([0.0]), tpr, torch.tensor([1.0])])
        fpr = torch.cat([torch.tensor([0.0]), fpr, torch.tensor([1.0])])
        auroc = float(torch.trapz(tpr, fpr))
    else:
        auroc = float("nan")
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1, "mcc": mcc, "auprc": auprc, "auroc": auroc}


def _ceil_fraction_len(length: int, denom: int) -> int:
    return max(1, int(math.ceil(max(1, int(length)) / float(max(1, int(denom))))))


def residue_topk_metrics(prob: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    prob = prob.detach().float().cpu()
    y = y.detach().float().cpu()
    mask = mask.detach().cpu().bool()
    sums = {
        "l1_recall_l5": 0.0,
        "l1_recall_l10": 0.0,
        "l1_precision_10": 0.0,
        "l1_hit_2": 0.0,
        "l1_hit_20": 0.0,
    }
    n = 0
    for b in range(prob.size(0)):
        valid = mask[b]
        if valid.sum().item() <= 0:
            continue
        p = prob[b][valid]
        lab = (y[b][valid] > 0.5).float()
        positives = float(lab.sum().item())
        if positives <= 0:
            continue
        L = int(p.numel())

        def hits_at(k: int) -> float:
            kk = max(1, min(int(k), L))
            idx = torch.topk(p, kk, largest=True).indices
            return float(lab[idx].sum().item())

        h_l5 = hits_at(_ceil_fraction_len(L, 5))
        h_l10 = hits_at(_ceil_fraction_len(L, 10))
        h_10 = hits_at(10)
        h_2 = hits_at(2)
        h_20 = hits_at(20)
        sums["l1_recall_l5"] += h_l5 / max(1.0, positives)
        sums["l1_recall_l10"] += h_l10 / max(1.0, positives)
        sums["l1_precision_10"] += h_10 / float(max(1, min(10, L)))
        sums["l1_hit_2"] += 1.0 if h_2 > 0 else 0.0
        sums["l1_hit_20"] += 1.0 if h_20 > 0 else 0.0
        n += 1
    if n <= 0:
        return {**sums, "l1_topk_n": 0.0}
    out = {k: v / n for k, v in sums.items()}
    out["l1_topk_n"] = float(n)
    return out


def apply_l1_ager(prob: torch.Tensor, coords: Optional[torch.Tensor], mask: torch.Tensor, cfg: TRIAGEConfig) -> torch.Tensor:
    if not bool(getattr(cfg, "l1_ager_enable", False)) or coords is None:
        return prob
    p = prob.detach().float()
    c = coords.detach().float().to(device=p.device)
    m = mask.detach().to(device=p.device).bool()
    if c.dim() != 3 or c.shape[:2] != p.shape:
        return prob
    finite = torch.isfinite(c).all(dim=-1) & m
    if not bool(finite.any()):
        return prob
    c = torch.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
    radius = float(getattr(cfg, "l1_ager_radius", 10.0))
    alpha = float(getattr(cfg, "l1_ager_alpha", 0.30))
    top_m = max(1, int(getattr(cfg, "l1_ager_top_m", 5)))
    smoothed = p.clone()
    for b in range(p.size(0)):
        valid = finite[b]
        if valid.sum().item() <= 1:
            continue
        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        cc = c[b, idx]
        pp = p[b, idx]
        dist = torch.cdist(cc, cc)
        local_vals = []
        for i in range(idx.numel()):
            neigh = (dist[i] <= radius)
            vals = pp[neigh]
            if vals.numel() > top_m:
                vals = torch.topk(vals, top_m, largest=True).values
            local_vals.append(vals.mean())
        local = torch.stack(local_vals)
        smoothed[b, idx] = (pp + alpha * (local - pp).clamp_min(0.0)).clamp(0.0, 1.0)
    return smoothed.to(dtype=prob.dtype, device=prob.device)


def fbeta_score(precision: float, recall: float, beta: float) -> float:
    b2 = float(beta) * float(beta)
    return (1.0 + b2) * precision * recall / max(1e-8, b2 * precision + recall)


def binary_metrics_best_threshold(
    prob: torch.Tensor,
    y: torch.Tensor,
    beta: float = 1.0,
    objective_weights: Optional[Dict[str, float]] = None,
    balance_w: float = 0.0,
    min_precision: float = 0.0,
    min_recall: float = 0.0,
    mode: str = "auto_mcc",
) -> Dict[str, float]:
    prob = prob.detach().float().cpu().view(-1)
    y = y.detach().float().cpu().view(-1)
    valid = torch.isfinite(prob) & torch.isfinite(y)
    prob, y = prob[valid], y[valid]
    if y.numel() == 0:
        return {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mcc": 0.0, "auprc": 0.0, "auroc": float("nan"), "thr": 0.5}
    base = binary_metrics(prob, y, thr=0.5)
    uniq = torch.unique(prob)
    if uniq.numel() > 512:
        qs = torch.linspace(0.01, 0.99, 199)
        thresholds = torch.quantile(prob, qs).unique()
    else:
        thresholds = uniq
    best = dict(base)
    best["thr"] = 0.5
    best["fbeta"] = fbeta_score(best["precision"], best["recall"], beta)
    objective_weights = objective_weights or {}
    mode = str(mode or "auto_mcc").lower()

    def objective(m: Dict[str, float]) -> float:
        if mode in ("auto_acc", "acc", "val_acc"):
            return m["acc"]
        if mode in ("auto_recall_floor", "recall_floor", "val_recall_floor"):
            if m["recall"] + 1e-12 < float(min_recall):
                return -1e9
            return max(0.0, m["mcc"]) + 0.25 * m["f1"]
        if mode in ("fixed_0.5", "fixed05", "threshold_0.5"):
            return 1.0 if abs(float(m["thr"]) - 0.5) < 1e-12 else -1e9
        if mode in ("auto_f1", "f1", "val_f1"):
            return m["f1"]
        if mode in ("auto_fbeta", "fbeta", "val_fbeta"):
            return m["fbeta"]
        if mode in ("auto_posrate", "posrate", "prevalence"):
            return -abs(float((prob >= float(m["thr"])).float().mean()) - float(y.mean())) + 1e-3 * max(0.0, m["mcc"])
        weighted = 0.0
        active = False
        for key in ("acc", "precision", "recall", "f1", "mcc"):
            w = float(objective_weights.get(key, 0.0))
            if w:
                active = True
                weighted += w * (max(0.0, m[key]) if key == "mcc" else m[key])
        score = weighted if active else (m["fbeta"] if beta > 1.0 else m["mcc"] + m["f1"])
        if balance_w > 0:
            score += float(balance_w) * min(m["precision"], m["recall"], m["f1"], max(0.0, m["mcc"]))
        if min_precision > 0:
            score -= max(0.0, float(min_precision) - m["precision"]) * 0.50
        if min_recall > 0:
            score -= max(0.0, float(min_recall) - m["recall"]) * 0.50
        return score

    fallback = dict(best)
    fallback_key = (fallback["recall"], fallback["mcc"], fallback["f1"])
    best_obj = objective(best)
    best_key = (best_obj, best["mcc"], best["f1"], best["recall"])
    for t in thresholds:
        m = binary_metrics(prob, y, thr=float(t))
        m["thr"] = float(t)
        m["fbeta"] = fbeta_score(m["precision"], m["recall"], beta)
        fb_key = (m["recall"], m["mcc"], m["f1"])
        if fb_key > fallback_key:
            fallback = dict(m)
            fallback_key = fb_key
        key = (objective(m), m["mcc"], m["f1"], m["recall"])
        if key > best_key:
            best = dict(m)
            best["thr"] = float(t)
            best_key = key
    if mode in ("auto_recall_floor", "recall_floor", "val_recall_floor") and best_key[0] <= -1e8:
        return fallback
    return best


def auprc_score(prob: torch.Tensor, y: torch.Tensor) -> float:
    prob = prob.detach().float().cpu().view(-1)
    y = y.detach().float().cpu().view(-1)
    valid = torch.isfinite(prob) & torch.isfinite(y)
    prob, y = prob[valid], y[valid]
    if y.numel() == 0 or y.sum() <= 0:
        return 0.0
    order = torch.argsort(prob, descending=True)
    yy = y[order]
    precision_curve = torch.cumsum(yy, 0) / torch.arange(1, yy.numel() + 1, dtype=torch.float32)
    return float((precision_curve * yy).sum() / yy.sum())


def l2_precision_at_topm(out: Dict, batch: Dict) -> float:
    if "y2d" not in batch:
        return 0.0
    idx = out["topm_interface_idx"].detach().cpu()
    y2d = batch["y2d"].detach().cpu()
    vals = []
    for b in range(idx.size(0)):
        vals.append(y2d[b, idx[b, :, 0], idx[b, :, 1]].float().mean())
    return float(torch.stack(vals).mean()) if vals else 0.0


def l2_topl_precision(out: Dict, batch: Dict) -> float:
    if "y2d" not in batch:
        return 0.0
    scores = out["S_interface"].detach().cpu()
    y2d = batch["y2d"].detach().cpu()
    maskA = batch.get("maskA", torch.ones(scores.shape[:2])).detach().cpu() > 0.5
    maskB = batch.get("maskB", torch.ones(scores.size(0), scores.size(2))).detach().cpu() > 0.5
    vals = []
    for b in range(scores.size(0)):
        la = int(maskA[b].sum().item())
        lb = int(maskB[b].sum().item())
        k = max(1, min(la, lb))
        valid = maskA[b].unsqueeze(1) & maskB[b].unsqueeze(0)
        flat = scores[b].masked_fill(~valid, -1e9).flatten()
        kk = min(k, flat.numel())
        idx = torch.topk(flat, kk).indices
        vals.append(y2d[b].flatten()[idx].float().mean())
    return float(torch.stack(vals).mean()) if vals else 0.0


def contact_density(batch: Dict) -> float:
    if "y2d" not in batch:
        return 0.0
    y2d = batch["y2d"].detach().cpu()
    maskA = batch.get("maskA", torch.ones(y2d.shape[:2])).detach().cpu() > 0.5
    maskB = batch.get("maskB", torch.ones(y2d.size(0), y2d.size(2))).detach().cpu() > 0.5
    vals = []
    for b in range(y2d.size(0)):
        valid = maskA[b].unsqueeze(1) & maskB[b].unsqueeze(0)
        if valid.any():
            vals.append(y2d[b][valid].float().mean())
    return float(torch.stack(vals).mean()) if vals else 0.0


def dataset_group_keys(ds: Dataset, split_mode: str = "group") -> Optional[List[str]]:
    if split_mode == "random":
        return None
    if isinstance(ds, TriagePairDataset):
        pairs = []
        for _, r in ds.rows.iterrows():
            a = str(r[ds.a_col])
            b = str(r[ds.b_col])
            pairs.append((a, b, str(r[ds.pair_col]) if ds.pair_col else "__".join(sorted([a, b]))))
        if split_mode == "protein_component":
            parent = {}

            def find(x):
                parent.setdefault(x, x)
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            for a, b, _ in pairs:
                union(a, b)
            return [find(a) for a, _, _ in pairs]
        keys = []
        for a, b, pair_id in pairs:
            keys.append(pair_id if split_mode == "group" else "|".join(sorted([a, b])))
        return keys
    if isinstance(ds, TriageSiteDataset):
        keys = []
        for pair_id, _, _, _ in ds.pairs:
            pair_s = str(pair_id)
            keys.append(pair_s.split("_")[0].split("-")[0])
        return keys
    return None


def split_dataset_train_val_test(ds: Dataset, cfg: TRIAGEConfig, seed: int, split_mode: str = "group") -> Tuple[Dataset, Dataset, Dataset]:
    n = len(ds)
    if n <= 2:
        return ds, ds, ds
    n_val = max(int(round(n * float(cfg.val_fraction))), int(cfg.min_val_items))
    n_test = max(int(round(n * float(getattr(cfg, "test_fraction", 0.10)))), int(cfg.min_val_items))
    n_val = min(max(1, n_val), n - 2)
    n_test = min(max(1, n_test), n - n_val - 1)
    if isinstance(ds, TriagePairDataset) and split_mode == "protein_disjoint":
        uids = []
        for _, r in ds.rows.iterrows():
            uids.append(str(r[ds.a_col]))
            uids.append(str(r[ds.b_col]))
        uid_list = sorted(set(uids))
        rng = random.Random(seed)
        rng.shuffle(uid_list)
        n_uid = len(uid_list)
        n_uid_test = max(1, int(round(n_uid * float(getattr(cfg, "test_fraction", 0.10)))))
        n_uid_val = max(1, int(round(n_uid * float(cfg.val_fraction))))
        test_uids = set(uid_list[:n_uid_test])
        val_uids = set(uid_list[n_uid_test:n_uid_test + n_uid_val])
        train_uids = set(uid_list[n_uid_test + n_uid_val:])
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []
        dropped = 0
        for i, r in ds.rows.iterrows():
            a = str(r[ds.a_col])
            b = str(r[ds.b_col])
            if a in train_uids and b in train_uids:
                train_idx.append(int(i))
            elif a in val_uids and b in val_uids:
                val_idx.append(int(i))
            elif a in test_uids and b in test_uids:
                test_idx.append(int(i))
            else:
                dropped += 1
        print(
            f"[split-drop] mode=protein_disjoint kept={len(train_idx) + len(val_idx) + len(test_idx)}/{n} "
            f"dropped_cross_split={dropped}",
            flush=True,
        )
        if train_idx and val_idx and test_idx:
            return Subset(ds, train_idx), Subset(ds, val_idx), Subset(ds, test_idx)
        print("[split-drop][warn] protein_disjoint produced an empty split; falling back to random split.", flush=True)
    if isinstance(ds, TriagePairDataset) and split_mode == "protein_component":
        parent: Dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        row_pairs: List[Tuple[str, str]] = []
        for _, r in ds.rows.iterrows():
            a = str(r[ds.a_col])
            b = str(r[ds.b_col])
            row_pairs.append((a, b))
            union(a, b)
        component_to_indices: Dict[str, List[int]] = defaultdict(list)
        for i, (a, b) in enumerate(row_pairs):
            component_to_indices[find(a)].append(i)
        comps = list(component_to_indices)
        rng = random.Random(seed)
        rng.shuffle(comps)
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []
        for comp in sorted(comps, key=lambda c: len(component_to_indices[c]), reverse=True):
            choices = [
                (len(test_idx) / max(1, n_test), test_idx, n_test),
                (len(val_idx) / max(1, n_val), val_idx, n_val),
                (len(train_idx) / max(1, n - n_val - n_test), train_idx, n - n_val - n_test),
            ]
            choices.sort(key=lambda x: x[0])
            target = choices[0][1]
            target.extend(component_to_indices[comp])
        if train_idx and val_idx and test_idx:
            return Subset(ds, train_idx), Subset(ds, val_idx), Subset(ds, test_idx)
    keys = dataset_group_keys(ds, split_mode)
    if keys and len(keys) == n and len(set(keys)) > 1:
        rng = random.Random(seed)
        group_to_indices: Dict[str, List[int]] = defaultdict(list)
        for i, key in enumerate(keys):
            group_to_indices[str(key)].append(i)
        groups = list(group_to_indices)
        rng.shuffle(groups)
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []
        for group in groups:
            target = test_idx if len(test_idx) < n_test else val_idx if len(val_idx) < n_val else train_idx
            target.extend(group_to_indices[group])
        if train_idx and val_idx and test_idx:
            return Subset(ds, train_idx), Subset(ds, val_idx), Subset(ds, test_idx)
    n_train = n - n_val - n_test
    gen = torch.Generator().manual_seed(seed)
    return random_split(ds, [n_train, n_val, n_test], generator=gen)


def subset_indices(ds: Dataset) -> List[int]:
    if isinstance(ds, Subset):
        return [int(i) for i in ds.indices]
    return list(range(len(ds)))


def pair_subset_uids(base: TriagePairDataset, ds: Dataset) -> set:
    out = set()
    for idx in subset_indices(ds):
        r = base.rows.iloc[int(idx)]
        out.add(str(r[base.a_col]))
        out.add(str(r[base.b_col]))
    return out


def pair_label_counts(base: TriagePairDataset, ds: Dataset) -> Tuple[int, int]:
    pos = 0
    neg = 0
    for idx in subset_indices(ds):
        r = base.rows.iloc[int(idx)]
        pair_id = str(r[base.pair_col]) if base.pair_col else f"{r[base.a_col]}__{r[base.b_col]}"
        y = float(r[base.y_col]) if base.y_col else float(pair_id in base.positive_pair_ids)
        if y >= 0.5:
            pos += 1
        else:
            neg += 1
    return pos, neg


def balance_pair_subset(base: TriagePairDataset, ds: Dataset, seed: int, ratio: float = 1.0) -> Dataset:
    indices = subset_indices(ds)
    pos_idx: List[int] = []
    neg_idx: List[int] = []
    for idx in indices:
        r = base.rows.iloc[int(idx)]
        pair_id = str(r[base.pair_col]) if base.pair_col else f"{r[base.a_col]}__{r[base.b_col]}"
        y = float(r[base.y_col]) if base.y_col else float(pair_id in base.positive_pair_ids)
        (pos_idx if y >= 0.5 else neg_idx).append(int(idx))
    if not pos_idx or not neg_idx:
        return ds
    rng = random.Random(seed)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    max_pos = min(len(pos_idx), max(1, int(round(len(neg_idx) * ratio))))
    keep = pos_idx[:max_pos] + neg_idx
    rng.shuffle(keep)
    return Subset(base, keep)


def make_loaders(cfg: TRIAGEConfig, args) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader, DataLoader, DataLoader]:
    if args.stage in DUALSURFACE_STAGES:
        root = args.dualsurface_root or cfg.dualsurface_root
        esm_dir = args.dualsurface_esm_dir or cfg.dualsurface_esm_dir
        common = dict(
            dataset_root=root,
            esm_dir=esm_dir,
            d_res_in=cfg.d_res_in,
            fold=args.dualsurface_fold,
            max_len=cfg.dualsurface_max_len,
            strict_features=not args.allow_missing_dualsurface_features,
            require_train_ready=not args.allow_incomplete_dualsurface,
            mode=args.dualsurface_mode,
        )
        train_ds = DualSurfaceDataset(split="train", max_items=args.max_items, **common)
        val_ds = DualSurfaceDataset(split="val", max_items=args.max_items, **common)
        test_ds = DualSurfaceDataset(split="test", max_items=args.max_items, **common)
        retention_loaders = None
        batch_size = args.batch_size or cfg.batch_size
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_pad, num_workers=cfg.num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad, num_workers=cfg.num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad, num_workers=cfg.num_workers)
        print(
            f"[data] DualSurface mode={args.dualsurface_mode} fold={args.dualsurface_fold} "
            f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} root={root}",
            flush=True,
        )
        return train_loader, train_loader, val_loader, val_loader, test_loader, test_loader
    else:
        max_items = args.max_items if args.max_items > 0 else 0
        struct = TriageSiteDataset(cfg, max_items=max_items)
        pair = TriagePairDataset(cfg, max_items=max_items)
        print(f"[data] real datasets struct={len(struct)} pair={len(pair)}", flush=True)
        print(
            f"[features] pair: seq+PSSM+DSSP_SS, pair_DSSP_RSA={'on' if cfg.use_pair_dssp_rsa else 'off'}; "
            f"site: seq+PSSM+DSSP_SS+RSA; external annotations=off",
            flush=True,
        )
        print(f"[length] max_pair_len={cfg.max_pair_len} max_site_len={cfg.max_site_len}", flush=True)
    struct_train, struct_val, struct_test = split_dataset_train_val_test(struct, cfg, args.seed + 11, args.split_mode)
    pair_train, pair_val, pair_test = split_dataset_train_val_test(pair, cfg, args.seed + 29, args.split_mode)
    if args.split_mode == "random":
        print(
            "[split][warn] random split can leak proteins/pairs across train/val; "
            "use --split-mode group or --split-mode protein_component for formal validation.",
            flush=True,
        )
    print(
        f"[split] mode={args.split_mode} struct_train={len(struct_train)} struct_val={len(struct_val)} "
        f"struct_test={len(struct_test)} pair_train={len(pair_train)} pair_val={len(pair_val)} "
        f"pair_test={len(pair_test)}",
        flush=True,
    )
    if isinstance(pair, TriagePairDataset):
        for name, ds_part in (("pair_train_raw", pair_train), ("pair_val", pair_val), ("pair_test", pair_test)):
            pos, neg = pair_label_counts(pair, ds_part)
            print(f"[label-balance] {name} pos={pos} neg={neg} pos_rate={pos / max(1, pos + neg):.4f}", flush=True)
        if args.balance_pair_train:
            before = len(pair_train)
            pair_train = balance_pair_subset(pair, pair_train, args.seed + 409, ratio=args.balance_pair_ratio)
            pos, neg = pair_label_counts(pair, pair_train)
            print(
                f"[label-balance] pair_train_balanced kept={len(pair_train)}/{before} "
                f"pos={pos} neg={neg} pos_rate={pos / max(1, pos + neg):.4f}",
                flush=True,
            )
        train_uids = pair_subset_uids(pair, pair_train)
        val_uids = pair_subset_uids(pair, pair_val)
        test_uids = pair_subset_uids(pair, pair_test)
        print(
            f"[split-leak-check] pair train_val_uid_overlap={len(train_uids & val_uids)} "
            f"train_test_uid_overlap={len(train_uids & test_uids)} "
            f"val_test_uid_overlap={len(val_uids & test_uids)}",
            flush=True,
        )
    train_kw = dict(batch_size=args.batch_size or cfg.batch_size, shuffle=True, collate_fn=collate_pad, num_workers=cfg.num_workers)
    val_kw = dict(batch_size=args.batch_size or cfg.batch_size, shuffle=False, collate_fn=collate_pad, num_workers=cfg.num_workers)
    return (
        DataLoader(struct_train, **train_kw),
        DataLoader(pair_train, **train_kw),
        DataLoader(struct_val, **val_kw),
        DataLoader(pair_val, **val_kw),
        DataLoader(struct_test, **val_kw),
        DataLoader(pair_test, **val_kw),
    )


def stage_epochs(cfg: TRIAGEConfig, stage: str) -> int:
    return {
        "debug": cfg.epochs_debug,
        "struct_pretrain": cfg.epochs_struct_pretrain,
        "pair_fusion": cfg.epochs_pair_fusion,
        "joint_finetune": cfg.epochs_joint_finetune,
        "l1_graphrbf": cfg.epochs_l1_graphrbf,
        "l1_rbp400": cfg.epochs_l1_graphrbf,
        "l1_rbp400_topk": cfg.epochs_l1_graphrbf,
        "rbp400_triage": cfg.epochs_l1_graphrbf,
        "dualsurface_pretrain": cfg.epochs_dualsurface_pretrain,
    }[stage]


def stage_patience(cfg: TRIAGEConfig, stage: str) -> int:
    return {
        "debug": cfg.patience_debug,
        "struct_pretrain": cfg.patience_struct_pretrain,
        "pair_fusion": cfg.patience_pair_fusion,
        "joint_finetune": cfg.patience_joint_finetune,
        "l1_graphrbf": cfg.patience_l1_graphrbf,
        "l1_rbp400": cfg.patience_l1_graphrbf,
        "l1_rbp400_topk": cfg.patience_l1_graphrbf,
        "rbp400_triage": cfg.patience_l1_graphrbf,
        "dualsurface_pretrain": cfg.patience_dualsurface_pretrain,
    }[stage]


def apply_epoch_override(cfg: TRIAGEConfig, stage: str, epochs: int):
    if epochs <= 0:
        return
    if stage == "struct_pretrain":
        cfg.epochs_struct_pretrain = int(epochs)
    elif stage == "pair_fusion":
        cfg.epochs_pair_fusion = int(epochs)
    elif stage == "joint_finetune":
        cfg.epochs_joint_finetune = int(epochs)
    elif stage in DUALSURFACE_STAGES:
        cfg.epochs_dualsurface_pretrain = int(epochs)


def save_checkpoint(path: str, model: TriageHL, cfg: TRIAGEConfig, stage: str, epoch: int, best_metric: float):
    ckpt = {
        "model_state_dict": model.state_dict(),
        "config": checkpoint_config(cfg.to_dict()),
        "stage": stage,
        "epoch": epoch,
        "best_metric": best_metric,
        "feature_spec": feature_spec(cfg),
        "threshold": 0.5,
        "topk": cfg.topk,
        "topm": cfg.topm,
    }
    torch.save(ckpt, path)


def clone_state_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def init_ema_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return clone_state_cpu(model)


def update_ema_state(model: torch.nn.Module, ema_state: Dict[str, torch.Tensor], decay: float) -> None:
    state = model.state_dict()
    for key, value in state.items():
        v = value.detach().cpu()
        if key not in ema_state:
            ema_state[key] = v.clone()
        elif torch.is_floating_point(v):
            ema_state[key].mul_(float(decay)).add_(v.to(dtype=ema_state[key].dtype), alpha=1.0 - float(decay))
        else:
            ema_state[key] = v.clone()


def load_state_cpu(model: torch.nn.Module, state: Dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)


def read_checkpoint_score(path: str, device: torch.device) -> Tuple[float, int]:
    if not path or not os.path.exists(path):
        return -float("inf"), 0
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        return float(ckpt.get("best_metric", -float("inf"))), int(ckpt.get("epoch", 0))
    except Exception as exc:
        print(f"[best] cannot read existing checkpoint score: {path} | {exc}", flush=True)
        return -float("inf"), 0


def load_resume(model: TriageHL, resume: str, device: torch.device):
    if not resume:
        return
    ckpt = torch.load(resume, map_location=device, weights_only=True)
    state = ckpt.get("model_state_dict", ckpt.get("model_state", ckpt))
    current = model.state_dict()
    compatible = {}
    skipped = []

    def legacy_crossblock_key(key: str) -> List[str]:
        if ".na." in key:
            return [key.replace(".na.", ".nqA."), key.replace(".na.", ".nkA.")]
        if ".nb." in key:
            return [key.replace(".nb.", ".nqB."), key.replace(".nb.", ".nkB.")]
        return [key]

    for key, value in state.items():
        mapped = legacy_crossblock_key(key)
        loaded_any = False
        for out_key in mapped:
            if out_key in current and current[out_key].shape == value.shape:
                compatible[out_key] = value
                loaded_any = True
        if not loaded_any:
            skipped.append(key)
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"[resume] loaded={resume} missing={len(missing)} unexpected={len(unexpected)} "
        f"skipped_shape={len(skipped)}",
        flush=True,
    )
    if skipped:
        print(f"[resume-skipped-sample] {skipped[:12]}", flush=True)
    if missing:
        print(f"[resume-missing-sample] {list(missing)[:12]}", flush=True)
    return list(missing), list(unexpected), skipped


def set_requires_grad_by_stage(model: TriageHL, stage: str, epoch: int, freeze_pair_local_epochs: int) -> str:
    for p in model.parameters():
        p.requires_grad = True
    if stage != "pair_fusion" or freeze_pair_local_epochs <= 0 or epoch > freeze_pair_local_epochs:
        return "all_trainable"
    frozen_prefixes = (
        "projA", "projB", "filmA", "filmB", "encA", "encB", "cross",
        "res_head_A", "res_head_B", "res_vec", "res_logit",
        "l2_projA", "l2_projB", "l2_refine", "interface_vec", "interface_logit",
    )
    n_frozen = 0
    for name, p in model.named_parameters():
        if name.startswith(frozen_prefixes):
            p.requires_grad = False
            n_frozen += p.numel()
    return f"pair_head_warmup_frozen_params={n_frozen}"


def ckpt_name_for_stage(stage: str, topk_engineering: bool = False) -> str:
    if topk_engineering and stage in TOPK_ENGINEERING_CKPT:
        return TOPK_ENGINEERING_CKPT[stage]
    return STAGE_CKPT[stage]


def default_resume_for_stage(stage: str, out_dir: str, topk_engineering: bool = False) -> str:
    if stage == "pair_fusion":
        return os.path.join(out_dir, ckpt_name_for_stage("struct_pretrain", topk_engineering))
    if stage == "joint_finetune":
        return os.path.join(out_dir, ckpt_name_for_stage("pair_fusion", topk_engineering))
    if stage in DUALSURFACE_STAGES:
        return os.path.join(out_dir, TOPK_ENGINEERING_CKPT["joint_finetune"])
    return ""


def repeat_loader_without_cache(loader: DataLoader):
    """Repeat a loader without retaining previously yielded batches.

    ``itertools.cycle(loader)`` is unsafe here because cycle caches every
    yielded batch.  A complete TUnA pair batch contains two large residue
    feature tensors, so caching one full loader traversal can consume hundreds
    of GiB of host RAM during joint fine-tuning.
    """
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("Cannot repeat an empty DataLoader")


def iter_joint_batches(struct_loader, pair_loader, struct_repeat_cap: int):
    """Mix one pair pass with bounded structural-cohort replay."""
    n_struct = len(struct_loader)
    n_pair = len(pair_loader)
    if n_struct <= 0 or n_pair <= 0:
        raise RuntimeError(
            "Joint fine-tuning requires non-empty structure and pair loaders"
        )
    repeat_cap = max(1, int(struct_repeat_cap))
    target_struct = (
        n_struct if n_struct >= n_pair else min(n_pair, n_struct * repeat_cap)
    )
    print(
        "[joint-schedule] pair_batches=%d structure_batches=%d "
        "structure_repeat_cap=%d total_batches=%d"
        % (n_pair, target_struct, repeat_cap, n_pair + target_struct),
        flush=True,
    )
    struct_iter = repeat_loader_without_cache(struct_loader)
    emitted_struct = 0
    for pair_index, pair_batch in enumerate(pair_loader, 1):
        yield "pair", pair_batch
        due = (pair_index * target_struct) // n_pair
        while emitted_struct < due:
            yield "structure", next(struct_iter)
            emitted_struct += 1


def current_process_rss_gib() -> float:
    """Return resident memory for progress reporting when psutil is available."""
    try:
        import psutil
    except ImportError:
        return float("nan")
    try:
        return psutil.Process().memory_info().rss / (1024 ** 3)
    except (psutil.Error, OSError):
        return float("nan")


def iter_stage_batches(stage: str, struct_loader: DataLoader, pair_loader: DataLoader, cfg: TRIAGEConfig):
    if stage in DUALSURFACE_STAGES:
        for b in struct_loader:
            yield "dualsurface", b
    elif stage in ("debug", "struct_pretrain"):
        for b in struct_loader:
            yield "structure", b
    elif stage == "pair_fusion":
        for b in pair_loader:
            yield "pair", b
    elif stage == "joint_finetune":
        for kind, batch in iter_joint_batches(
            struct_loader,
            pair_loader,
            getattr(cfg, "joint_struct_repeat_cap", 4),
        ):
            yield kind, batch
    else:
        raise ValueError(stage)


def retention_parameter_groups(model, cfg):
    backbone_prefixes = ("projA.", "projB.", "filmA.", "filmB.", "encA.", "encB.", "cross.")
    shared, heads = [], []
    for name, parameter in model.named_parameters():
        (shared if name.startswith(backbone_prefixes) else heads).append(parameter)
    return [{"params": shared, "lr": cfg.lr * cfg.retention_backbone_lr_scale, "name": "shared"},
            {"params": heads, "lr": cfg.lr, "name": "heads"}]


def collect_epoch_stats(
    model: TriageHL,
    batches,
    cfg: TRIAGEConfig,
    device: torch.device,
    epoch: int,
    train_mode: bool,
    opt=None,
    max_steps: int = 0,
    progress_label: str = "",
    progress_every: int = 100,
    ema_state: Optional[Dict[str, torch.Tensor]] = None,
    ema_decay: float = 0.0,
    pair_predictions: Optional[List[Dict]] = None,
) -> Dict:
    losses = []
    log_sums = defaultdict(float)
    log_counts = defaultdict(int)
    probs, labels = [], []
    l1_probs, l1_labels = [], []
    l1_topk_sums = defaultdict(float)
    l1_topk_n = 0.0
    l1_raw_topk_sums = defaultdict(float)
    l1_raw_topk_n = 0.0
    l2_precisions = []
    l2_topl_precisions = []
    dualsurface_interface_probs = []
    dualsurface_interface_labels = []
    contact_densities = []
    gate_sums = torch.zeros(3)
    rel_vals = []
    n_gate = 0
    nan_count = 0
    task_counts = Counter()

    model.train(train_mode)
    grad_ctx = torch.enable_grad() if train_mode else torch.no_grad()
    # PyTorch 1.13 CPU MKLDNN was reproduced emitting intermittent enormous
    # gradients/NaNs in the small retention loop. Scope the fallback to this
    # version/device/workflow; CUDA and newer CPU runtimes are unchanged.
    cpu_backend_fallback = (bool(cfg.dualsurface_retention) and device.type == "cpu"
                            and str(torch.__version__).split("+")[0].startswith("1.13."))
    backend_ctx = torch.backends.mkldnn.flags(enabled=False) if cpu_backend_fallback else nullcontext()
    if cpu_backend_fallback and train_mode:
        print("[retention-backend] CPU PyTorch 1.13: MKLDNN disabled for this epoch; CUDA unchanged", flush=True)
    with grad_ctx, backend_ctx:
        for step, (task, batch) in enumerate(batches, start=1):
            if max_steps and max_steps > 0 and step > max_steps:
                break
            batch = batch_to_device(batch, device)
            if train_mode:
                opt.zero_grad(set_to_none=True)
            out = forward_batch(model, batch)
            loss, log = compute_joint_loss(out, batch, task, cfg, epoch)
            if not torch.isfinite(loss):
                print(f"[skip-nan] ep={epoch} step={step} task={task} log={log}", flush=True)
                if train_mode:
                    opt.zero_grad(set_to_none=True)
                nan_count += 1
                if nan_count > 20:
                    raise FloatingPointError(f"too many non-finite losses at epoch {epoch}: {nan_count}")
                continue
            if train_mode:
                loss.backward()
                total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if task == "pair":
                    log["pair_gradient_norm_before_clip"] = float(total_grad_norm.detach().cpu())
                opt.step()
                if ema_state is not None and float(ema_decay) > 0:
                    update_ema_state(model, ema_state, float(ema_decay))
            losses.append(float(loss.detach().cpu()))
            task_counts[task] += 1
            for key, value in log.items():
                if key == "loss":
                    continue
                try:
                    log_sums[key] += float(value)
                    log_counts[key] += 1
                except Exception:
                    pass
            # The epoch row only consumes train_stats["loss"].  Computing the
            # full metric suite during training needlessly copies dense
            # interface tensors (S_interface/y2d) to CPU for every structure
            # batch.  On full joint_finetune epochs this can grow the process
            # RSS until the host OOM killer terminates Python.  Keep complete
            # metrics for validation/test, where they are used for checkpoint
            # selection and reporting.
            if train_mode:
                if progress_label and progress_every and progress_every > 0 and step % progress_every == 0:
                    print(
                        f"[progress] {progress_label} ep={epoch} step={step} "
                        f"loss={sum(losses) / max(1, len(losses)):.4f} "
                        f"rss_GiB={current_process_rss_gib():.2f}",
                        flush=True,
                    )
                continue
            if task == "pair" or "y2d" in batch or "y_pair" in batch:
                y = batch["y_pair"] if task == "pair" else ((batch["y2d"].flatten(1).sum(1) > 0).float())
                probs.append(out["p_triage"].detach().cpu())
                labels.append(y.detach().cpu())
                if pair_predictions is not None:
                    if task != "pair":
                        raise ValueError("Pair prediction export must receive pair-only batches")
                    yy = y.detach().cpu().view(-1).tolist()
                    pp = out["p_triage"].detach().cpu().view(-1).tolist()
                    zz = out["logit_triage"].detach().cpu().view(-1).tolist()
                    for j, (target, prob, logit) in enumerate(zip(yy, pp, zz)):
                        pair_predictions.append({
                            "pair_id": str(batch["pair_id"][j]),
                            "protein_A": str(batch["protein_A"][j]),
                            "protein_B": str(batch["protein_B"][j]),
                            "label": int(target), "probability": prob, "logit": logit,
                        })
            l2_precisions.append(l2_precision_at_topm(out, batch))
            l2_topl_precisions.append(l2_topl_precision(out, batch))
            contact_densities.append(contact_density(batch))
            if task == "dualsurface" and "y_interface_A" in batch:
                mode_value = batch.get("dualsurface_mode", ["full"])
                mode = str(mode_value[0] if isinstance(mode_value, list) else mode_value)
                if mode == "full":
                    endpoint_a, endpoint_b = model.project_interface_to_residue(
                        out["S_interface"], batch.get("maskA"), batch.get("maskB")
                    )
                    valid_a = (batch["maskA"] > 0.5) & (batch["y_dualsurface_A_mask"] > 0.5)
                    valid_b = batch["maskB"] > 0.5
                    dualsurface_interface_probs.extend(
                        [endpoint_a.detach().cpu()[valid_a.detach().cpu()], endpoint_b.detach().cpu()[valid_b.detach().cpu()]]
                    )
                    dualsurface_interface_labels.extend(
                        [batch["y_interface_A"].detach().cpu()[valid_a.detach().cpu()], batch["y_interface_B"].detach().cpu()[valid_b.detach().cpu()]]
                    )
            if "y_res_A" in batch:
                m = residue_supervision_mask(batch, "A")
                raw_topk = residue_topk_metrics(out["p_res_A"], batch["y_res_A"], m)
                n_raw_topk = float(raw_topk.get("l1_topk_n", 0.0))
                if n_raw_topk > 0:
                    for key in ("l1_recall_l5", "l1_recall_l10", "l1_precision_10", "l1_hit_2", "l1_hit_20"):
                        l1_raw_topk_sums[key] += float(raw_topk[key]) * n_raw_topk
                    l1_raw_topk_n += n_raw_topk
                p_res_A_metric = apply_l1_ager(out["p_res_A"], batch.get("coordsA"), m, cfg)
                l1_probs.append(p_res_A_metric.detach().cpu()[m.detach().cpu()])
                l1_labels.append(batch["y_res_A"].detach().cpu()[m.detach().cpu()])
                topk = residue_topk_metrics(p_res_A_metric, batch["y_res_A"], m)
                n_topk = float(topk.get("l1_topk_n", 0.0))
                if n_topk > 0:
                    for key in ("l1_recall_l5", "l1_recall_l10", "l1_precision_10", "l1_hit_2", "l1_hit_20"):
                        l1_topk_sums[key] += float(topk[key]) * n_topk
                    l1_topk_n += n_topk
            if "y_res_B" in batch:
                m = residue_supervision_mask(batch, "B")
                p_res_B_metric = out["p_res_B"]
                l1_probs.append(p_res_B_metric.detach().cpu()[m.detach().cpu()])
                l1_labels.append(batch["y_res_B"].detach().cpu()[m.detach().cpu()])
                topk = residue_topk_metrics(p_res_B_metric, batch["y_res_B"], m)
                n_topk = float(topk.get("l1_topk_n", 0.0))
                if n_topk > 0:
                    for key in ("l1_recall_l5", "l1_recall_l10", "l1_precision_10", "l1_hit_2", "l1_hit_20"):
                        l1_topk_sums[key] += float(topk[key]) * n_topk
                    l1_topk_n += n_topk
            gates = out["fusion_weights"]
            gate_sums += torch.tensor([
                float(gates["g_res"].mean().detach().cpu()),
                float(gates["g_interface"].mean().detach().cpu()),
                float(gates["g_pair"].mean().detach().cpu()),
            ])
            rel_vals.append(float(out["evidence_reliability"].mean().detach().cpu()))
            n_gate += 1
            if progress_label and progress_every and progress_every > 0 and step % progress_every == 0:
                print(
                    f"[progress] {progress_label} ep={epoch} step={step} "
                    f"loss={sum(losses) / max(1, len(losses)):.4f} "
                    f"rss_GiB={current_process_rss_gib():.2f}",
                    flush=True,
                )

    if probs:
        all_prob = torch.cat(probs)
        all_lab = torch.cat(labels)
        bm = binary_metrics(all_prob, all_lab)
        if all_lab.numel() == 0 or torch.unique(all_lab).numel() < 2:
            bm["auprc"] = float("nan")
            bm["auroc"] = float("nan")
            bm["mcc"] = float("nan")
    else:
        bm = {"auprc": float("nan"), "auroc": float("nan"), "mcc": float("nan"), "acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if l1_probs:
        all_l1_labels = torch.cat(l1_labels)
        l1_bm = binary_metrics_best_threshold(
            torch.cat(l1_probs),
            all_l1_labels,
            beta=float(getattr(cfg, "l1_threshold_beta", 1.0)),
            min_precision=float(getattr(cfg, "l1_threshold_min_precision", 0.0)),
            min_recall=float(getattr(cfg, "l1_threshold_min_recall", 0.0)),
            mode=str(getattr(cfg, "l1_threshold_mode", "auto_mcc")),
        )
    else:
        all_l1_labels = torch.empty(0)
        l1_bm = {"auprc": 0.0, "auroc": float("nan"), "mcc": 0.0, "acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "thr": 0.5}
    l1_auprc = l1_bm["auprc"]
    means = gate_sums / max(1, n_gate)
    mean_l2_topm = sum(l2_precisions) / max(1, len(l2_precisions))
    mean_l2_topl = sum(l2_topl_precisions) / max(1, len(l2_topl_precisions))
    mean_density = sum(contact_densities) / max(1, len(contact_densities))
    mean_l1_topk = {
        key: l1_topk_sums[key] / max(1.0, l1_topk_n)
        for key in ("l1_recall_l5", "l1_recall_l10", "l1_precision_10", "l1_hit_2", "l1_hit_20")
    }
    mean_l1_raw_topk = {
        f"raw_{key}": l1_raw_topk_sums[key] / max(1.0, l1_raw_topk_n)
        for key in ("l1_recall_l5", "l1_recall_l10", "l1_precision_10", "l1_hit_2", "l1_hit_20")
    }
    all_interface_labels = (
        torch.cat(dualsurface_interface_labels)
        if dualsurface_interface_labels
        else torch.empty(0)
    )
    dualsurface_interface_auprc = (
        auprc_score(torch.cat(dualsurface_interface_probs), all_interface_labels)
        if dualsurface_interface_probs
        else 0.0
    )
    l1_positive_rate = float(all_l1_labels.float().mean()) if all_l1_labels.numel() else float("nan")
    interface_positive_rate = (
        float(all_interface_labels.float().mean())
        if all_interface_labels.numel()
        else float("nan")
    )
    return {
        "loss": sum(losses) / max(1, len(losses)),
        "skipped_nonfinite_batches": nan_count,
        "pair_auprc": bm["auprc"],
        "pair_auroc": bm["auroc"],
        "pair_mcc": bm["mcc"],
        "acc": bm["acc"],
        "precision": bm["precision"],
        "recall": bm["recall"],
        "f1": bm["f1"],
        "l1_auprc": l1_auprc,
        "l1_positive_rate": l1_positive_rate,
        "l1_auprc_lift": l1_auprc / max(l1_positive_rate, 1e-8),
        "l1_normalized_auprc": (
            (l1_auprc - l1_positive_rate) / max(1.0 - l1_positive_rate, 1e-8)
            if math.isfinite(l1_positive_rate)
            else float("nan")
        ),
        "l1_auroc": l1_bm["auroc"],
        "l1_mcc": l1_bm["mcc"],
        "l1_acc": l1_bm["acc"],
        "l1_precision": l1_bm["precision"],
        "l1_recall": l1_bm["recall"],
        "l1_f1": l1_bm["f1"],
        "l1_thr": l1_bm.get("thr", 0.5),
        **mean_l1_topk,
        **mean_l1_raw_topk,
        "l1_topk_n": l1_topk_n,
        "l2_topm_precision": mean_l2_topm,
        "l2_topl_precision": mean_l2_topl,
        "contact_density": mean_density,
        "l2_topm_enrichment": mean_l2_topm / max(mean_density, 1e-8),
        "l2_topl_enrichment": mean_l2_topl / max(mean_density, 1e-8),
        "dualsurface_interface_auprc": dualsurface_interface_auprc,
        "dualsurface_interface_positive_rate": interface_positive_rate,
        "dualsurface_interface_auprc_lift": (
            dualsurface_interface_auprc / max(interface_positive_rate, 1e-8)
            if math.isfinite(interface_positive_rate)
            else float("nan")
        ),
        "dualsurface_interface_normalized_auprc": (
            (dualsurface_interface_auprc - interface_positive_rate)
            / max(1.0 - interface_positive_rate, 1e-8)
            if math.isfinite(interface_positive_rate)
            else float("nan")
        ),
        "mean_g_res": float(means[0]),
        "mean_g_interface": float(means[1]),
        "mean_g_pair": float(means[2]),
        "mean_evidence_reliability": sum(rel_vals) / max(1, len(rel_vals)),
        "n_surface_batches": task_counts["dualsurface"],
        "n_pair_batches": task_counts["pair"],
        **{
            f"mean_{key}": log_sums[key] / max(1, log_counts[key])
            for key in log_sums
        },
    }


def validation_score(stage: str, stats: Dict, cfg: Optional[TRIAGEConfig] = None, loss_penalty: float = 0.0) -> float:
    if stage in DUALSURFACE_STAGES:
        return float(
            stats.get("l1_auprc", 0.0)
            + stats.get("dualsurface_interface_auprc", 0.0)
            - 0.05 * stats.get("loss", 0.0)
        )
    if stage in ("debug", "struct_pretrain"):
        gate_penalty = max(0.0, float(stats["mean_g_pair"]) - 0.50)
        return float(stats["l1_auprc"] + 2.0 * stats["l2_topm_precision"] + 2.0 * stats["l2_topl_precision"] - 0.05 * stats["loss"] - 0.5 * gate_penalty)
    if stage == "pair_fusion":
        return float(stats["pair_auprc"] + max(0.0, stats["pair_mcc"]) - loss_penalty * stats["loss"])
    return float(
        stats["pair_auprc"]
        + max(0.0, stats["pair_mcc"])
        + stats["l2_topm_precision"]
        + stats["l1_auprc"]
        - loss_penalty * stats["loss"]
    )


def resolve_step_limits(stage: str, args) -> Tuple[int, int]:
    if args.full_epoch:
        return 0, 0
    train_steps = args.train_max_steps
    val_steps = args.val_max_steps
    if train_steps < 0:
        train_steps = 1500 if stage == "pair_fusion" else 1200 if stage == "joint_finetune" or stage in RBP400_TRIAGE_STAGES else 0
    if val_steps < 0:
        val_steps = 400 if stage == "pair_fusion" else 300 if stage == "joint_finetune" or stage in RBP400_TRIAGE_STAGES else 0
    return int(train_steps), int(val_steps)


def append_metrics(path: str, row: Dict):
    exists = os.path.exists(path)
    fieldnames = list(row.keys())
    if exists:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=",")
            old_fieldnames = list(reader.fieldnames or [])
            if old_fieldnames and any(k not in old_fieldnames for k in fieldnames):
                rows = []
                for old_row in reader:
                    # Historical metrics.csv files may contain rows with more
                    # cells than the old header; DictReader stores those under
                    # key None. Drop them while preserving named columns.
                    rows.append({k: old_row.get(k, "") for k in old_fieldnames})
                merged = old_fieldnames + [k for k in fieldnames if k not in old_fieldnames]
                rows.append(row)
                with open(path, "w", newline="", encoding="utf-8") as wf:
                    w = csv.DictWriter(wf, fieldnames=merged, delimiter=",")
                    w.writeheader()
                    w.writerows(rows)
                return
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=",")
        if not exists:
            w.writeheader()
        w.writerow(row)


def make_scheduler(opt, stage: str, total_epochs: int, cfg: Optional[TRIAGEConfig] = None):
    warmup_epochs = 8 if stage == "struct_pretrain" else 3
    min_factor = 0.0
    we = min(int(warmup_epochs), max(1, int(total_epochs) // 8))

    def lr_lambda(ep):
        if ep < we:
            return float(ep + 1) / float(max(we, 1))
        t = min(1.0, float(ep - we) / float(max(int(total_epochs) - we, 1)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * t))
        return float(min_factor + (1.0 - min_factor) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_one_stage(args):
    topk_engineering = bool(getattr(args, "topk_engineering", False))
    pair_test_only = False
    retention_probe = False
    if args.eval_only:
        if not args.resume or not os.path.isfile(args.resume):
            raise FileNotFoundError("--eval-only requires an existing explicit --resume checkpoint")
        if args.skip_test:
            raise ValueError("--eval-only and --skip-test cannot be combined")
        if args.out_dir in (None, "", "..."):
            raise ValueError("--eval-only requires a separate explicit --out-dir")
        if (os.path.exists(os.path.join(args.out_dir, "eval_only_test_metrics.json"))
                or (pair_test_only and os.path.exists(os.path.join(args.out_dir, "pair_test_predictions.tsv")))):
            raise FileExistsError("Evaluation already exists; refusing to overwrite: %s" % args.out_dir)
    cfg = dualsurface_formal_config() if args.stage in DUALSURFACE_STAGES else topk_engineering_data_config()
    for key, value in args.input_paths.items():
        setattr(cfg, key, value)
    if args.d_res_in > 0:
        cfg.d_res_in = args.d_res_in
    if args.d_model > 0:
        cfg.d_model = args.d_model
    if args.topk > 0:
        cfg.topk = args.topk
    if args.topm > 0:
        cfg.topm = args.topm
    if args.batch_size > 0:
        cfg.batch_size = args.batch_size
    if args.l1_batch_size > 0:
        cfg.l1_batch_size = args.l1_batch_size
    if args.l1_lr > 0:
        cfg.l1_lr = args.l1_lr
    if args.lr > 0:
        cfg.lr = args.lr
        cfg.joint_finetune_lr = args.lr
    if args.joint_struct_repeat_cap > 0:
        cfg.joint_struct_repeat_cap = args.joint_struct_repeat_cap
    if args.l1_pos_weight_cap > 0:
        cfg.l1_pos_weight_cap = args.l1_pos_weight_cap
    if args.w_l1_rank >= 0:
        cfg.w_l1_rank = args.w_l1_rank
    if args.l1_rank_margin > 0:
        cfg.l1_rank_margin = args.l1_rank_margin
    if args.w_l1_hard_rank >= 0:
        cfg.w_l1_hard_rank = args.w_l1_hard_rank
    if args.l1_hard_rank_start > 0:
        cfg.l1_hard_rank_start_epoch = args.l1_hard_rank_start
    if args.l1_hard_rank_ramp > 0:
        cfg.l1_hard_rank_ramp_epochs = args.l1_hard_rank_ramp
    if args.w_l1_topband_bce >= 0:
        cfg.w_l1_topband_bce = args.w_l1_topband_bce
    if args.l1_topband_start > 0:
        cfg.l1_topband_start_epoch = args.l1_topband_start
    if args.l1_topband_ramp > 0:
        cfg.l1_topband_ramp_epochs = args.l1_topband_ramp
    if args.l1_topband_frac > 0:
        cfg.l1_topband_frac = args.l1_topband_frac
    if args.w_l1_l10_boundary >= 0:
        cfg.w_l1_l10_boundary = args.w_l1_l10_boundary
    if args.l1_l10_boundary_start > 0:
        cfg.l1_l10_boundary_start_epoch = args.l1_l10_boundary_start
    if args.l1_l10_boundary_ramp > 0:
        cfg.l1_l10_boundary_ramp_epochs = args.l1_l10_boundary_ramp
    if args.l1_l10_boundary_margin > 0:
        cfg.l1_l10_boundary_margin = args.l1_l10_boundary_margin
    if args.l1_extreme_label_weight > 0:
        cfg.l1_extreme_label_weight = args.l1_extreme_label_weight
    if args.l1_zero_label_weight >= 0:
        cfg.l1_zero_label_weight = args.l1_zero_label_weight
    if args.l1_full_label_weight >= 0:
        cfg.l1_full_label_weight = args.l1_full_label_weight
    if args.include_zero_label_proteins:
        cfg.l1_exclude_zero_label_proteins = False
    if args.l1_ager_alpha >= 0:
        cfg.l1_ager_alpha = args.l1_ager_alpha
    if args.l1_ager_radius > 0:
        cfg.l1_ager_radius = args.l1_ager_radius
    if args.l1_ager_top_m > 0:
        cfg.l1_ager_top_m = args.l1_ager_top_m
    if args.num_workers >= 0:
        cfg.num_workers = args.num_workers
    if args.l1_num_workers >= 0:
        cfg.l1_num_workers = args.l1_num_workers
    if args.val_fraction > 0:
        cfg.val_fraction = args.val_fraction
    if args.test_fraction > 0:
        cfg.test_fraction = args.test_fraction
    if args.max_pair_len > 0:
        cfg.max_pair_len = args.max_pair_len
    if args.max_site_len > 0:
        cfg.max_site_len = args.max_site_len
    if args.stage in DUALSURFACE_STAGES:
        cfg.dualsurface_root = args.dualsurface_root or cfg.dualsurface_root
        cfg.dualsurface_esm_dir = args.dualsurface_esm_dir or cfg.dualsurface_esm_dir
        cfg.dualsurface_fold = args.dualsurface_fold
        print(f"[esm-cache] DualSurface expects frozen feature cache dir={cfg.dualsurface_esm_dir}", flush=True)
    else:
        pass
    apply_epoch_override(cfg, args.stage, args.epochs)
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TriageHL(cfg).to(device)
    if device.type == "cuda":
        # PyTorch 1.13 requires the CUDA context to exist before resetting
        # allocator peak statistics. Moving the model initializes that context.
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = args.out_dir
    if out_dir in (None, "", "..."):
        raise ValueError("Supply an output directory with --output")
    os.makedirs(out_dir, exist_ok=True)
    if args.stage in DUALSURFACE_STAGES:
        resume = args.resume
        if resume in (None, "", "..."):
            raise ValueError("Surface training requires a checkpoint supplied with --init")
        print(
            "[dualsurface-formal] folds=%s current_fold=%d mode=%s batch_size=%d "
            "lr=%.2e epochs=%d patience=%d workers=%d out_dir=%s"
            % (
                list(DUALSURFACE_FORMAL_FOLDS), args.dualsurface_fold,
                args.dualsurface_mode, cfg.batch_size, cfg.lr,
                cfg.epochs_dualsurface_pretrain,
                cfg.patience_dualsurface_pretrain, cfg.num_workers, out_dir,
            ),
            flush=True,
        )
    else:
        resume = args.resume or default_resume_for_stage(args.stage, out_dir, topk_engineering=topk_engineering)
    if resume and not os.path.isfile(resume):
        raise FileNotFoundError(resume)
    if resume and os.path.exists(resume):
        missing, unexpected, skipped = load_resume(model, resume, device)
        if missing or unexpected or skipped:
            raise RuntimeError("Frozen evaluation requires complete checkpoint compatibility")
    elif resume:
        print(f"[resume] expected checkpoint not found, starting fresh: {resume}", flush=True)

    if args.stage == "joint_finetune":
        opt_lr = float(getattr(cfg, "joint_finetune_lr", cfg.lr))
    else:
        opt_lr = float(cfg.lr)
    opt = None if args.eval_only else torch.optim.AdamW(
        retention_parameter_groups(model, cfg) if retention_probe else model.parameters(),
        lr=opt_lr, weight_decay=cfg.weight_decay)
    scheduler = make_scheduler(opt, args.stage, stage_epochs(cfg, args.stage), cfg) if args.use_scheduler and opt is not None else None
    struct_loader, pair_loader, struct_val_loader, pair_val_loader, struct_test_loader, pair_test_loader = make_loaders(cfg, args)

    retention_reference = None
    retention_surface_reference = None

    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval-only requires an explicit --resume checkpoint")
        if not os.path.isfile(args.resume):
            raise FileNotFoundError("evaluation checkpoint not found: %s" % args.resume)
        prediction_rows = [] if pair_test_only else None
        test_batches = iter_stage_batches(args.stage, struct_test_loader, pair_test_loader, cfg)
        test_stats = collect_epoch_stats(
            model,
            test_batches,
            cfg,
            device,
            -1,
            train_mode=False,
            max_steps=0,
            progress_label=f"{args.stage}/eval_only_test",
            progress_every=args.progress_every,
            pair_predictions=prediction_rows,
        )
        if test_stats["skipped_nonfinite_batches"]:
            raise RuntimeError("Frozen evaluation skipped non-finite batches; no PASS report written")
        required_metrics = (
            ("pair_auprc", "pair_auroc", "pair_mcc") if pair_test_only
            else (("l1_auprc", "dualsurface_interface_auprc") if args.stage in DUALSURFACE_STAGES
                  else ("loss",))
        )
        if not all(math.isfinite(float(test_stats[k])) for k in required_metrics):
            raise RuntimeError("Non-finite primary evaluation metrics; no PASS report written")
        report = {
            "status": "PASS",
            "stage": args.stage,
            "fold": int(args.dualsurface_fold) if args.stage in DUALSURFACE_STAGES else None,
            "dualsurface_mode": args.dualsurface_mode if args.stage in DUALSURFACE_STAGES else None,
            "checkpoint": args.resume,
            "metrics": {key: value if math.isfinite(float(value)) else None for key, value in test_stats.items()},
        }
        report_path = os.path.join(out_dir, "eval_only_test_metrics.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        if args.stage in DUALSURFACE_STAGES:
            print(
                "[eval-only][test] fold=%d rna_auprc=%.4f rna_pos_rate=%.4f "
                "rna_lift=%.2f interface_auprc=%.4f interface_pos_rate=%.4f "
                "interface_lift=%.2f R@L/5=%.4f R@L/10=%.4f P@10=%.4f"
                % (
                    args.dualsurface_fold,
                    test_stats["l1_auprc"], test_stats["l1_positive_rate"],
                    test_stats["l1_auprc_lift"],
                    test_stats["dualsurface_interface_auprc"],
                    test_stats["dualsurface_interface_positive_rate"],
                    test_stats["dualsurface_interface_auprc_lift"],
                    test_stats["l1_recall_l5"], test_stats["l1_recall_l10"],
                    test_stats["l1_precision_10"],
                ),
                flush=True,
            )
        print(f"[eval-only] report={report_path}", flush=True)
        print("Evaluation complete.", flush=True)
        return

    ckpt_path = os.path.join(out_dir, ckpt_name_for_stage(args.stage, topk_engineering=topk_engineering))
    metrics_path = os.path.join(out_dir, "metrics.csv")
    best_metric, best_epoch = read_checkpoint_score(ckpt_path, device)
    if args.reset_best:
        if math.isfinite(best_metric):
            print(
                f"[best] reset requested; preserving existing checkpoint for comparison "
                f"path={ckpt_path} metric={best_metric:.6f} epoch={best_epoch}",
                flush=True,
            )
        else:
            print(f"[best] reset requested; no existing checkpoint, starting fresh path={ckpt_path}", flush=True)
            best_metric = -1.0
            best_epoch = 0
    elif math.isfinite(best_metric):
        print(f"[best] existing checkpoint={ckpt_path} metric={best_metric:.6f} epoch={best_epoch}", flush=True)
    else:
        best_metric = -1.0
        best_epoch = 0
    train_max_steps, val_max_steps = resolve_step_limits(args.stage, args)
    patience = args.patience if args.patience is not None and args.patience >= 0 else stage_patience(cfg, args.stage)
    if train_max_steps or val_max_steps:
        print(
            f"[epoch-limit] train_max_steps={train_max_steps or 'all'} "
            f"val_max_steps={val_max_steps or 'all'}; use --full-epoch for full data pass",
            flush=True,
        )

    stale_epochs = 0
    run_best_metric = -float("inf")
    run_best_epoch = 0
    last_trainability = ""
    pareto_avg_state: Optional[Dict[str, torch.Tensor]] = None
    pareto_avg_n = 0
    pareto_epochs: List[int] = []
    ema_decay = float(getattr(cfg, "l1_ema_decay", 0.0)) if args.stage in RBP400_STAGES else 0.0
    ema_state: Optional[Dict[str, torch.Tensor]] = init_ema_state(model) if ema_decay > 0 else None
    if ema_state is not None:
        print(f"[ema] enabled decay={ema_decay:.4f} validation/checkpoints use EMA weights", flush=True)
    rbp400_sidecar_paths: Dict[str, str] = {}
    rbp400_sidecar_best: Dict[str, float] = {}
    rbp400_sidecar_epochs: Dict[str, int] = {}
    retention_best = None
    for ep in range(1, stage_epochs(cfg, args.stage) + 1):
        trainability = set_requires_grad_by_stage(model, args.stage, ep, args.freeze_pair_local_epochs)
        if trainability != last_trainability:
            print(f"[trainability] ep={ep} {trainability}", flush=True)
            last_trainability = trainability
        train_stats = collect_epoch_stats(
            model,
            iter_stage_batches(args.stage, struct_loader, pair_loader, cfg),
            cfg,
            device,
            ep,
            train_mode=True,
            opt=opt,
            max_steps=train_max_steps,
            progress_label=f"{args.stage}/train",
            progress_every=args.progress_every,
            ema_state=ema_state,
            ema_decay=ema_decay,
        )
        train_weight_state = None
        if ema_state is not None:
            train_weight_state = clone_state_cpu(model)
            load_state_cpu(model, ema_state, device)
        val_stats = collect_epoch_stats(
            model,
            (("dualsurface", b) for b in struct_val_loader) if retention_probe else
            iter_stage_batches(args.stage, struct_val_loader, pair_val_loader, cfg),
            cfg,
            device,
            ep,
            train_mode=False,
            max_steps=val_max_steps,
            progress_label=f"{args.stage}/val",
            progress_every=args.progress_every,
        )
        score = validation_score(args.stage, val_stats, cfg, args.score_loss_penalty)
        retention_ok = True
        sidecar_saved: List[str] = []
        is_run_best = retention_ok and score > run_best_metric + args.min_delta
        if is_run_best:
            run_best_metric = score
            run_best_epoch = ep
            stale_epochs = 0
        else:
            stale_epochs += 1
        is_best = retention_ok and score > best_metric + args.min_delta
        if is_best:
            best_metric = score
            best_epoch = ep
            save_checkpoint(ckpt_path, model, cfg, args.stage, ep, best_metric)
        if train_weight_state is not None:
            load_state_cpu(model, train_weight_state, device)

        row = {
            "stage": args.stage,
            "epoch": ep,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "pair_auprc": val_stats["pair_auprc"],
            "pair_auroc": val_stats["pair_auroc"],
            "pair_mcc": val_stats["pair_mcc"],
            "l1_auprc": val_stats["l1_auprc"],
            "l1_auroc": val_stats["l1_auroc"],
            "l1_mcc": val_stats["l1_mcc"],
            "l1_acc": val_stats["l1_acc"],
            "l1_precision": val_stats["l1_precision"],
            "l1_recall": val_stats["l1_recall"],
            "l1_f1": val_stats["l1_f1"],
            "l1_thr": val_stats["l1_thr"],
            "l1_recall_l5": val_stats["l1_recall_l5"],
            "l1_recall_l10": val_stats["l1_recall_l10"],
            "l1_precision_10": val_stats["l1_precision_10"],
            "l1_hit_2": val_stats["l1_hit_2"],
            "l1_hit_20": val_stats["l1_hit_20"],
            "raw_l1_recall_l5": val_stats.get("raw_l1_recall_l5", float("nan")),
            "raw_l1_recall_l10": val_stats.get("raw_l1_recall_l10", float("nan")),
            "raw_l1_precision_10": val_stats.get("raw_l1_precision_10", float("nan")),
            "raw_l1_hit_20": val_stats.get("raw_l1_hit_20", float("nan")),
            "l1_topk_n": val_stats["l1_topk_n"],
            "l2_topk_precision": val_stats["l2_topm_precision"],
            "l2_topm_precision": val_stats["l2_topm_precision"],
            "l2_topl_precision": val_stats["l2_topl_precision"],
            "contact_density": val_stats["contact_density"],
            "l2_topm_enrichment": val_stats["l2_topm_enrichment"],
            "l2_topl_enrichment": val_stats["l2_topl_enrichment"],
            "dualsurface_interface_auprc": val_stats.get("dualsurface_interface_auprc", 0.0),
            "mean_g_res": val_stats["mean_g_res"],
            "mean_g_interface": val_stats["mean_g_interface"],
            "mean_g_pair": val_stats["mean_g_pair"],
            "mean_evidence_reliability": val_stats["mean_evidence_reliability"],
            "mean_L_res_A": val_stats.get("mean_L_res_A", float("nan")),
            "mean_L_l1_rank_A": val_stats.get("mean_L_l1_rank_A", float("nan")),
            "mean_L_l1_hard_rank_A": val_stats.get("mean_L_l1_hard_rank_A", float("nan")),
            "mean_w_l1_hard_rank": val_stats.get("mean_w_l1_hard_rank", 0.0),
            "mean_L_l1_l10_boundary_A": val_stats.get("mean_L_l1_l10_boundary_A", float("nan")),
            "mean_w_l1_l10_boundary": val_stats.get("mean_w_l1_l10_boundary", 0.0),
            
            "val_score": score,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "is_best": int(is_best),
            "run_best_metric": run_best_metric,
            "run_best_epoch": run_best_epoch,
            "is_run_best": int(is_run_best),
            "stale_epochs": stale_epochs,
            "lr": opt.param_groups[0]["lr"],
        }
        append_metrics(metrics_path, row)
        if "mean_weighted_L_gate_regularization" in train_stats:
            # Separate diagnostics keep historical metrics.csv headers intact.
            pair_loss_record = {"epoch": ep, "stage": args.stage,
                                "w_gate_regularization": float(cfg.w_gate_regularization),
                                "w_l2_mil_weak": float(cfg.w_l2_mil_weak),
                                "n_pair_batches": train_stats["n_pair_batches"]}
            for prefix, stats in (("train", train_stats), ("validation", val_stats)):
                pair_loss_record[prefix] = {
                    key[5:]: value for key, value in stats.items()
                    if key.startswith(("mean_L_", "mean_weighted_L_", "mean_gate_",
                                       "mean_pair_gradient_norm"))}
            with open(os.path.join(out_dir, "pair_loss_diagnostics.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps(pair_loss_record, allow_nan=False) + "\n")
        if args.stage in DUALSURFACE_STAGES:
            metric_text = (
                f"rna_auprc={row['l1_auprc']:.4f} "
                f"interface_endpoint_auprc={row['dualsurface_interface_auprc']:.4f}"
            )
        elif args.stage in ("debug", "struct_pretrain"):
            metric_text = (
                f"pair=N/A l1={row['l1_auprc']:.4f} "
                f"l2TopM={row['l2_topm_precision']:.4f} l2TopL={row['l2_topl_precision']:.4f} "
                f"density={row['contact_density']:.4f} "
                f"enrichM={row['l2_topm_enrichment']:.2f} enrichL={row['l2_topl_enrichment']:.2f}"
            )
        else:
            metric_text = f"auprc={row['pair_auprc']:.4f} auroc={row['pair_auroc']:.4f} mcc={row['pair_mcc']:.4f}"
        metric_tag = f"{args.stage}/val" if args.stage in L1_STAGES or args.stage in RBP400_TRIAGE_STAGES else args.stage
        print(
            f"[{metric_tag}] ep={ep} train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"{metric_text} score={score:.4f} best={best_metric:.4f}@ep{best_epoch} "
            f"saved={int(is_best)} lr={row['lr']:.2e} "
            f"g=({row['mean_g_res']:.2f},{row['mean_g_interface']:.2f},{row['mean_g_pair']:.2f})",
            flush=True,
        )
        if scheduler is not None:
            scheduler.step()
        if patience > 0 and stale_epochs >= patience:
            print(
                f"[early-stop] no run-local improvement for {stale_epochs} epochs "
                f"(run_best={run_best_metric:.4f}@ep{run_best_epoch}, "
                f"global_best={best_metric:.4f}@ep{best_epoch})",
                flush=True,
            )
            break



    print(f"[best] {ckpt_path} metric={best_metric:.6f} epoch={best_epoch}", flush=True)
    if os.path.exists(ckpt_path):
        load_resume(model, ckpt_path, device)
        if args.skip_test:
            print(
                "[test] Skipped during training.",
                flush=True,
            )
            if device.type == "cuda":
                print(
                    "[gpu-memory] peak_allocated_GiB=%.2f peak_reserved_GiB=%.2f"
                    % (
                        torch.cuda.max_memory_allocated(device) / 1024 ** 3,
                        torch.cuda.max_memory_reserved(device) / 1024 ** 3,
                    ),
                    flush=True,
                )
            print(f"[metrics] {metrics_path}", flush=True)
            return
        test_stats = collect_epoch_stats(
            model,
            iter_stage_batches(args.stage, struct_test_loader, pair_test_loader, cfg),
            cfg,
            device,
            best_epoch,
            train_mode=False,
            max_steps=0,
            progress_label=f"{args.stage}/test",
            progress_every=args.progress_every,
        )
        if args.stage in DUALSURFACE_STAGES:
            test_text = (
                f"rna_auprc={test_stats['l1_auprc']:.4f} "
                f"interface_endpoint_auprc={test_stats['dualsurface_interface_auprc']:.4f}"
            )
        elif args.stage in ("debug", "struct_pretrain"):
            test_text = (
                f"l1={test_stats['l1_auprc']:.4f} l2TopM={test_stats['l2_topm_precision']:.4f} "
                f"l2TopL={test_stats['l2_topl_precision']:.4f}"
            )
        else:
            test_text = (
                f"auprc={test_stats['pair_auprc']:.4f} auroc={test_stats['pair_auroc']:.4f} "
                f"mcc={test_stats['pair_mcc']:.4f} acc={test_stats['acc']:.4f} "
                f"precision={test_stats['precision']:.4f} recall={test_stats['recall']:.4f} "
                f"f1={test_stats['f1']:.4f}"
            )
        print(f"[test] stage={args.stage} best_epoch={best_epoch} {test_text}", flush=True)
    if device.type == "cuda":
        print(
            "[gpu-memory] peak_allocated_GiB=%.2f peak_reserved_GiB=%.2f"
            % (
                torch.cuda.max_memory_allocated(device) / 1024 ** 3,
                torch.cuda.max_memory_reserved(device) / 1024 ** 3,
            ),
            flush=True,
        )
    print(f"[metrics] {metrics_path}", flush=True)


