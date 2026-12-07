"""Residue embeddings from ESM-2 layer 33."""
import hashlib
import os
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


ESM_LAYER = 33
ESM_DIM = 1280
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


def read_fasta(path: Path) -> str:
    values = []
    headers = 0
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line in handle:
            text = line.strip()
            if text.startswith(">"):
                headers += 1
            if text and not text.startswith(">"):
                values.append("".join(text.split()).upper())
    if headers != 1:
        raise ValueError(f"Expected one FASTA record in {path.name}")
    sequence = "".join(values)
    if not sequence:
        raise ValueError("empty FASTA sequence: %s" % path)
    invalid = sorted(set(sequence).difference(VALID_AA))
    if invalid:
        raise ValueError("unsupported residues %s in %s" % ("".join(invalid), path))
    return sequence


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def window_starts(length: int, window: int, overlap: int) -> List[int]:
    if length <= window:
        return [0]
    stride = window - overlap
    if stride <= 0:
        raise ValueError("window overlap must be smaller than window size")
    values = list(range(0, max(1, length - window + 1), stride))
    final = length - window
    if values[-1] != final:
        values.append(final)
    return values


class ESMEmbedder(object):
    def __init__(
        self,
        checkpoint: Path,
        device: str,
        output_dtype: str,
        compute_dtype: str,
    ):
        # PyTorch 1.13 + CUDA 11.6 can fail inside cublasLtMatmul for ESM2
        # projection shapes close to 1024 tokens. This documented PyTorch
        # compatibility switch forces the older, stable addmm path. It must be
        # set before importing torch.
        os.environ.setdefault("DISABLE_ADDMM_CUDA_LT", "1")
        import torch
        import esm

        self.torch = torch
        self.device = torch.device(device)
        self.output_dtype = np.float16 if output_dtype == "float16" else np.float32
        self.compute_dtype = str(compute_dtype)
        print("[esm] loading checkpoint=%s device=%s" % (checkpoint, self.device), flush=True)
        model_data = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        model_name = checkpoint.stem
        regression_path = checkpoint.with_name(
            checkpoint.stem + "-contact-regression.pt"
        )
        regression_data = None
        if regression_path.exists():
            regression_data = torch.load(str(regression_path), map_location="cpu", weights_only=True)
            print("[esm] contact regression loaded=%s" % regression_path, flush=True)
        else:
            print(
                "[esm] contact regression absent; residue embeddings are unaffected "
                "and contact prediction is disabled",
                flush=True,
            )
        core_loader = getattr(esm.pretrained, "load_model_and_alphabet_core", None)
        if core_loader is None:
            raise RuntimeError(
                "installed fair-esm lacks load_model_and_alphabet_core; "
                "cannot safely load a model without contact-regression weights"
            )
        model, alphabet = core_loader(model_name, model_data, regression_data)
        model.eval()
        if self.device.type == "cuda" and self.compute_dtype == "float16":
            model = model.half()
        elif self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.model = model.to(self.device)
        self.batch_converter = alphabet.get_batch_converter()

    def _forward(self, items: Sequence[Tuple[str, str]]) -> List[np.ndarray]:
        torch = self.torch
        labels, strings, tokens = self.batch_converter(list(items))
        del labels
        tokens = tokens.to(self.device)
        with torch.no_grad():
            result = self.model(tokens, repr_layers=[ESM_LAYER], return_contacts=False)
        representations = result["representations"][ESM_LAYER]
        outputs = []
        for index, sequence in enumerate(strings):
            array = representations[index, 1 : len(sequence) + 1].detach().float().cpu().numpy()
            if array.shape != (len(sequence), ESM_DIM):
                raise RuntimeError("unexpected ESM shape %s for length %d" % (array.shape, len(sequence)))
            outputs.append(array)
        del result, representations, tokens
        return outputs

    def embed_short_batch(self, items: Sequence[Tuple[str, str]]) -> List[np.ndarray]:
        return [array.astype(self.output_dtype) for array in self._forward(items)]

    def embed_long(self, digest: str, sequence: str, window: int, overlap: int) -> np.ndarray:
        starts = window_starts(len(sequence), window, overlap)
        total = np.zeros((len(sequence), ESM_DIM), dtype=np.float32)
        count = np.zeros((len(sequence), 1), dtype=np.float32)
        # Process long-sequence windows one at a time. Attention memory is
        # quadratic in window length, so batching several 1022-aa windows is
        # needlessly fragile even on a large GPU.
        for start in starts:
            item = [("%s_%d" % (digest[:12], start), sequence[start : start + window])]
            chunk = self._forward(item)[0]
            stop = start + chunk.shape[0]
            total[start:stop] += chunk
            count[start:stop] += 1.0
        if np.any(count == 0):
            raise RuntimeError("long-sequence windowing left uncovered residues: %s" % digest)
        return (total / count).astype(self.output_dtype)
