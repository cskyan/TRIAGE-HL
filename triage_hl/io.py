import csv
import io
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as handle:
        torch.save(value, handle)
    os.replace(str(tmp), str(path))


def table(path, rows):
    if not rows:
        return
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text.getvalue(), encoding="utf-8")
    os.replace(str(tmp), str(path))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_torch(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def checkpoint_config(saved):
    from dataclasses import fields
    from .model import TRIAGEConfig
    fields_by_name = {f.name for f in fields(TRIAGEConfig)}
    return {k: v for k, v in saved.items() if k in fields_by_name
            and not k.endswith(("_root", "_dir", "_id_list"))}
