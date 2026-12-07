"""Command-line interfaces for training and scoring TRIAGE-HL."""
import argparse
import math
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import bernett, expanded, stages, surface
from .inputs import BernettFeatures, Embeddings, pairs
from .io import checkpoint_config, load_torch, read, save, save_torch, seed_all, table
from .model import LAYER_COMBINATIONS, TRIAGEConfig, TriageHL

PACKAGE = Path(__file__).parent
SPLITS = PACKAGE.parent / "data" / "expanded"


def common(parser, training):
    parser.add_argument("--output", type=Path, metavar="...", required=True, help="New output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    if training:
        parser.add_argument("--seed", type=int)
        parser.add_argument("--epochs", type=int, help="Override the protocol epoch budget")
    else:
        parser.add_argument("--checkpoint", required=True, type=Path)
        parser.add_argument("--split", choices=("val", "test"), default="test")


def parse(training):
    parser = argparse.ArgumentParser(description=("Train" if training else "Evaluate") + " TRIAGE-HL")
    tasks = parser.add_subparsers(dest="task", required=True)
    pair = tasks.add_parser("expanded", help="RBP400-Expanded pair classification")
    pair.add_argument("--splits", type=Path, metavar="...", default=SPLITS)
    pair.add_argument("--features", required=True, type=Path)
    pair.add_argument("--sequences", required=True, type=Path)
    if training:
        pair.add_argument("--init", type=Path, metavar="...", required=True)
        pair.add_argument("--mode", choices=tuple(LAYER_COMBINATIONS), default="full")
    common(pair, training)
    benchmark = tasks.add_parser("bernett", help="Bernett pair classification")
    benchmark.add_argument("--splits", required=True, type=Path)
    benchmark.add_argument("--features", required=True, type=Path)
    common(benchmark, training)
    ds = tasks.add_parser("surface", help="DualSurface-RNA binding surfaces")
    ds.add_argument("--dataset", type=Path, metavar="...", required=True)
    ds.add_argument("--features", type=Path, metavar="...", required=True)
    ds.add_argument("--fold", type=int, choices=range(5), required=True)
    if training:
        ds.add_argument("--init", type=Path, metavar="...", required=True)
        ds.add_argument("--mode", choices=("full-j", "union", "full-r", "rna-only"), required=True)
    common(ds, training)
    if training:
        base = tasks.add_parser("base", help="Structural pretraining, pair fusion and joint fine-tuning")
        base.add_argument("--stage", required=True, choices=("struct_pretrain", "pair_fusion", "joint_finetune"))
        base.add_argument("--data", type=Path, metavar="...", required=True, help="Prepared structural and pair inputs")
        base.add_argument("--init", type=Path, metavar="...", help="Checkpoint from the preceding stage")
        common(base, training)
    args = parser.parse_args()
    if training and args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if training and args.task == "base" and args.stage != "struct_pretrain" and not args.init:
        parser.error("The pair and joint stages require --init")
    return args


def restore(path, device):
    ck = load_torch(path)
    model = TriageHL(TRIAGEConfig(**checkpoint_config(ck["config"])))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.to(device).eval(), ck


def pair_rows(args, split):
    return [(r["protein_A"], r["protein_B"], int(r["label"])) for r in pairs(args.splits, split)]


def verify_separation(rows, protein_disjoint):
    seen_pairs, seen_ids = set(), set()
    for records in rows.values():
        current = {tuple(sorted((r["protein_A"], r["protein_B"]))) for r in records}
        ids = {uid for pair in current for uid in pair}
        if seen_pairs & current or (protein_disjoint and seen_ids & ids):
            raise ValueError("Overlapping partitions in the supplied split tables")
        seen_pairs.update(current)
        seen_ids.update(ids)


def run_expanded(args, policy, device, training):
    features = Embeddings(args.features, args.sequences)
    if not training:
        model, ck = restore(args.checkpoint, device)
        metrics, rows = expanded.evaluate(model, pairs(args.splits, args.split), features,
                                          ck["mode"], device, policy["threshold"])
        table(args.output / "predictions.tsv", rows)
        save(args.output / "metrics.json", metrics)
        return
    partitions = {s: pairs(args.splits, s) for s in ("train", "val", "test")}
    verify_separation(partitions, protein_disjoint=True)
    ck = load_torch(args.init)
    seed_all(args.seed)
    initial = expanded.new_model(ck, policy, args.mode, device)
    _, predictions = expanded.evaluate(initial, partitions["train"], features, args.mode,
                                        device, policy["threshold"])
    rate = np.mean([int(r["label"]) for r in partitions["train"]])
    shift = float(math.log(rate / (1 - rate)) - np.mean([r["mean_logit"] for r in predictions]))
    del initial
    save(args.output / "initialization.json", {"intercept_shift": shift})
    expanded.train_one(ck, policy, args.mode, args.seed, partitions, features, args.output, device, shift)


def run_bernett(args, policy, device, training):
    features = BernettFeatures(args.features)
    settings = policy["training"]
    def loader(rows, generator=None):
        return DataLoader(bernett.PairDataset(rows, features), batch_size=settings["batch_size"],
                          shuffle=generator is not None, generator=generator, collate_fn=stages.collate_pad)
    if not training:
        model, ck = restore(args.checkpoint, device)
        rows = pair_rows(args, args.split)
        predictions = []
        with torch.inference_mode():
            for batch in loader(rows):
                out = stages.forward_batch(model, stages.batch_to_device(batch, device))
                predictions.extend(out["p_triage"].flatten().tolist())
        result = bernett.metrics([r[2] for r in rows], predictions)
        records = [dict(protein_A=a, protein_B=b, label=y, probability=p)
                   for (a, b, y), p in zip(rows, predictions)]
        table(args.output / "predictions.tsv", records)
        save(args.output / "metrics.json", result)
        return
    parts = {s: pairs(args.splits, s) for s in ("train", "val")}
    verify_separation(parts, protein_disjoint=False)
    data = {s: [(r["protein_A"], r["protein_B"], int(r["label"])) for r in rows]
            for s, rows in parts.items()}
    cfg = TRIAGEConfig(**policy["model"])
    cfg.grad_clip = settings["grad_clip"]
    seed_all(args.seed)
    model = TriageHL(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    best, stale, history = -math.inf, 0, []
    for epoch in range(1, (args.epochs or settings["epochs"]) + 1):
        gen = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        stats, _ = bernett.epoch_pass(model, loader(data["train"], gen), opt, cfg, device, epoch,
                                      stages, settings["progress_every"], None)
        _, val = bernett.epoch_pass(model, loader(data["val"]), None, cfg, device, epoch,
                                    stages, settings["progress_every"], None)
        improved = val["MCC"] > best + settings["min_delta"]
        if improved:
            best, stale = val["MCC"], 0
            save_torch(args.output / "best.pt", dict(model_state_dict=model.state_dict(),
                       config=asdict(cfg), stage="bernett", seed=args.seed, epoch=epoch, validation=val))
        else:
            stale += 1
        history.append(dict(epoch=epoch, train=stats, validation=val, selected=improved))
        save(args.output / "history.json", history)
        if stale >= settings["patience"]:
            break


def run_stages(args):
    defaults = read(PACKAGE / "stage_defaults.json")
    defaults.update(device=args.device, seed=args.seed, out_dir=str(args.output), full_epoch=True,
                    skip_test=True, input_paths={}, num_workers=0, resume=None)
    if args.init:
        if not args.init.is_file():
            raise FileNotFoundError(args.init)
        defaults["resume"] = str(args.init)
    if args.epochs:
        defaults["epochs"] = args.epochs
    if args.task == "surface":
        defaults.update(stage="dualsurface_pretrain", dualsurface_fold=args.fold,
                        dualsurface_mode="union" if args.mode == "union" else "full",
                        dualsurface_root=str(args.dataset), dualsurface_esm_dir=str(args.features))
    else:
        defaults.update(stage=args.stage, topk_engineering=True)
        if args.stage == "joint_finetune":
            defaults.update(epochs=args.epochs or 8, lr=2e-5, patience=4, joint_struct_repeat_cap=4)
        layout = {"pair_fourpack_dir": ".../pair_data/TUnA_Intra0/fourpack",
                  "site_global_dir": ".../site_data/site_global", "pair_esm_dir": ".../esm_embeddings/pair",
                  "site_esm_dir": ".../esm_embeddings/site"}
        defaults["input_paths"] = {
            key: str(args.data / Path(template).relative_to("...")) for key, template in layout.items()
        }
        for path in defaults["input_paths"].values():
            if not Path(path).is_dir():
                raise FileNotFoundError(path)
    stages.train_one_stage(SimpleNamespace(**defaults))
    name = stages.ckpt_name_for_stage(defaults["stage"], topk_engineering=args.task == "base")
    if not (args.output / name).is_file():
        raise RuntimeError("Validation did not select a checkpoint. Check class counts and validation metrics.")


def run_surface(args, policy, device, training):
    policy.update(dataset_root=str(args.dataset), esm_dir=str(args.features))
    if training and args.mode in ("full-j", "union"):
        run_stages(args)
    elif training:
        surface.fit_one(policy, load_torch(args.init), args.fold, args.seed,
                        "full" if args.mode == "full-r" else "rna_only", args.output, device, stages)
    else:
        model, ck = restore(args.checkpoint, device)
        fold = ck.get("fold", ck["config"].get("dualsurface_fold"))
        if fold is not None and fold != args.fold:
            raise ValueError(f"Checkpoint fold {fold} differs from requested fold {args.fold}")
        dataset = surface.dataset(policy, model.cfg, args.fold, args.split)
        surface.evaluate(model, dataset, device, stages, args.split, policy["progress_every"], args.output)


def main(training):
    args = parse(training)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but unavailable")
    protocols = read(PACKAGE / "protocols.json")
    if training:
        if args.seed is None:
            args.seed = 42 if args.task == "base" or (args.task == "surface" and args.mode in ("full-j", "union")) else 7
        policy = protocols.get({"surface":"matched"}.get(args.task, args.task), {})
        if args.epochs and args.task in ("expanded", "surface"):
            policy["epochs"] = args.epochs
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError(f"Choose an empty output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == "expanded":
        torch.backends.cudnn.enabled = False
        torch.backends.mkldnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        run_expanded(args, protocols["expanded"], device, training)
    elif args.task == "bernett":
        run_bernett(args, protocols["bernett"], device, training)
    elif args.task == "surface":
        if training and args.mode in ("full-r", "rna-only"):
            torch.backends.cudnn.enabled = False
        run_surface(args, protocols["matched"], device, training)
    else:
        run_stages(args)


