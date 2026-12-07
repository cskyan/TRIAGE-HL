import gc
import random
import time
from dataclasses import asdict, fields
import numpy as np
import torch
from .io import read, save, table, save_torch, load_torch, seed_all, checkpoint_config
from .model import TRIAGEConfig, TriageHL, LAYER_COMBINATIONS
from .losses import compute_layer_pair_loss

def rng_state():
    return dict(python=random.getstate(), numpy=[x.tolist() if isinstance(x, np.ndarray) else x for x in np.random.get_state()],
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def model_config(checkpoint, cfg):
    names = {f.name for f in fields(TRIAGEConfig)}
    saved = checkpoint_config(checkpoint["config"])
    if not isinstance(saved, dict):
        saved = asdict(saved)
    mc = TRIAGEConfig(**{k: v for k, v in saved.items() if k in names})
    if mc.d_res_in != 1309:
        raise ValueError("This protocol requires 1280 ESM + 29 unavailable auxiliary channels")
    mc.l1_single_chain_mode = False
    mc.dualsurface_retention = False
    mc.use_coords_geometry = False
    for name, value in cfg["loss"].items():
        if not hasattr(mc, name):
            raise ValueError("Unknown loss: " + name)
        setattr(mc, name, float(value))
    return mc


def active_parameters(model, mode):
    active = LAYER_COMBINATIONS[mode]
    prefixes = ["projA.", "projB.", "filmA.", "filmB.", "encA.", "encB.", "cross."]
    if 0 in active:
        prefixes += ["res_head_A.", "res_head_B.", "res_vec.", "res_logit."]
    if 1 in active:
        prefixes += ["l2_projA.", "l2_projB.", "l2_refine.", "interface_vec.", "interface_logit."]
    if 2 in active:
        prefixes += ["attn_pool.", "pair_vec.", "pair_logit."]
    if len(active) > 1:
        prefixes += ["gate."]
    selected = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(any(name.startswith(p) for p in prefixes))
        if parameter.requires_grad:
            selected.append(dict(name=name, elements=parameter.numel()))
    return selected


def new_model(checkpoint, cfg, mode, device, shift=0.0):
    mc = model_config(checkpoint, cfg)
    model = TriageHL(mc)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    # Apply the training-set prior shift to each active branch.
    with torch.no_grad():
        for i, head in enumerate((model.res_logit, model.interface_logit, model.pair_logit)):
            if i in LAYER_COMBINATIONS[mode]:
                head.bias.add_(float(shift))
    active_parameters(model, mode)
    return model.to(device)


def batch_for(row, features, device, reverse=False):
    a, b = row["protein_A"], row["protein_B"]
    if reverse:
        a, b = b, a
    def tensor(uid):
        x = torch.from_numpy(features[uid]).to(device=device, dtype=torch.float32)
        x = torch.cat((x, x.new_zeros((len(x), 29))), dim=1).unsqueeze(0)
        return x, torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    ra, ma = tensor(a)
    rb, mb = tensor(b)
    return dict(resA=ra, maskA=ma, resB=rb, maskB=mb,
                y_pair=torch.tensor([float(row["label"])], device=device))


def forward(model, batch, mode):
    return model(resA=batch["resA"], maskA=batch["maskA"],
                 resB=batch["resB"], maskB=batch["maskB"], layer_mode=mode)


def metrics(rows, threshold=0.5):
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 matthews_corrcoef, f1_score, confusion_matrix)
    y = np.asarray([int(r["label"]) for r in rows])
    scores = np.asarray([r["probability"] for r in rows], dtype=float)
    if not np.isfinite(scores).all() or set(y.tolist()) != {0, 1}:
        raise ValueError("Metrics require finite scores and both classes")
    pred = scores >= threshold
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(n=len(y), positives=int(y.sum()), threshold=threshold,
                MCC=float(matthews_corrcoef(y, pred)), F1=float(f1_score(y, pred, zero_division=0)),
                Accuracy=float((pred == y).mean()), Balanced_ACC=(recall + specificity) / 2,
                Precision=tp / max(tp + fp, 1), Recall=recall, Specificity=specificity,
                AUROC=float(roc_auc_score(y, scores)), AP=float(average_precision_score(y, scores)),
                TN=tn, FP=fp, FN=fn, TP=tp)


def evaluate(model, rows, features, mode, device, threshold, progress=0, label="val"):
    model.eval()
    predictions = []
    with torch.no_grad():
        for index, row in enumerate(rows, 1):
            outputs = [forward(model, batch_for(row, features, device, reverse), mode)
                       for reverse in (False, True)]
            probabilities = [float(x["p_triage"].item()) for x in outputs]
            record = {k: row[k] for k in ("pair_id", "protein_A", "protein_B", "label")}
            record.update(probability_AB=probabilities[0], probability_BA=probabilities[1],
                          probability=sum(probabilities) / 2,
                          mean_logit=sum(float(x["logit_triage"].item()) for x in outputs) / 2)
            for gate in ("g_res", "g_interface", "g_pair"):
                record[gate] = sum(float(x["fusion_weights"][gate].item()) for x in outputs) / 2
            predictions.append(record)
            if progress and (index % progress == 0 or index == len(rows)):
                print("[layer-%s] %s %d/%d" % (label, mode, index, len(rows)), flush=True)
    return metrics(predictions, threshold), predictions


def check_gradients(model, mode):
    groups = {"encoder": ("encA.", "encB.", "cross."),
              "L1": ("res_head_A.", "res_head_B.", "res_vec.", "res_logit."),
              "L2": ("l2_projA.", "l2_projB.", "l2_refine.", "interface_vec.", "interface_logit."),
              "L3": ("attn_pool.", "pair_vec.", "pair_logit."), "gate": ("gate.",)}
    active = LAYER_COMBINATIONS[mode]
    expected = ["encoder"] + ["L%d" % (i + 1) for i in active]
    if len(active) > 1:
        expected.append("gate")
    found = {}
    for group, prefixes in groups.items():
        found[group] = any(p.grad is not None and bool(torch.isfinite(p.grad).all())
                           and bool((p.grad != 0).any()) for name, p in model.named_parameters()
                           if name.startswith(prefixes))
        if found[group] != (group in expected):
            raise RuntimeError("Incorrect gradient connection: %s %s %s" % (mode, group, found))
    return found


def train_epoch(model, rows, features, mode, device, optimizer, cfg, epoch, seed):
    model.train()
    # All modes receive the same pair order for a given seed/epoch.
    order = np.random.RandomState(seed + 1009 * epoch).permutation(len(rows))
    accumulate = cfg["accumulate_pairs"]
    running = {}
    wiring = None
    for group_start in range(0, len(order), accumulate):
        group = order[group_start:group_start + accumulate]
        optimizer.zero_grad(set_to_none=True)
        for index in group:
            for reverse in (False, True):
                batch = batch_for(rows[int(index)], features, device, reverse)
                output = forward(model, batch, mode)
                loss, logs = compute_layer_pair_loss(output, batch, model.cfg, epoch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite loss: %s seed=%d ep=%d" % (mode, seed, epoch))
                (loss / (2 * len(group))).backward()
                for key, value in logs.items():
                    running[key] = running.get(key, 0.0) + value / 2
                del batch, output, loss
        if wiring is None:
            wiring = check_gradients(model, mode)
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("Nonfinite gradient norm; optimizer not stepped")
        optimizer.step()
        done = min(group_start + accumulate, len(rows))
        every = cfg["progress_every"]
        if done == len(rows) or (done // every != group_start // every):
            print("[layer-train] %s seed=%d ep=%d pairs=%d/%d loss=%.5f" %
                  (mode, seed, epoch, done, len(rows), running["loss"] / done), flush=True)
    return {k: v / len(rows) for k, v in running.items()}, wiring


def train_one(checkpoint, cfg, mode, seed, rows, features, out, device, shift):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").is_file():
        selected = read(out / "selection.json")
        if not (out / "best.pt").is_file():
            raise FileNotFoundError("Completed selection without best.pt: " + str(out))
        print("[layer-skip] already selected %s seed=%d" % (mode, seed), flush=True)
        return selected
    seed_all(seed)
    model = new_model(checkpoint, cfg, mode, device, shift)
    parameters = active_parameters(model, mode)
    save(out / "active_parameters.json", dict(trainable=sum(x["elements"] for x in parameters),
         parameters=parameters, active_layers=LAYER_COMBINATIONS[mode]))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history, best, best_epoch, stale, start = [], float("-inf"), None, 0, 1
    if (out / "last.pt").exists():
        last = load_torch(out / "last.pt")
        model.load_state_dict(last["model_state_dict"], strict=True)
        optimizer.load_state_dict(last["optimizer"])
        history, best, best_epoch, stale = last["history"], last["best"], last["best_epoch"], last["stale"]
        start = last["epoch"] + 1
        # If interrupted after best.pt but before last.pt was committed, restore
        # the best selected by the last complete epoch before continuing.
        save_torch(out / "best.pt", last["best_checkpoint"])
        restore_rng(last["rng"])
        del last
        print("[layer-resume] %s seed=%d next_epoch=%d" % (mode, seed, start), flush=True)
    else:
        baseline, _ = evaluate(model, rows["val"], features, mode, device, cfg["threshold"])
        save(out / "epoch0_validation.json", dict(metrics=baseline, eligible_for_selection=False))
        # Evaluation has no dropout; reset once so baseline work cannot alter training RNG.
        seed_all(seed)
    for epoch in range(start, cfg["epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        begin = time.time()
        stats, wiring = train_epoch(model, rows["train"], features, mode, device, optimizer, cfg, epoch, seed)
        validation, predictions = evaluate(model, rows["val"], features, mode, device, cfg["threshold"])
        improved = validation["MCC"] > best + cfg["min_delta"]
        if improved:
            best, best_epoch, stale = validation["MCC"], epoch, 0
            save_torch(out / "best.pt", dict(model_state_dict=model.state_dict(), config=asdict(model.cfg),
                       mode=mode, seed=seed, epoch=epoch, validation=validation))
            table(out / "best_val_predictions.tsv", predictions)
        else:
            stale += 1
        history.append(dict(epoch=epoch, train=stats, validation=validation, saved=improved,
                            seconds=time.time() - begin, gradient_connections=wiring))
        save_torch(out / "last.pt", dict(model_state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                   history=history, best=best, best_epoch=best_epoch, stale=stale, epoch=epoch,
                   rng=rng_state(), best_checkpoint=load_torch(out / "best.pt")))
        save(out / "history.json", history)
        print("[layer-result] %s seed=%d ep=%d val_MCC=%.5f F1=%.5f AUROC=%.5f AP=%.5f best_ep=%d saved=%s seconds=%.1f" %
              (mode, seed, epoch, validation["MCC"], validation["F1"], validation["AUROC"],
               validation["AP"], best_epoch, improved, history[-1]["seconds"]), flush=True)
    if best_epoch is None:
        raise RuntimeError("No completed epoch selected")
    # Rebuild sidecars from the committed checkpoint after a crash/restart too.
    best_ckpt = load_torch(out / "best.pt")
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    _, predictions = evaluate(model, rows["val"], features, mode, device, cfg["threshold"])
    table(out / "best_val_predictions.tsv", predictions)
    save(out / "history.json", history)
    selected = dict(mode=mode, seed=seed, best_epoch=best_epoch, validation=best_ckpt["validation"],
                    epochs_completed=len(history), early_stopped=stale >= cfg["patience"],
                    threshold=cfg["threshold"], test_predictions_used=False, status="COMPLETE")
    save(out / "selection.json", selected)
    del model, optimizer, best_ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return selected
