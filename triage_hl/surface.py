import gc
import json
import os
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from .io import read, save, table, save_torch, load_torch, seed_all, checkpoint_config
from .dualsurface import DualSurfaceDataset
from .model import TRIAGEConfig, TriageHL
from .losses import compute_dualsurface_loss

def average_precision(labels, scores):
    """Non-interpolated AP, grouping ties; undefined with no positive labels."""
    y, p = np.asarray(labels), np.asarray(scores)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError('Invalid AP vectors')
    if not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Nonfinite scores or nonbinary labels')
    if not y.sum():
        return None
    order = np.argsort(-p, kind='mergesort')
    y, p = y[order], p[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    positives = np.cumsum(y)[ends]
    return float(np.sum(np.diff(np.r_[0, positives]) * positives / (ends + 1)) / y.sum())


def model_config(base, policy, mode):
    if mode not in ('full', 'rna_only'):
        raise ValueError(mode)
    cfg = TRIAGEConfig(**checkpoint_config(base['config']))
    # Keep architecture/initialization intact; change the declared training settings only.
    for key in ('lr', 'weight_decay', 'batch_size', 'num_workers', 'grad_clip'):
        setattr(cfg, key, policy[key])
    cfg.dualsurface_max_len = policy['max_length']
    cfg.dualsurface_pos_weight_cap = policy['pos_weight_cap']
    cfg.epochs_dualsurface_pretrain = policy['epochs']
    cfg.patience_dualsurface_pretrain = policy['patience']
    cfg.w_dualsurface_rna = 1.0
    cfg.w_dualsurface_interface_anchor = 1.0 if mode == 'full' else 0.0
    cfg.w_dualsurface_interface_partner = 1.0 if mode == 'full' else 0.0
    if getattr(cfg, 'layer_combination', 'full') != 'full':
        raise ValueError('Initialization must use the complete architecture')
    return cfg


def dataset(policy, cfg, fold, split):
    return DualSurfaceDataset(policy['dataset_root'], policy['esm_dir'], cfg.d_res_in,
                              fold, split, max_len=policy['max_length'], mode='full',
                              strict_features=True, require_train_ready=True)


def immutable_json(path, obj):
    # JSON-normalize tuples etc. before comparison.
    obj = json.loads(json.dumps(obj, allow_nan=False))
    if Path(path).exists():
        if read(path) != obj:
            raise RuntimeError('Existing run has a different protocol/input record: %s' % path)
    else:
        save(path, obj)


def evaluation_input(batch):
    # Omit coordinates during residue-level evaluation.
    return dict(resA=batch['resA'], maskA=batch['maskA'],
                resB=batch['resB'], maskB=batch['maskB'])


def evaluate(model, ds, device, api, label, progress_every, output=None):
    model.eval()
    groups, event_records, event_arrays = {}, [], []
    interface_aps = []
    with torch.no_grad():
        for index in range(len(ds)):
            item = ds[index]
            batch = api.batch_to_device(api.collate_pad([item]), device)
            for key in ('resA', 'resB'):
                batch[key][..., 1280:] = 0
            out = model(**evaluation_input(batch))
            pred = out['p_res_A'][0].detach().cpu().numpy()
            y = item['y_rna_A'].numpy()
            mask = item['y_dualsurface_A_mask'].numpy() > .5
            if not mask.any() or not np.isfinite(pred).all():
                raise ValueError('Invalid RNA evaluation: %s' % item['pair_id'])
            anchor, partner = ds.rows[index]
            key, component = anchor['sample_id'], anchor['component_id']
            if key not in groups:
                groups[key] = [y[mask].copy(), pred[mask].astype(np.float64), 1,
                               component, np.flatnonzero(mask)]
            else:
                g = groups[key]
                if not np.array_equal(g[0], y[mask]) or not np.array_equal(g[4], np.flatnonzero(mask)) or g[3] != component:
                    raise ValueError('Repeated anchor label/mask/component changed')
                g[1] += pred[mask]
                g[2] += 1
            if output is not None:
                endpoint_a, endpoint_b = model.project_interface_to_residue(out["S_interface"], batch["maskA"], batch["maskB"])
                valid_b = item["maskB"].numpy() > .5
                interface_labels = np.r_[item["y_interface_A"].numpy()[mask], item["y_interface_B"].numpy()[valid_b]]
                interface_scores = np.r_[endpoint_a[0].cpu().numpy()[mask], endpoint_b[0].cpu().numpy()[valid_b]]
                event_ap = average_precision(interface_labels, interface_scores)
                if event_ap is not None:
                    interface_aps.append(event_ap)
                event_records.append(dict(interface_ap=event_ap, event=partner['pair_sample_id'], anchor=key, component=component, length=len(y)))
                event_arrays.append((y.copy(), mask.copy(), pred.copy()))
            if (index + 1) % progress_every == 0 or index + 1 == len(ds):
                print('[rna-matched-%s] %d/%d' % (label, index + 1, len(ds)), flush=True)
    rows = []
    for anchor, (y, total, n, component, positions) in sorted(groups.items()):
        rows.append(dict(anchor=anchor, component=component, events=n, residues=len(y),
                         positives=int(y.sum()), ap=average_precision(y, total / n)))
    aps = [r['ap'] for r in rows if r['ap'] is not None]
    if not aps:
        raise ValueError('No positive RNA anchors for AP selection')
    result = dict(anchor_macro_ap=float(np.mean(aps)), anchors=len(rows),
                  positive_anchors=len(aps), components=len({r['component'] for r in rows}),
                  events=len(ds), geometry='no_coords', evaluation_batch_size=1)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        result["interface_event_macro_ap"] = float(np.mean(interface_aps)) if interface_aps else None
        result["interface_events_with_positives"] = len(interface_aps)
        save(output / 'events.json', event_records)
        save(output / 'anchors.json', rows)
        table(output / 'anchors.tsv', rows)
        tmp = output / 'predictions.npz.part'
        with tmp.open('wb') as handle:
            np.savez_compressed(handle,
                offsets=np.r_[0, np.cumsum([len(a[0]) for a in event_arrays])],
                labels=np.concatenate([a[0] for a in event_arrays]),
                masks=np.concatenate([a[1] for a in event_arrays]),
                probabilities=np.concatenate([a[2] for a in event_arrays]))
        os.replace(str(tmp), str(output / 'predictions.npz'))
        # Completion marker written only after prediction artifacts.
        save(output / 'metrics.json', result)
    return result


def fit_one(policy, base, fold, seed, mode, out, device, api):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'selection.json').exists():
        if not (out / 'best.pt').is_file():
            raise FileNotFoundError(out / 'best.pt')
        print('[rna-matched] fold=%d %s selection already complete' % (fold, mode), flush=True)
        return
    seed_all(seed)
    cfg = model_config(base, policy, mode)
    cfg.dualsurface_fold = fold
    immutable_json(out / 'config.json', asdict(cfg))
    model = TriageHL(cfg)
    model.load_state_dict(base['model_state_dict'], strict=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=policy['lr'], weight_decay=policy['weight_decay'])
    scheduler = api.make_scheduler(opt, 'dualsurface_pretrain', policy['epochs'], cfg)
    train_ds, val_ds = dataset(policy, cfg, fold, 'train'), dataset(policy, cfg, fold, 'val')
    best, best_epoch, bad, start, history = None, None, 0, 1, []
    last = out / 'last.pt'
    if last.exists():
        ck = load_torch(last)
        model.load_state_dict(ck['model_state_dict'], strict=True)
        opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        best, best_epoch, bad = ck['best_ap'], ck['best_epoch'], ck['bad_epochs']
        start, history = ck['epoch'] + 1, ck['history']
        del ck
        print('[rna-matched-resume] fold=%d %s next_epoch=%d' % (fold, mode, start), flush=True)
    print('[rna-matched-start] fold=%d seed=%d mode=%s train=%d val=%d loss_weights=(1,%g,%g)' %
          (fold, seed, mode, len(train_ds), len(val_ds), cfg.w_dualsurface_interface_anchor,
           cfg.w_dualsurface_interface_partner), flush=True)
    for epoch in range(start, policy['epochs'] + 1):
        if bad >= policy['patience']:
            break
        # Independent epoch stream makes replay of an interrupted epoch reproducible.
        # Both arms see identical orders and dropout RNG seeds for each fold/epoch.
        epoch_seed = seed + fold * 10000 + epoch
        seed_all(epoch_seed)
        generator = torch.Generator().manual_seed(epoch_seed)
        loader = DataLoader(train_ds, batch_size=policy['batch_size'], shuffle=True,
                            num_workers=0, collate_fn=api.collate_pad, generator=generator)
        model.train()
        total, n_batches = 0.0, 0
        for step, batch in enumerate(loader, 1):
            batch = api.batch_to_device(batch, device)
            for key in ('resA', 'resB'):
                if not torch.isfinite(batch[key]).all():
                    raise FloatingPointError('Nonfinite feature: %s' % batch.get('pair_id'))
                batch[key][..., 1280:] = 0
            opt.zero_grad(set_to_none=True)
            prediction = api.forward_batch(model, batch)
            loss, _ = compute_dualsurface_loss(prediction, batch, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss fold=%d %s ep=%d step=%d' % (fold, mode, epoch, step))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), policy['grad_clip'], error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach().cpu())
            n_batches += 1
            del prediction, loss, batch
            if step % policy['progress_every'] == 0 or step == len(loader):
                print('[rna-matched-train] fold=%d %s seed=%d ep=%d step=%d/%d loss=%.6f' %
                      (fold, mode, seed, epoch, step, len(loader), total / n_batches), flush=True)
        validation = evaluate(model, val_ds, device, api, 'val', policy['progress_every'])
        ap = validation['anchor_macro_ap']
        improved = best is None or ap > best + policy['min_delta']
        if improved:
            best, best_epoch, bad = ap, epoch, 0
            save_torch(out / 'best.pt', dict(model_state_dict=model.state_dict(), config=asdict(cfg),
                stage='dualsurface_rna_matched', epoch=epoch, best_metric=ap, fold=fold, seed=seed, mode=mode))
        else:
            bad += 1
        history.append(dict(epoch=epoch, train_loss=total / n_batches, validation=validation,
                            lr=opt.param_groups[0]['lr'], saved=improved))
        scheduler.step()
        save_torch(last, dict(model_state_dict=model.state_dict(), config=asdict(cfg),
            optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch,
            best_ap=best, best_epoch=best_epoch, bad_epochs=bad, history=history,
            rng_policy='Deterministic independent per-epoch seed; restart repeats only unfinished epoch.'))
        save(out / 'history.json', history)
        print('[rna-matched-val] fold=%d %s seed=%d ep=%d RNA_AP=%.6f best=%.6f@%d saved=%s patience=%d/%d' %
              (fold, mode, seed, epoch, ap, best, best_epoch, improved, bad, policy['patience']), flush=True)
    if best_epoch is None:
        raise RuntimeError('No model selected')
    save(out / 'history.json', history)
    save(out / 'selection.json', dict(status='COMPLETE', fold=fold, seed=seed, mode=mode,
        best_epoch=best_epoch, best_validation_anchor_ap=best, epochs_completed=len(history),
        stop='patience' if bad >= policy['patience'] else 'max_epochs', test_used=False,
        checkpoint='best.pt'))
    del model, opt, scheduler, train_ds, val_ds
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
