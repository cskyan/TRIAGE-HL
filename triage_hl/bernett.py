import json
import math
import torch
from torch.utils.data import Dataset
from .losses import compute_pair_loss
from .stages import binary_metrics


def metrics(y, p):
    values = binary_metrics(torch.as_tensor(p), torch.as_tensor(y))
    values["MCC"] = values["mcc"]
    return values

class PairDataset(Dataset):
    def __init__(self, rows, store):
        self.rows, self.store = rows, store

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a, b, y = self.rows[i]
        ra, rb = self.store.get(a), self.store.get(b)
        return dict(resA=ra, resB=rb, maskA=torch.ones(len(ra)), maskB=torch.ones(len(rb)), y_pair=torch.tensor(float(y)))


def epoch_pass(model, loader, optimizer, mc, device, epoch, api, progress, diagnostics):
    model.train(optimizer is not None)
    probs, targets, totals, n = [], [], {}, 0
    for step, batch in enumerate(loader, 1):
        batch = api.batch_to_device(batch, device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None):
            output = api.forward_batch(model, batch)
            loss, logs = compute_pair_loss(output, batch, mc, epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite pair loss')
            if optimizer is not None:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), mc.grad_clip, error_if_nonfinite=True)
                logs['gradient_norm'] = float(norm)
                optimizer.step()
        size = len(batch['y_pair'])
        n += size
        for key, value in logs.items():
            if not math.isfinite(value):
                raise FloatingPointError('Non-finite diagnostic: ' + key)
            totals[key] = totals.get(key, 0.) + value * size
        if optimizer is None:
            probs.extend(output['p_triage'].detach().float().cpu().tolist())
            targets.extend(batch['y_pair'].detach().cpu().tolist())
        if diagnostics:
            diagnostics.write(json.dumps(dict(epoch=epoch, step=step, **logs), allow_nan=False) + '\n')
        if step == 1 or step % progress == 0 or step == len(loader):
            print('[loss-%s] ep=%d step=%d/%d loss=%.6f' % ('train' if optimizer else 'val', epoch, step, len(loader), totals['loss']/n), flush=True)
    return {k: v / n for k, v in totals.items()}, metrics(targets, probs) if optimizer is None else None
