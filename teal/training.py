"""Training loop: structured label masking, EMA of the weights, warm-up + cosine
schedule, gradient clipping, optional position noise and mixed precision.

After every epoch the averaged weights are evaluated in the three label modes
('full', 'sg', 'none') and the checkpoint with the lowest mean of the three is kept.
The per-epoch log line is the format parsed by ``paper/figures/parse_logs.py``.
"""
from __future__ import annotations

import copy
import math
import os
import time

import torch
import torch.nn.functional as F

from .checkpoint import save_checkpoint
from .constants import N_SG, N_WYCK, PAD_DIST
from .data import to_device
from .evaluation import evaluate

def make_scheduler(opt, total_steps, warmup):
    def f(s):
        cos = 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / max(total_steps, 1)))
        return min(1.0, (s + 1) / max(warmup, 1)) * (0.02 + 0.98 * cos)
    return torch.optim.lr_scheduler.LambdaLR(opt, f)

def hide_labels(batch, p_all, p_wyck=0.0):
    """A share p_all of the crystals loses all symmetry labels, a further share p_wyck only
    the Wyckoff letters (so one model answers 'full', 'sg' and 'none'). Crystals without
    computable labels are always masked."""
    B = batch['sg'].size(0)
    r = torch.rand(B, device=batch['sg'].device)
    drop_all = r < p_all
    drop_w = drop_all | (r < p_all + p_wyck)
    ok = batch.get('lab_ok')
    if ok is not None:
        drop_all = drop_all | ~ok
        drop_w = drop_w | ~ok
    return (batch['wyck'].masked_fill(drop_w.unsqueeze(1), N_WYCK), batch['sg'].masked_fill(drop_all, N_SG))

def jitter(vec, nbr, sigma):
    """Move every atom by Gaussian noise of width sigma (Angstrom) and update the
    neighbour vectors: r_j - r_i changes by delta_j - delta_i. The neighbour list is kept."""
    B, N, K, _ = vec.shape
    delta = torch.randn(B, N, 3, device=vec.device) * sigma
    flat = (nbr + torch.arange(B, device=nbr.device).view(B, 1, 1) * N).reshape(-1)
    dj = delta.reshape(B * N, 3)[flat].view(B, N, K, 3)
    real = (vec.norm(dim=-1, keepdim=True) < 0.5 * PAD_DIST).float()
    return vec + (dj - delta.unsqueeze(2)) * real

def train(net, tr_loader, va_loader, epochs, lr, device, ckpt, patience=0, ema_decay=0.999,
          warmup=300, grad_clip=1.0, weight_decay=1e-5, pos_noise=0.0, amp=False, resume=False):
    ema = copy.deepcopy(net)
    for p in ema.parameters():
        p.requires_grad_(False)
    decay, no_decay = [], []
    for name, p in net.named_parameters():                 # no weight decay on biases, norms, embeddings
        (no_decay if p.ndim < 2 or 'emb' in name else decay).append(p)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': weight_decay},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=lr)
    sched = make_scheduler(opt, epochs * len(tr_loader), warmup)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    best, bad, start, step = float('inf'), 0, 1, 0
    last = os.path.splitext(ckpt)[0] + '_last.pt'
    if resume and os.path.exists(last):
        st = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(st['net'])
        ema.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        best, bad, start, step = st['best'], st['bad'], st['epoch'] + 1, st['step']
        print(f"  resumed from {last}: epoch {st['epoch']} done, best score {best:.4f}")
    for ep in range(start, epochs + 1):
        net.train()
        run, n, t0 = 0.0, 0, time.time()
        for batch in tr_loader:
            b = to_device(batch, device)
            wyck, sg = hide_labels(b, net.cfg.label_drop, net.cfg.wyck_drop)
            vec = jitter(b['vec'], b['nbr'], pos_noise) if pos_noise > 0 else b['vec']
            with torch.autocast(device.type, enabled=amp):
                pred = net(b['types'], wyck, sg, b['nbr'], vec, b['lat'], b['mask'])
            loss = F.l1_loss(pred.float(), (b['y'] - net.y_mean) / net.y_std)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            d = min(ema_decay, (1.0 + step) / (10.0 + step))     # warm-up: the average follows early training
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1.0 - d)
            run += float(loss.detach()) * b['y'].numel()
            n += b['y'].numel()
        val, _, _ = evaluate(ema, va_loader, device, labels='full', amp=amp)
        val_sg, _, _ = evaluate(ema, va_loader, device, labels='sg', amp=amp)
        val_nl, _, _ = evaluate(ema, va_loader, device, labels='none', amp=amp)
        print(f"  ep {ep:4d}  train MAE {run / max(n, 1) * float(net.y_std):.4f}  "
              f"val MAE {val['mae']:.4f} (group only {val_sg['mae']:.4f}, none {val_nl['mae']:.4f})  "
              f"R2 {val['r2']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
        score = (val['mae'] + val_sg['mae'] + val_nl['mae']) / 3.0   # good in all three modes
        if score < best:
            best, bad = score, 0
            save_checkpoint(ckpt, ema)
        else:
            bad += 1
        torch.save({'net': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'best': best, 'bad': bad, 'epoch': ep, 'step': step},
                   last + '.tmp')
        os.replace(last + '.tmp', last)
        if patience and bad >= patience:
            print(f"  no improvement for {patience} epochs; stopping.")
            break
    return best


__all__ = ["make_scheduler", "hide_labels", "jitter", "train"]
