"""Step-based training of the Neural SPDE generator (nspdes.py) on a loss of losses.py,
with weight averaging and checkpointing; loading and sampling helpers for the
gl-<loss>.ipynb notebooks. Evaluation and plots are in eval.py.
"""

import sys
import math
import time
import logging
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from nspdes import build_generator
from losses import build_kernel, score_loss

log = logging.getLogger(__name__)


def setup_logging(level=logging.INFO):
    """Log to sys.__stderr__ (notebook + nbconvert terminal).

    Args:
        level: logging level
    """
    handler = logging.StreamHandler(sys.__stderr__)
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
    log.handlers[:] = [handler]
    log.setLevel(level)
    log.propagate = False


def infinite_loader(loader):
    """Args:
        loader: DataLoader
    Returns:
        generator of real: (b, L, D), repeating epochs
    """
    while True:
        yield from loader


def build_averaged(generator, cfg: dict) -> AveragedModel:
    """Args:
        generator
        cfg: ema_decay (None -> SWA)
    Returns:
        AveragedModel
    """
    decay = cfg.get("ema_decay")
    if decay is None:
        return AveragedModel(generator)
    return AveragedModel(generator, multi_avg_fn=get_ema_multi_avg_fn(decay))


def build_scheduler(opt, cfg: dict):
    """Linear warmup, then constant or cosine to lr_min.

    Args:
        opt: optimizer
        cfg: lr, lr_min, lr_schedule, warmup_steps, steps
    Returns:
        LambdaLR
    """
    warmup   = cfg.get("warmup_steps", 0)
    schedule = cfg.get("lr_schedule", "constant")
    if schedule not in ("constant", "cosine"):
        raise ValueError(f'lr_schedule must be "constant" or "cosine", got {schedule!r}')
    floor = cfg.get("lr_min", 0.0) / cfg["lr"]

    def factor(step):
        """Args:
            step: int
        Returns:
            lr multiplier
        """
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        progress = (step - warmup) / max(1, cfg["steps"] - warmup)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train(cfg: dict, train_loader, test_loader=None):
    """Step-based training, gradient accumulation, weight averaging, checkpoints.

    Args:
        cfg: mode ("train" | "resume"), ckpt_dir, steps, lr, accum_steps, swa_step_start, log_every, save_every, ...
        train_loader: real (b, L, D)
        test_loader: real (b, L, D) | None
    Returns:
        generator, averaged generator, loss_history: [float], test_loss_history: [(step, float)]
    """
    if cfg["mode"] not in ("train", "resume"):
        raise ValueError(f'train() requires cfg["mode"] in ("train", "resume"), got {cfg["mode"]!r}')

    device   = cfg["device"]
    ckpt_dir = Path(cfg["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))

    generator = build_generator(cfg).to(device)
    if cfg["mode"] == "train" and cfg.get("init_from"):
        generator.load_state_dict(torch.load(cfg["init_from"], map_location=device)["generator"])
        log.info(f"Initialised generator from {cfg['init_from']}")
    averaged  = build_averaged(generator, cfg)
    kernel    = build_kernel(cfg)
    ts        = train_loader.dataset.ts.to(device)

    log.info(f"Parameters : {sum(p.numel() for p in generator.parameters()) / 1e3:.1f} K")

    opt = getattr(torch.optim, cfg["optimizer"])(generator.parameters(), lr=cfg["lr"],
                                                 weight_decay=cfg["weight_decay"])
    sched = build_scheduler(opt, cfg)

    start_step = 0
    loss_history, test_loss_history = [], []

    if cfg["mode"] == "resume":
        latest = sorted(ckpt_dir.glob("ckpt*.pt"))
        if not latest:
            raise FileNotFoundError(f'mode="resume" but no checkpoints found in {ckpt_dir}')
        state = torch.load(latest[-1], map_location=device)
        generator.load_state_dict(state["generator"])
        averaged.load_state_dict(state["averaged"])
        opt.load_state_dict(state["opt"])
        if "sched" in state:
            sched.load_state_dict(state["sched"])
        start_step        = state["step"] + 1
        loss_history      = state.get("loss_history", [])
        test_loss_history = state.get("test_loss_history", [])
        log.info(f"Resumed from {latest[-1]}  (step {start_step})")

    accum   = cfg.get("accum_steps", 1)
    batches = infinite_loader(train_loader)
    t_start = time.time()
    for step in range(start_step, cfg["steps"]):
        generator.train()
        loss = 0.0
        for _ in range(accum):
            real  = next(batches).to(device)
            micro = score_loss(generator, kernel, ts, real, cfg) / accum
            micro.backward()
            loss += micro.detach()
        grad_norm = nn.utils.clip_grad_norm_(generator.parameters(), cfg.get("grad_clip", float("inf")))
        if torch.isfinite(grad_norm):
            opt.step()
        else:
            log.warning(f"[skip] non-finite grad norm at step {step + 1}")
        opt.zero_grad()
        sched.step()

        if step >= cfg["swa_step_start"]:
            averaged.update_parameters(generator)

        loss_history.append(loss.item())
        if wandb.run is not None:
            wandb.log({"train_loss": loss.item(), "grad_norm": grad_norm.item(),
                       "lr": sched.get_last_lr()[0]}, step=step + 1)

        if (step + 1) % cfg["log_every"] == 0:
            window = loss_history[-cfg["log_every"]:]
            epoch   = (step + 1) * accum / len(train_loader)
            elapsed = time.time() - t_start
            eta     = elapsed / (step + 1 - start_step) * (cfg["steps"] - step - 1)
            msg = (f"Step {step + 1:5d}/{cfg['steps']}  epoch {epoch:5.2f}  "
                   f"elapsed {datetime.timedelta(seconds=round(elapsed))}  ETA {datetime.timedelta(seconds=round(eta))}  |  "
                   f"loss={np.mean(window):.5f}  grad_norm={grad_norm.item():.3f}")
            if test_loader is not None:
                eval_gen = averaged.module if step >= cfg["swa_step_start"] else generator
                test_loss = evaluate(eval_gen, kernel, ts, test_loader, cfg, max_batches=4 * accum)
                test_loss_history.append((step + 1, test_loss))
                msg += f"  test_loss={test_loss:.5f}"
                if wandb.run is not None:
                    wandb.log({"test_loss": test_loss}, step=step + 1)
            log.info(msg)

        if (step + 1) % cfg["save_every"] == 0 or step + 1 == cfg["steps"]:
            if not math.isfinite(loss.item()):
                log.warning(f"step {step + 1}: non-finite loss, skipping checkpoint save")
                continue
            ckpt_path = ckpt_dir / f"ckpt{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')}_step{step + 1:06d}.pt"
            torch.save({
                "step":              step,
                "generator":         generator.state_dict(),
                "averaged":          averaged.state_dict(),
                "opt":               opt.state_dict(),
                "sched":             sched.state_dict(),
                "loss_history":      loss_history,
                "test_loss_history": test_loss_history,
                "cfg":               cfg,
            }, ckpt_path)
            log.info(f"saved {ckpt_path}")

    return generator, averaged.module, loss_history, test_loss_history


@torch.no_grad()
def evaluate(generator, kernel, ts, loader, cfg, max_batches: int = 4) -> float:
    """Args:
        generator, kernel
        ts: (L,)
        loader: real (b, L, D)
        cfg: loss keys, device
        max_batches: int
    Returns:
        mean loss: float
    """
    generator.sampling_mode()
    losses = []
    for b, real in enumerate(loader):
        if b >= max_batches:
            break
        losses.append(score_loss(generator, kernel, ts, real.to(cfg["device"]), cfg).item())
    return float(np.mean(losses))


def load_checkpoint(cfg: dict, averaged: bool = True):
    """Latest checkpoint in cfg["ckpt_dir"].

    Args:
        cfg: ckpt_dir, device
        averaged: SWA/EMA weights once started
    Returns:
        generator, loaded_cfg, loss_history, test_loss_history
    """
    device = cfg["device"]
    ckpts  = sorted(Path(cfg["ckpt_dir"]).glob("ckpt*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {cfg['ckpt_dir']}")
    state      = torch.load(ckpts[-1], map_location=device)
    loaded_cfg = state["cfg"]
    if "m_per_u0" in loaded_cfg:   # old checkpoints
        loaded_cfg["m_per_real"] = loaded_cfg.pop("m_per_u0")
    log.info(f"Loading {ckpts[-1]}  (step {state['step'] + 1})")

    generator = build_generator(loaded_cfg).to(device)
    if averaged and state["step"] >= loaded_cfg["swa_step_start"]:
        swa = build_averaged(generator, loaded_cfg)
        swa.load_state_dict(state["averaged"])
        generator = swa.module
    else:
        generator.load_state_dict(state["generator"])
    generator.sampling_mode()
    return generator, loaded_cfg, state.get("loss_history", []), state.get("test_loss_history", [])


@torch.no_grad()
def generate(generator, u0: torch.Tensor, ts: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    """Args:
        generator
        u0: (n, dim_x)
        ts: (dim_t,)
        batch_size: int
    Returns:
        fake: (n, dim_t, dim_x), CPU
    """
    generator.sampling_mode()
    device = ts.device
    fake   = None
    for i, u in zip(range(0, len(u0), batch_size), u0.split(batch_size)):
        f = generator(u.to(device), ts).cpu()
        if fake is None:   # filled in place: no list + cat copy of the whole set
            fake = torch.empty(len(u0), *f.shape[1:], dtype=f.dtype)
        fake[i:i + len(f)] = f
    return fake
