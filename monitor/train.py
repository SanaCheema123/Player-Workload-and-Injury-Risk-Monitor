"""Training with automatic resume.

Each model writes runs/<source>/<kind>/state.pt after every epoch. Running the same command again after a
shutdown continues from the last finished epoch; a finished model is skipped unless --fresh is given.
"""
import json
import math
import time

import numpy as np
import torch

from . import data, paths
from .features import Normaliser, build, time_split
from .model import average_precision, make, summary_inputs


def pick_device(want="auto", log=print):
    if want == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        log(f"GPU found: {name}. Training on CUDA")
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if want == "cuda":
        raise RuntimeError("CUDA was requested but PyTorch cannot see a GPU. Install the CUDA build of "
                           "PyTorch (see README) or run with --device cpu")
    log("WARNING: PyTorch cannot see a GPU, so training runs on the CPU. The models are small, so this "
        "takes a few minutes. Install the CUDA build of PyTorch to use the GPU")
    return torch.device("cpu")


def prepare(source):
    rows = data.read_table(source)
    if not rows:
        raise data.DataError(f"no data for '{source}' yet. Run the data step first")
    windows = build(data.player_series(rows))
    if windows is None:
        raise data.DataError("not enough history: each player needs at least 5 weeks of logs")
    train, val, test = time_split(windows["date"])
    norm = Normaliser().fit(windows["x"][train])
    windows["z"] = norm(windows["x"])
    return windows, (train, val, test), norm


def run_dir(source, kind):
    folder = paths.RUNS / source / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _inputs(kind, z):
    return z if kind == "transformer" else summary_inputs(z)


def predict(net, kind, z, device, batch=1024):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(z), batch):
            xb = torch.from_numpy(_inputs(kind, z[i: i + batch])).to(device)
            logits = net(xb)[0] if kind == "transformer" else net(xb)
            out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(source, kind="transformer", epochs=40, patience=8, device="auto", fresh=False, seed=0, log=print):
    folder = run_dir(source, kind)
    final, state_file = folder / "model.pt", folder / "state.pt"
    if final.exists() and not fresh:
        log(f"{kind}: already trained for {source} ({final}). Use --fresh to train again")
        return final
    if fresh:
        for f in (final, state_file):
            f.unlink(missing_ok=True)
    dev = pick_device(device, log)
    torch.manual_seed(seed)
    np.random.seed(seed)
    w, (tr, va, _), norm = prepare(source)
    features = w["z"].shape[-1]
    net = make(kind, features).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4 if kind == "transformer" else 3e-3,
                            weight_decay=0.05 if kind == "transformer" else 0.01)
    y_tr = w["risk"][tr]
    pos = max(1.0, y_tr.sum())
    pos_weight = torch.tensor(min(20.0, (len(y_tr) - pos) / pos), device=dev)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    start, best, best_epoch, history = 0, -1.0, -1, []
    if state_file.exists():
        saved = torch.load(state_file, map_location=dev, weights_only=False)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        start, best, best_epoch, history = saved["epoch"] + 1, saved["best"], saved["best_epoch"], saved["history"]
        log(f"{kind}: resuming from epoch {start} (best validation AP so far {best:.3f})")
    x_tr = torch.from_numpy(_inputs(kind, w["z"][tr]))
    r_tr = torch.from_numpy(w["risk"][tr].astype(np.float32))
    well = w["wellness"][tr]
    wl_tr = torch.from_numpy(np.nan_to_num(well).astype(np.float32))
    wl_mask = torch.from_numpy((~np.isnan(well)).astype(np.float32))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(start, epochs):
        if epoch - best_epoch > patience and best_epoch >= 0:
            log(f"{kind}: no improvement for {patience} epochs, stopping")
            break
        t0 = time.time()
        net.train()
        order = torch.randperm(len(x_tr))
        total = 0.0
        for i in range(0, len(order), 256):
            idx = order[i: i + 256]
            xb, rb = x_tr[idx].to(dev, non_blocking=True), r_tr[idx].to(dev)
            if kind == "transformer":                       # small noise on measured values only
                half = xb.shape[-1] // 2
                xb = torch.cat([xb[..., :half] + 0.1 * torch.randn_like(xb[..., :half]) * xb[..., half:],
                                xb[..., half:]], dim=-1)
            with torch.autocast(dev.type, enabled=use_amp):
                if kind == "transformer":
                    risk, wellness = net(xb)
                    m = wl_mask[idx].to(dev)
                    loss = bce(risk.float(), rb) + 0.3 * ((wellness.float() - wl_tr[idx].to(dev)) ** 2 * m).sum() / m.sum().clamp(min=1)
                else:
                    loss = bce(net(xb).float(), rb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
        ap = average_precision(w["risk"][va], predict(net, kind, w["z"][va], dev))
        ap = -1.0 if math.isnan(ap) else ap
        history.append({"epoch": epoch, "loss": total / len(order), "val_ap": ap, "seconds": round(time.time() - t0, 1)})
        if ap > best:
            best, best_epoch = ap, epoch
            torch.save({"net": net.state_dict()}, folder / "best.pt")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best": best,
                    "best_epoch": best_epoch, "history": history}, state_file.with_suffix(".tmp"))
        paths.replace(state_file.with_suffix(".tmp"), state_file)
        log(f"{kind} epoch {epoch + 1}/{epochs}  loss {history[-1]['loss']:.4f}  validation AP {ap:.3f}  "
            f"({history[-1]['seconds']}s)")
    best_net = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)["net"]
    torch.save({"net": best_net, "kind": kind, "features": features, "norm": norm.state(),
                "best_epoch": best_epoch, "val_ap": best}, final.with_suffix(".tmp"))
    paths.replace(final.with_suffix(".tmp"), final)
    (folder / "history.json").write_text(json.dumps(history, indent=1))
    log(f"{kind}: saved {final} (best epoch {best_epoch + 1}, validation AP {best:.3f})")
    return final


def load_model(source, kind="transformer"):
    final = paths.RUNS / source / kind / "model.pt"
    if not final.exists():
        return None
    saved = torch.load(final, map_location="cpu", weights_only=False)
    net = make(saved["kind"], saved["features"])
    net.load_state_dict(saved["net"])
    net.eval()
    return net, Normaliser.load(saved["norm"])
