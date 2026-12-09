"""Training"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.loader import DataLoader

from .graph import load_dataset
from .model import AGNNostic

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "data": {"datasets": [], "class_names": None, "train_fraction": 0.8, "lmin": None, "lmax": None},
    "model": {"hidden_dim": 16, "heads": 4, "pooling": "global", "use_cl": "auto", "dropout": 0.5},
    "train": {"epochs": 20, "batch_size": 32, "lr": 5.0e-4, "weight_decay": 1.0e-5, "drop_last": True, "device": "auto"},
    "output": {"dir": "runs/exp", "save_every": 10},
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and fill in the defaults."""
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for key, val in user.items():
        if isinstance(val, dict) and isinstance(cfg.get(key), dict):
            unknown = set(val) - set(cfg[key])
            if unknown:
                raise ValueError(f"Unknown option(s) in '{key}': {sorted(unknown)}")
            cfg[key].update(val)
        else:
            cfg[key] = val
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_and_split(cfg: dict[str, Any]):
    """Load one dataset per class (label = position in the list), shuffle and split."""
    paths = cfg["data"]["datasets"]
    if len(paths) < 2:
        raise ValueError("data.datasets needs at least two files (one per class)")
    graphs, metas = [], []
    for label, p in enumerate(paths):
        data, meta = load_dataset(p)
        if not data:
            raise ValueError(f"{p} contains no graphs")
        metas.append(meta)
        for d in data:
            d.y = torch.tensor([label], dtype=torch.long)
        graphs.extend(data)
    for key in ("lmin", "lmax"):
        vals = {m.get(key) for m in metas if m.get(key) is not None}
        if len(vals) > 1:
            raise ValueError(f"The datasets were built with different {key}: {sorted(vals)}. Rebuild them with the same {key}.")
    dims = {(g.x.shape[1], g.edge_attr.shape[1]) for g in (graphs[0], graphs[-1])} | {
        (d.x.shape[1], d.edge_attr.shape[1]) for d in graphs[:: max(1, len(graphs) // 50)]}
    if len(dims) > 1:
        raise ValueError(f"The datasets have different feature dimensions {sorted(dims)} "
                         "(did you mix graphs with and without the C_l feature?)")
    meta0 = metas[0]
    rng = random.Random(cfg["seed"])
    rng.shuffle(graphs)
    split = int(cfg["data"]["train_fraction"] * len(graphs))
    return graphs[:split], graphs[split:], meta0


@torch.no_grad()
def predict(model, loader, device):
    """Class probabilities and labels for a loader."""
    model.eval()
    probs, labels = [], []
    for data in loader:
        data = data.to(device)
        probs.append(F.softmax(model(data), dim=1).cpu())
        labels.append(data.y.cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def confusion(probs: np.ndarray, labels: np.ndarray, n_classes: int):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, probs.argmax(1)):
        cm[t, p] += 1
    return cm, cm / np.maximum(cm.sum(1, keepdims=True), 1)


def _save_epoch_outputs(out: Path, epoch: int, probs, labels, class_names):
    n_classes = probs.shape[1]
    cm, cm_norm = confusion(probs, labels, n_classes)
    np.savetxt(out / f"cm_epoch_{epoch:03d}.txt", cm_norm, fmt="%.4f", header="rows: true class, columns: predicted")
    with open(out / f"probs_epoch_{epoch:03d}.txt", "w") as f:
        f.write("# " + "\t".join(f"P({c})" for c in class_names) + "\ttrue_label\n")
        for p, y in zip(probs, labels):
            f.write("\t".join(f"{v:.6f}" for v in p) + f"\t{int(y)}\n")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm_norm, vmin=0, vmax=1, cmap="Blues")
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center")
    ax.set_xticks(range(n_classes), class_names, rotation=30)
    ax.set_yticks(range(n_classes), class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Epoch {epoch}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / f"cm_epoch_{epoch:03d}.png", dpi=150)
    plt.close(fig)
    if n_classes == 2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for c in range(2):
            ax.hist(probs[labels == c, 1], bins=50, alpha=0.6, label=class_names[c])
        ax.axvline(0.5, color="k", ls="--", lw=1)
        ax.set_xlabel(f"P({class_names[1]})")
        ax.set_ylabel("Counts")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"hist_epoch_{epoch:03d}.pdf")
        plt.close(fig)


def fit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train and evaluate. Returns the per-epoch history and writes everything to ``output.dir``."""
    set_seed(cfg["seed"])
    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)

    train_g, test_g, meta = load_and_split(cfg)
    n_classes = len(cfg["data"]["datasets"])
    class_names = cfg["data"]["class_names"] or [f"class{i}" for i in range(n_classes)]
    lmin = cfg["data"]["lmin"] if cfg["data"]["lmin"] is not None else meta.get("lmin", 2)
    lmax = cfg["data"]["lmax"] if cfg["data"]["lmax"] is not None else meta.get("lmax")
    if lmax is None:
        raise ValueError("lmax is not stored in the dataset; set data.lmax in the config")
    lmin, lmax = int(lmin), int(lmax)
    n_node = train_g[0].x.shape[1]
    use_cl = cfg["model"]["use_cl"]
    use_cl = (n_node >= 2) if use_cl == "auto" else bool(use_cl)

    tcfg = cfg["train"]
    device = torch.device("cuda" if (tcfg["device"] == "auto" and torch.cuda.is_available()) else ("cpu" if tcfg["device"] == "auto" else tcfg["device"]))
    model = AGNNostic(
        num_edge_features=train_g[0].edge_attr.shape[1],
        hidden_dim=cfg["model"]["hidden_dim"],
        heads=cfg["model"]["heads"],
        num_classes=n_classes,
        lmin=lmin,
        lmax=lmax,
        use_cl=use_cl,
        pooling=cfg["model"]["pooling"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    loader_kw = dict(batch_size=tcfg["batch_size"])
    train_loader = DataLoader(train_g, shuffle=True, drop_last=tcfg["drop_last"], **loader_kw)
    train_eval = DataLoader(train_g, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_g, shuffle=False, **loader_kw)

    print(f"graphs: {len(train_g)} train / {len(test_g)} test | lmin={lmin} lmax={lmax} | "
          f"node features={n_node} (use_cl={use_cl}) | pooling={cfg['model']['pooling']} | device={device}")
    with open(out / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    history = []
    with open(out / "accuracies.tsv", "w") as f:
        f.write("epoch\tloss\ttrain_acc\ttest_acc\n")
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        total = 0.0
        for data in train_loader:
            data = data.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(data), data.y)
            loss.backward()
            opt.step()
            total += loss.item()
        loss = total / len(train_loader)
        p_tr, y_tr = predict(model, train_eval, device)
        p_te, y_te = predict(model, test_loader, device)
        tr_acc = float((p_tr.argmax(1) == y_tr).mean())
        te_acc = float((p_te.argmax(1) == y_te).mean())
        history.append((epoch, loss, tr_acc, te_acc))
        print(f"epoch {epoch:03d} | loss {loss:.4f} | train acc {tr_acc:.4f} | test acc {te_acc:.4f}")
        with open(out / "accuracies.tsv", "a") as f:
            f.write(f"{epoch}\t{loss:.6f}\t{tr_acc:.6f}\t{te_acc:.6f}\n")
        every = cfg["output"]["save_every"]
        if epoch == tcfg["epochs"] or (every and epoch % every == 0):
            _save_epoch_outputs(out, epoch, p_te, y_te, class_names)

    torch.save({"state_dict": model.state_dict(), "config": cfg, "lmin": lmin, "lmax": lmax, "use_cl": use_cl}, out / "model.pt")
    return {"history": history, "output_dir": str(out)}
