"""Exploratory architecture comparison on the already-public pilot, never final test.

Run: python -m research.joint_encoder.structure_study --out artifacts/structure
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from equip_triage.joint import JointEncoder, batch, prepare
from equip_triage.joint.sources import VERSION
from .data import generate, manifest
from .metrics import breakdown
from .run import loss_for, outputs, targets


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/structure"))
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 73])
    p.add_argument("--epochs", type=int, nargs="+", default=[2, 12])
    p.add_argument("--arms", nargs="+", default=["joint", "parallel", "interaction", "gated_interaction"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if any(e < 1 for e in args.epochs):
        p.error("Epochs must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    train, dev = [list(generate(s)) for s in ("pilot_train", "pilot")]
    snaps, held = [[prepare(r.packet) for r in rows] for rows in (train, dev)]
    # Freeze minibatches before fitting; no final-set generation or calibration.
    device = torch.device(args.device)
    results = {
        "kind": "exploratory_public_pilot", "threshold": 0.5,
        "torch": str(torch.__version__), "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "batch_size": 16, "lr": 0.002,
        "manifests": {s: manifest(s) for s in ("pilot_train", "pilot")},
        "sources": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in
                    (Path(__file__), Path("equip_triage/joint/model.py"))},
        "runs": [],
    }
    for seed in args.seeds:
        torch.manual_seed(seed)
        reference = JointEncoder("joint").state_dict()
        for arm in args.arms:
            torch.manual_seed(seed)
            model = JointEncoder(arm).to(device)
            own = model.state_dict()
            shared = {k: v for k, v in reference.items() if k in own and own[k].shape == v.shape}
            model.load_state_dict(shared, strict=False)
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            history, steps = [], 0
            start = time.perf_counter()
            for epoch in range(1, max(args.epochs) + 1):
                model.train()
                indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + 1009 * (epoch - 1)))
                total = 0.0
                for ii in indices.split(16):
                    part = ii.tolist()
                    ss, rr = [snaps[i] for i in part], [train[i] for i in part]
                    opt.zero_grad(set_to_none=True)
                    out = model(batch(ss).to(device))
                    loss = loss_for(out, targets(rr, ss, device), arm)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                    loss.backward()
                    opt.step()
                    total += float(loss.detach()) * len(part)
                    steps += 1
                history.append(total / len(train))
                if epoch in args.epochs:
                    pred = outputs(model, held, device, size=16)
                    metrics = breakdown(dev, held, pred, 0.5)
                    run = dict(arm=arm, seed=seed, epoch=epoch, steps=steps,
                               parameters=sum(v.numel() for v in model.parameters()),
                               loss_history=history.copy(), seconds=time.perf_counter()-start,
                               metrics=metrics)
                    results["runs"].append(run)
                    checkpoint = args.out / f"{arm}-{seed}-e{epoch}.pt"
                    torch.save(dict(format=VERSION, config=dict(mode=arm, width=32, backbone="bytes"),
                                    model=model.state_dict(), threshold=0.5, public_revision=None), checkpoint)
                    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
                    print(json.dumps({"arm":arm,"seed":seed,"epoch":epoch,
                          **{l:{k:metrics[f"language/{l}"][k] for k in
                             ("macro_f1","state_macro_f1","false_releases","source_hits")}
                             for l in ("en","ko")}}), flush=True)


if __name__ == "__main__":
    main()
