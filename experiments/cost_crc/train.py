"""Independent base learners on the same deduplicated splits as the archived ResNets."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

OUT = Path("results/cost_crc")
SEEDS = (42, 52, 62, 72, 82)
PARTS = ("train", "val", "cal", "test")


def unique_ids(x, y):
    first = {}
    for i, image in enumerate(x):
        j = first.setdefault(hashlib.sha256(image).digest(), i)
        if i != j and (not np.array_equal(image, x[j]) or not np.array_equal(y[i], y[j])):
            raise ValueError("Inconsistent duplicates")
    return np.array(list(first.values()))


def trees(x, y, ids, seed):
    pooled = x.reshape(-1, 13, 4, 13, 4).mean((2, 4)).reshape(len(x), -1)
    model = ExtraTreesClassifier(n_estimators=128, random_state=seed, n_jobs=4)
    model.fit(pooled[ids["train"]], y[ids["train"]])
    return {k + "_scores": np.stack([p[:, 1] for p in model.predict_proba(pooled[ids[k]])], axis=1)
            for k in PARTS[1:]}


def cnn(x, y, ids, seed):
    import torch
    from wafer.model import SimpleWaferCNN
    from wafer.train import set_seed

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = torch.as_tensor(x[:, None], dtype=torch.float32, device=device) / float(x.max())
    truth = torch.as_tensor(y, dtype=torch.float32, device=device)
    model = SimpleWaferCNN().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=3)
    train = torch.as_tensor(ids["train"], device=device)

    @torch.no_grad()
    def scores(k):
        model.eval()
        return torch.cat([model(images[i]).sigmoid() for i in np.array_split(ids[k], 24)]).cpu().numpy()

    ckpt = Path(f"checkpoints/cost_crc/cnn_{seed}.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, 21):
        model.train()
        for idx in train[torch.randperm(len(train), device=device)].split(256):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images[idx]), truth[idx])
            loss.backward()
            opt.step()
        f1 = f1_score(y[ids["val"]], scores("val") > .5, average="macro", zero_division=0)
        if not history or f1 > max(history):
            torch.save(dict(state=model.state_dict(), seed=int(seed), epoch=epoch), ckpt)
        history.append(f1)
        schedule.step(f1)
        if epoch % 5 == 0:
            print("CNN", seed, epoch, round(f1, 5), flush=True)
    best = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best["state"])
    return dict(epoch=best["epoch"], val_f1=history, **{k + "_scores": scores(k) for k in PARTS[1:]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["cnn", "trees"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    x, y = np.load("data/wafermap_data.npz").values()
    unique = unique_ids(x, y)
    folder = OUT / args.model
    folder.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        with np.load(f"results/review/batch64/scores_{seed}.npz") as ref:
            ids = {k: ref[k] for k in PARTS}
            np.testing.assert_array_equal(np.sort(np.concatenate(list(ids.values()))), unique)
            for k in PARTS[1:]:
                np.testing.assert_array_equal(ref[k + "_labels"], y[ids[k]])
        scores = (cnn if args.model == "cnn" else trees)(x, y, ids, seed)
        labels = {k + "_labels": y[ids[k]] for k in PARTS[1:]}
        np.savez_compressed(folder / f"scores_{seed}.npz", seed=seed, **ids, **scores, **labels)
        print("Saved", args.model, seed, flush=True)
