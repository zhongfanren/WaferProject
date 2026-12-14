"""Train independent ResNet18 models and save held-out scores for the revision."""
import argparse
from pathlib import Path
import hashlib
import time
import numpy as np
import torch
import timm
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from wafer.train import set_seed
from wafer.model import ResNet18Wafer

OUT = Path('results/review')
SEEDS = [42, 52, 62, 72, 82]


def split(ids, seed):
    train, pool = train_test_split(ids, test_size=.30, random_state=seed)
    held, test = train_test_split(pool, test_size=.50, random_state=seed)
    val, cal = train_test_split(held, test_size=.50, random_state=seed)
    return train, val, cal, test


def train_seed(x, y, ids, seed, batch_size):
    set_seed(seed)
    parts = dict(zip(['train','val','cal','test'], split(ids, seed)))
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))), ids)
    model = ResNet18Wafer(pretrained=True).to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=x.is_cuda)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=.5, patience=3)
    train_idx = torch.as_tensor(parts['train'], device=x.device)
    checkpoint = Path(f'checkpoints/review/{OUT.name}_resnet18_{seed}.pt') if batch_size==64 else Path(f'checkpoints/review/resnet18_{seed}.pt')
    history = []
    best = -1.
    start = time.time()

    @torch.no_grad()
    def scores(part):
        model.eval()
        return torch.cat([model(x[b]).sigmoid() for b in np.array_split(parts[part], 24)]).cpu().numpy()

    for epoch in range(1, 21):
        model.train()
        for b in train_idx[torch.randperm(len(train_idx), device=x.device)].split(batch_size):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda and batch_size==256):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[b]), y[b])
            loss.backward()
            opt.step()
        f1 = f1_score(y[parts['val']].cpu().numpy(), scores('val') > .5, average='macro', zero_division=0)
        history.append(f1)
        scheduler.step(f1)
        if f1 > best:
            best = f1
            torch.save(dict(model_state_dict=model.state_dict(), seed=seed, epoch=epoch, val_f1=float(f1)), checkpoint)
        print(seed, epoch, round(f1, 5), round(time.time()-start, 1), flush=True)
    ckpt = torch.load(checkpoint, weights_only=True, map_location=x.device)
    model.load_state_dict(ckpt['model_state_dict'])
    values = dict(parts, val_f1=history, epoch=ckpt['epoch'], seed=seed)
    for part in ('val','cal','test'):
        values[part+'_scores'] = scores(part)
        values[part+'_labels'] = y[parts[part]].cpu().numpy().astype(np.uint8)
    np.savez_compressed(OUT/f'scores_{seed}.npz', **values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--batch-size', type=int, choices=[64,256], default=64)
    args = parser.parse_args()
    if args.batch_size == 64:
        OUT = OUT/'batch64'
    OUT.mkdir(parents=True, exist_ok=True)
    Path('checkpoints/review').mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(torch.__version__, timm.__version__, device)
    x, y = np.load('data/wafermap_data.npz').values()
    first = {}
    for i, row in enumerate(x):
        j = first.setdefault(hashlib.sha256(row).digest(), i)
        assert np.array_equal(y[i], y[j]) and np.array_equal(row, x[j])
    ids = np.array(list(first.values()))
    print(len(ids), y[ids].sum(0))
    x = torch.as_tensor(x[:,None], dtype=torch.float32, device=device)/float(x.max())
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    for seed in args.seeds:
        train_seed(x, y, ids, seed, args.batch_size)
