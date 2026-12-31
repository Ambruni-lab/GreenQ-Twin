"""
GreenQ-Twin: image classifier with energy/emissions tracking (Green AI).

Usage:
  python train_vision.py --model mobilenet_v3_small --data data/
  python train_vision.py --model resnet50 --data data/
  python train_vision.py --model mobilenet_v3_small --smoke-test   # synthetic images, no dataset needed

Data layout (torchvision ImageFolder): data/<class_name>/*.png|jpg
"""
import argparse
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from codecarbon import EmissionsTracker


def build_model(name, num_classes):
    if name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights="DEFAULT")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif name == "resnet50":
        m = models.resnet50(weights="DEFAULT")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown model {name}")
    return m


def get_dataset(args):
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    if args.smoke_test:
        return datasets.FakeData(size=256, image_size=(3, 224, 224),
                                 num_classes=3, transform=None) if False else \
            _fake(tfm)
    return datasets.ImageFolder(args.data, transform=tfm)


def _fake(tfm):
    # Synthetic images so the pipeline can be checked end to end.
    x = torch.rand(256, 3, 224, 224)
    y = torch.randint(0, 3, (256,))
    return torch.utils.data.TensorDataset(x, y)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mobilenet_v3_small")
    p.add_argument("--data", default="data/")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = get_dataset(args)
    num_classes = len(ds.classes) if hasattr(ds, "classes") else 3

    n_train = int(0.8 * len(ds))
    train_ds, val_ds = random_split(ds, [n_train, len(ds) - n_train],
                                    generator=torch.Generator().manual_seed(42))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch)

    model = build_model(args.model, num_classes).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    import os
    os.makedirs(args.out, exist_ok=True)
    tracker = EmissionsTracker(project_name=f"greenq-{args.model}",
                               output_dir=args.out, log_level="error")
    tracker.start()
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
    train_time = time.time() - t0
    kg = tracker.stop() or 0.0

    t1 = time.time()
    acc = evaluate(model, val_dl, device)
    latency_ms = (time.time() - t1) / max(len(val_dl), 1) * 1000

    result = {
        "model": args.model,
        "params": params,
        "val_accuracy": round(acc, 4),
        "train_seconds": round(train_time, 1),
        "kg_co2e_training": kg,
        "eval_batch_latency_ms": round(latency_ms, 2),
        "accuracy_per_kg_co2e": round(acc / kg, 2) if kg > 0 else None,
        "device": device,
    }
    print(json.dumps(result, indent=2))
    import os
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.model}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
