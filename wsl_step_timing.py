import time

import torch
import yaml

from data import build_dataloaders
from models import build_model


with open("configs/rocm_3epoch.yaml", "r", encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle)

train_loader, _, _, _ = build_dataloaders("training data", cfg, seed=42)
model = build_model(cfg).to("cuda")
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

for idx, batch in enumerate(train_loader):
    if idx >= 5:
        break
    clips, labels = batch[:2]
    clips = clips.to("cuda")
    labels = labels.to("cuda")

    start = time.perf_counter()
    optimizer.zero_grad()
    with torch.amp.autocast(device_type="cuda", enabled=True):
        logits = model(clips)
        loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()

    print(
        f"step={idx + 1} seconds={time.perf_counter() - start:.2f} "
        f"loss={float(loss.detach().cpu()):.4f}",
        flush=True,
    )
