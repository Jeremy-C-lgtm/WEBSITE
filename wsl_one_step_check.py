import time

import torch
import yaml

from data import build_dataloaders
from models import build_model


start = time.perf_counter()
print("torch:", torch.__version__, flush=True)
print("cuda_available:", torch.cuda.is_available(), flush=True)
print(
    "device_name:",
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    flush=True,
)

with open("configs/rocm_3epoch.yaml", "r", encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle)

step = time.perf_counter()
train_loader, _, _, _ = build_dataloaders("training data", cfg, seed=42)
print("dataloaders_seconds:", round(time.perf_counter() - step, 2), flush=True)

step = time.perf_counter()
model = build_model(cfg).to("cuda")
print("model_seconds:", round(time.perf_counter() - step, 2), flush=True)

step = time.perf_counter()
clips, labels = next(iter(train_loader))[:2]
print("batch_seconds:", round(time.perf_counter() - step, 2), flush=True)
print("clip_shape:", tuple(clips.shape), flush=True)

clips = clips.to("cuda")
labels = labels.to("cuda")
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

step = time.perf_counter()
optimizer.zero_grad()
with torch.amp.autocast(device_type="cuda", enabled=True):
    logits = model(clips)
    loss = criterion(logits, labels)
loss.backward()
optimizer.step()
torch.cuda.synchronize()
print("train_step_seconds:", round(time.perf_counter() - step, 2), flush=True)
print("loss:", float(loss.detach().cpu()), flush=True)
print("total_seconds:", round(time.perf_counter() - start, 2), flush=True)
