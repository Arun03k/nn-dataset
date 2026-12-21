"""Exercise the pinned RAPL implementation on generated tensors only, inside a CVL GPU Job."""
import importlib.metadata
import json
import platform
import time

import torch
from torch import nn
import torchvision
import pandas
import PIL
import einops
import tqdm

from model.networks import IR50_EVR_AgeRM_GP
from utils import set_seed


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one CUDA device")
    set_seed(123)
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    model = IR50_EVR_AgeRM_GP(100)
    nn.init.ones_(model.parameter)
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=0.01)
    # Synthetic label positions and a feature bank made from two warm-up batches.
    support = torch.arange(1, 101, device=device)
    features = []
    steps = []
    for step in range(3):
        data = torch.randn(64, 3, 112, 112, device=device)
        rank = (torch.arange(64, device=device) + step * 64) % 100
        gender = torch.randint(0, 2, (64,), device=device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if step < 2:
            feat, probabilities, logits = model(data)
            features.append(feat.detach())
            loss = 0
        else:
            refs = torch.cat(features)[:100]
            _, probabilities, logits, positions = model(data, refs, True)
            loss = nn.functional.cross_entropy(positions, rank)
        loss = loss + nn.functional.cross_entropy(logits, gender)
        loss = loss + nn.functional.l1_loss((probabilities * support).sum(1), support[rank].float())
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(nn.utils.get_total_norm(
                [p.grad for p in model.parameters() if p.grad is not None])):
            raise RuntimeError("Nonfinite loss or gradient")
        if step == 2 and (model.parameter.grad is None or not model.parameter.grad.any()):
            raise RuntimeError("No reweighting gradient")
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        steps.append(dict(position=step == 2, seconds=time.perf_counter() - start, loss=loss.item()))
    print(json.dumps(dict(synthetic=True, gpu=torch.cuda.get_device_name(), free_before=free,
                          total_bytes=total, peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved(), batch=64, steps=steps,
                          parameters=sum(p.numel() for p in model.parameters()),
                          python=platform.python_version(), cuda=torch.version.cuda,
                          cudnn=torch.backends.cudnn.version(),
                          versions={name: importlib.metadata.version(name) for name in
                                    ("torch", "torchvision", "Pillow", "numpy", "pandas", "tqdm", "einops")})))


if __name__ == "__main__":
    main()
