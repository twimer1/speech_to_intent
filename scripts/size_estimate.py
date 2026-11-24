import torch
from pathlib import Path

path = Path(
    r"C:\GitHub\speech_to_intent\models\runs\2026-09-17_164012_135660\checkpoints\best.pt"
)

checkpoint = torch.load(path, map_location="cpu", weights_only=True)

state = checkpoint["model_state_dict"]

num_elements = sum(t.numel() for t in state.values())
model_bytes = sum(t.numel() * t.element_size() for t in state.values())

print(f"Checkpoint size: {path.stat().st_size / 1024:.1f} KiB")
print(f"Model tensor elements: {num_elements:,}")
print(f"Model tensor storage: {model_bytes / 1024:.1f} KiB")
print(f"Approximate INT8 storage: {num_elements / 1024:.1f} KiB")