import clip
import torch
from thop import profile

model, _ = clip.load("ViT-B/32", device="cpu")
img = torch.randn(1, 3, 224, 224)
flops, params = profile(model.visual, inputs=(img,), verbose=False)
print(f"GFLOPs: {flops/1e9:.2f}")
print(f"Params: {params/1e6:.1f}M")
