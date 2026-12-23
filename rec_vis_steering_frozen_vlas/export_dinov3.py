"""Export fixed-resolution DINOv3 features without changing π0.5's Transformers."""
from pathlib import Path

import torch
from transformers import AutoImageProcessor, AutoModel

MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
REV = "5931719e67bbdb9737e363e781fb0c67687896bc"
DEST = Path(__file__).resolve().parents[1] / ".data/vls_runs/dinov3-vitb16.pt"


class PatchFeatures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL, revision=REV, attn_implementation="eager")
        self.offset = 1 + self.encoder.config.num_register_tokens

    def forward(self, pixels):
        return self.encoder(pixel_values=pixels).last_hidden_state[:, self.offset:, :]


if __name__ == "__main__":
    torch.set_num_threads(3)
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REV, use_fast=True)
    model = PatchFeatures().eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.zeros(1, 3, 224, 224), check_trace=False)
        pixels = processor(images=torch.randint(256, (3, 320, 320), dtype=torch.uint8),
                           return_tensors="pt").pixel_values
        reference = model(pixels)
        assert reference.shape == (1, 196, 768)
        torch.testing.assert_close(traced(pixels), reference)
        temp = DEST.with_suffix(".tmp")
        traced.save(str(temp))
        temp.replace(DEST)
        print("Verified", DEST)
