"""SAM3 with per-output-channel INT8 linear weights and floating-point compute."""
import threading
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize
from components.models.sam3.server import Sam3Facade


class RowInt8(nn.Module):
    """Keep weights packed at rest, including layers accessed via F.linear."""

    def __init__(self, cached=None):
        super().__init__()
        self.cached = cached

    def right_inverse(self, weight):
        if self.cached is not None:
            packed, scale = self.cached
            self.cached = None
            if (packed.shape != weight.shape or packed.dtype != torch.int8
                    or scale.shape != (weight.shape[0], 1) or scale.dtype != weight.dtype):
                raise ValueError("Incompatible cached INT8 weights")
            return packed, scale
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        return (weight / scale).round().clamp(-127, 127).to(torch.int8), scale

    def forward(self, packed, scale):
        return packed * scale


def load_int8_model(checkpoint, build):
    """Reuse packed CPU weights across launches. Bump version for format changes."""
    source = Path(checkpoint)
    cache = source.with_name("sam3_int8.pt")
    stat = source.stat()
    key = (1, stat.st_size, stat.st_mtime_ns)

    def construct(state=None):
        model = build(
            device="cpu", checkpoint_path=str(source) if state is None else None,
            load_from_HF=False, enable_inst_interactivity=True,
        ).eval().requires_grad_(False)
        layers = [(name, layer) for name, layer in model.named_modules()
                  if isinstance(layer, nn.Linear) and layer.weight.numel() >= 65536]
        if not layers:
            raise RuntimeError("No SAM3 linear layers were quantized")
        for name, layer in layers:
            cached = None
            if state is not None:
                prefix = f"{name}.parametrizations.weight.original"
                cached = state[prefix + "0"], state[prefix + "1"]
            # Registration calls right_inverse even with unsafe=True. Provide
            # packed tensors directly and skip the full-size forward check.
            parametrize.register_parametrization(layer, "weight", RowInt8(cached), unsafe=True)
        if state is not None:
            model.load_state_dict(state, strict=True, assign=True)
        return model, len(layers)

    if cache.exists():
        try:
            payload = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
            if payload["key"] == key:
                result = construct(payload["state"])
                print(f"SAM3: loaded {cache.name}", flush=True)
                return result
        except (RuntimeError, ValueError, KeyError, TypeError, EOFError, OSError) as exc:
            print(f"SAM3: rebuilding unusable cache ({exc})", flush=True)

    model, count = construct()
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        torch.save({"key": key, "state": model.state_dict()}, path)
        path.replace(cache)
    finally:
        path.unlink(missing_ok=True)
    print(f"SAM3: saved {cache.name}", flush=True)
    return model, count


class Int8Sam3(Sam3Facade):
    def _load(self, checkpoint):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        class BestMaskProcessor(Sam3Processor):
            def _forward_grounding(self, state):
                # RPent uses only the first argmax. Resize just that mask.
                out = self.model.forward_grounding(
                    backbone_out=state["backbone_out"], find_input=self.find_stage,
                    geometric_prompt=state["geometric_prompt"], find_target=None,
                )
                scores = (out["pred_logits"].sigmoid()
                          * out["presence_logit_dec"].sigmoid().unsqueeze(1)).flatten()
                index = scores.argmax().reshape(1)
                masks = out["pred_masks"].flatten(0, 1).index_select(0, index)
                height, width = state["original_height"], state["original_width"]
                boxes = out["pred_boxes"].reshape(-1, 4).index_select(0, index)
                center, half = boxes[:, :2], boxes[:, 2:] / 2
                state["boxes"] = torch.cat((center - half, center + half), dim=1) * (
                    boxes.new_tensor([width, height, width, height], dtype=torch.float32)
                )
                state["scores"] = scores.index_select(0, index)
                state["masks"] = nn.functional.interpolate(
                    masks[:, None], (height, width), mode="bilinear", align_corners=False,
                ).sigmoid() > 0.5
                return state

        model, count = load_int8_model(checkpoint, build_sam3_image_model)
        self._torch = torch
        self._device = "cuda"
        self._model = model.cuda()
        self._processor = BestMaskProcessor(model, device="cuda", confidence_threshold=0.0)
        self._lock = threading.Lock()
        self._image_digest = self._image_state = None
        size = sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))
        print(f"SAM3: {count} INT8 layers, {size / 2**30:.2f} GiB weights and buffers", flush=True)
