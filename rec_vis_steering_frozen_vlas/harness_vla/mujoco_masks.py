"""Privileged visible-instance masks for RPent's saved LIBERO camera views."""
import base64
import hashlib
import io
import re
import zlib

import mujoco
import numpy as np
from PIL import Image


def frame_key(rgb):
    return rgb.shape, hashlib.sha256(np.ascontiguousarray(rgb)).digest()


def instance_map(env, camera, height, width):
    """Render IDs at the same pose as RGB. Zero denotes non-task geometry."""
    sim = env.sim
    model = sim.model
    ctx = sim._render_context_offscreen
    # RPent dispatches calls on the EGL thread. Read the raw ID colors since
    # robosuite 1.4.1's decoder overflows uint8 with NumPy 2.
    ctx.render(width, height, camera_id=model.camera_name2id(camera), segmentation=True)
    colors = ctx.read_pixels(width, height)[::-1].astype(np.uint32)
    ids = colors[..., 0] + (colors[..., 1] << 8) + (colors[..., 2] << 16)

    objects = {**env.env.objects_dict, **env.env.fixtures_dict}
    roots = {model.body_name2id(obj.root_body): i for i, obj in enumerate(objects.values(), 1)}
    lookup = np.zeros(ctx.scn.ngeom + 1, dtype=np.uint16)
    for i in range(ctx.scn.ngeom):
        geom = ctx.scn.geoms[i]
        if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM or geom.objid < 0 or geom.segid < 0:
            continue
        body = model.geom_bodyid[geom.objid]
        while body and body not in roots:
            body = model.body_parentid[body]
        lookup[geom.segid + 1] = roots.get(body, 0)
    return lookup[ids], list(objects)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def resolve_name(prompt, names):
    """Resolve explicit IDs or unique names. Never guess between duplicates."""
    query = words(prompt)
    if not query:
        return 0
    exact = [i for i, name in enumerate(names, 1) if words(name) == query]
    if exact:
        return exact[0]
    if query[-1].isdigit():
        return 0
    matches = []
    for i, name in enumerate(names, 1):
        tokens = words(re.sub(r"_\d+$", "", name))
        if tokens and (set(tokens) <= set(query) or set(query) <= set(tokens)):
            matches.append(i)
    return matches[0] if len(matches) == 1 else 0


class MujocoMasks:
    def __init__(self):
        self.frames = {}

    def capture(self, env, camera, rgb):
        # RPent flips the raw OpenGL buffer vertically before saving the PNG.
        key = frame_key(rgb[::-1])
        if key not in self.frames:
            labels, names = instance_map(env, camera, *rgb.shape[:2])
            self.frames[key] = zlib.compress(labels.tobytes(), level=1), names

    def segment(self, image_base64, *, text_prompt=None, point=None, min_score=0.2):
        if bool(text_prompt and text_prompt.strip()) == (point is not None):
            raise ValueError("Provide either an instance name or a [row, column] point")
        with Image.open(io.BytesIO(base64.b64decode(image_base64, validate=True))) as image:
            rgb = np.asarray(image.convert("RGB"))
        entry = self.frames.get(frame_key(rgb))
        if entry is None:
            return dict(found=False, reason="No matching MuJoCo frame for this image")
        packed, names = entry
        labels = np.frombuffer(zlib.decompress(packed), dtype=np.uint16).reshape(rgb.shape[:2])
        if point is not None:
            row, col = point
            if not (0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]):
                raise ValueError("Point outside image")
            label = labels[row, col]
        else:
            label = resolve_name(text_prompt, names)
        if not label or min_score > 1:
            return dict(found=False, reason="Use a unique LIBERO object name or a point on a visible task object")
        mask = labels == label
        rows, cols = np.nonzero(mask)
        if not len(rows):
            return dict(found=False, reason="Object is not visible in this frame")
        buffer = io.BytesIO()
        Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
        return dict(found=True, score=1.0, mask_shape=list(mask.shape),
                    box=[int(cols.min()), int(rows.min()), int(cols.max()+1), int(rows.max()+1)],
                    mask_png_base64=base64.b64encode(buffer.getvalue()).decode())
