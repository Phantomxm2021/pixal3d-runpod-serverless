"""In-process SkinTokens inference and Blender GLB export."""

from functools import lru_cache
import random
from time import perf_counter

import numpy as np
import torch

from handler import CHECKPOINT, InvalidInput, elapsed_ms
from src.model.tokenrig import TokenRig
from src.rig_package.info.asset import Asset
from src.rig_package.parser.bpy import BpyParser, clean_bpy, transfer_rigging
from src.tokenizer.spec import TokenizeInput

MAX_VERTICES = 300_000
MAX_TRIANGLES = 600_000


class Runtime:
    def __init__(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("SkinTokens requires an NVIDIA GPU with BF16 support.")
        torch.set_float32_matmul_precision("high")
        self.model = TokenRig.load_from_system_checkpoint(CHECKPOINT).eval().to("cuda")
        self.transform = self.model.get_predict_transform()
        if self.transform is None:
            raise RuntimeError("The SkinTokens checkpoint has no prediction transform.")

    def generate(self, source, result, seed, beams, use_skeleton, preserve_materials):
        try:
            return self._generate(source, result, seed, beams, use_skeleton, preserve_materials)
        finally:
            clean_bpy()

    @torch.inference_mode()
    def _generate(self, source, result, seed, beams, use_skeleton, preserve_materials):
        timing = {}
        started = perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        asset = BpyParser.load(str(source))
        if not (0 < asset.vertices.shape[0] <= MAX_VERTICES and 0 < asset.faces.shape[0] <= MAX_TRIANGLES):
            raise InvalidInput(f"Mesh must have 1–{MAX_VERTICES} vertices and 1–{MAX_TRIANGLES} triangles.")
        if not np.isfinite(asset.vertices).all() or not np.ptp(asset.vertices, axis=0).any():
            raise InvalidInput("Mesh coordinates must be finite and have a nonzero extent.")
        if use_skeleton and not asset.J:
            raise InvalidInput("use_skeleton requires an armature in the input GLB.")

        asset.cls = "articulation"
        asset.path = str(source)
        self.transform.apply(asset)
        skeleton = None
        if use_skeleton:
            skeleton = self.model.tokenizer.tokenize(TokenizeInput(
                joints=asset.joints, parents=asset.parents, cls=asset.cls, joint_names=asset.joint_names
            ))
        timing["preprocess_ms"] = elapsed_ms(started)

        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        vertices = torch.from_numpy(asset.sampled_vertices).float().to("cuda")
        normals = torch.from_numpy(asset.sampled_normals).float().to("cuda")
        prediction = self.model.generate(
            vertices=vertices, normals=normals, cls=asset.cls, skeleton_tokens=skeleton,
            max_length=2048, top_k=5, top_p=0.95, temperature=1.0, repetition_penalty=2.0,
            num_return_sequences=1, num_beams=beams, do_sample=True, use_cache=True,
        )
        if prediction.skin_pred is None or prediction.detokenize_output is None:
            raise RuntimeError("SkinTokens did not generate a complete skeleton and skin.")
        skin = prediction.skin_pred.detach().float().cpu().numpy()
        timing["generation_ms"] = elapsed_ms(started)
        peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1024**2)

        started = perf_counter()
        decoded = prediction.detokenize_output
        rig = Asset.from_data(
            vertices=asset.vertices, faces=asset.faces,
            sampled_vertices=asset.sampled_vertices, sampled_skin=skin,
            joints=decoded.joints, parents=np.asarray(decoded.parents),
            cls=asset.cls, path=asset.path,
        )
        if preserve_materials:
            transfer_rigging(
                source_asset=rig, target_path=str(source), export_path=str(result), group_per_vertex=4
            )
        else:
            BpyParser.export(rig, filepath=str(result), group_per_vertex=4)
        timing["export_ms"] = elapsed_ms(started)

        return {
            "bones": int(rig.J), "vertices": int(asset.vertices.shape[0]),
            "gpu": torch.cuda.get_device_name(), "peak_vram_mib": peak_vram_mib, "timing": timing,
        }


@lru_cache(maxsize=1)
def get_runtime():
    return Runtime()
