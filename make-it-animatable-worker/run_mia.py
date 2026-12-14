"""Run upstream v1 inference and its Blender static GLB export on the main thread."""

from argparse import Namespace
import json
import math
import os
from pathlib import Path
import struct
import sys

from handler import UPSTREAM, inspect_output, read_glb


def restore_scene_coordinates(path, inverse):
    """Place the exported mesh and skin together in the original GLB space."""
    if len(inverse) != 16 or not all(math.isfinite(value) for value in inverse):
        raise RuntimeError("Make-It-Animatable returned an invalid input transform.")
    document = read_glb(path)
    nodes = document["nodes"]
    for scene in document["scenes"]:
        children = scene.get("nodes", [])
        if children:
            scene["nodes"] = [len(nodes)]
            nodes.append({"matrix": inverse, "children": children})

    # A shared parent restores both the mesh and the joint world transforms.
    # The local vertex buffers, skin's inverse bind matrices and weights keep
    # referencing the same coordinates and are copied byte for byte.
    with path.open("r+b") as stream:
        stream.seek(12)
        json_size = struct.unpack("<I", stream.read(4))[0]
        stream.seek(20 + json_size)
        chunks = stream.read()
        encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        encoded += b" " * (-len(encoded) % 4)
        stream.seek(0)
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(encoded) + len(chunks), len(encoded), b"JSON"))
        stream.write(encoded)
        stream.write(chunks)
        stream.truncate()


def rig(source, result):
    sys.path.insert(0, str(UPSTREAM))
    import app
    import numpy as np
    from app_blender import main as export
    from gradio.context import LocalContext

    # The official Gradio log hook reads both context variables, including
    # for calls outside a Gradio web request. This subprocess has no UI.
    LocalContext.blocks.set(None)
    LocalContext.event_id.set(None)

    if not app.torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for Make-It-Animatable.")
    # The upstream stage functions return dictionaries keyed by Gradio
    # components. Give those keys local handles without booting a web server.
    for name in ("state", "output_joints_coarse", "output_normed_input", "output_sample",
                 "output_joints", "output_bw", "output_rest_lbs"):
        setattr(app, name, name)

    app.init_models()
    database = app.DB()
    app.prepare_input(str(source), db=database)
    app.preprocess(database)
    app.infer(False, database)
    app.vis(True, "LeftArm", False, database)
    if not database.is_mesh or database.pose is None:
        raise RuntimeError("The upstream model did not produce a rig for the input mesh.")

    # The predicted joints and weights fit the input stance. Export that
    # stance, without applying the upstream preview's change of pose.
    pose = np.tile((1.0, 0.0, 0.0, 0.0), (len(app.BONES_IDX_DICT), 1))
    export(Namespace(
        input_path={
            "mesh": database.mesh, "gs": None, "joints": database.joints,
            "joints_tail": database.joints_tail, "bw": database.bw, "pose": pose,
            "bones_idx_dict": dict(app.BONES_IDX_DICT), "pose_ignore_list": [],
        },
        output_path=database.anim_path,
        template_path=app.TEMPLATE_PATH,
        keep_raw=False,
        rest_path=str(result),
        pose_local=True,
        reset_to_rest=False,
        remove_fingers=False,
        animation_path=None,
        retarget=False,
        inplace=False,
    ))
    # The upstream Blender export converts axes on input and again on glTF
    # export. The resulting GLB uses the same axes as the PyTorch3D points.
    # Flatten the row-vector inverse into glTF's column-major matrix order.
    inverse = database.global_transform.inverse().get_matrix()[0].cpu().reshape(-1).tolist()
    restore_scene_coordinates(result, inverse)
    exported = inspect_output(result)
    missing = app.BONES_IDX_DICT.keys() - set(exported["bone_names"])
    if missing:
        raise RuntimeError("Blender export lacks official Mixamo bones: " + ", ".join(sorted(missing)))
    print(f"Exported {exported['bone_count']} bones on {app.torch.cuda.get_device_name()}")


if __name__ == "__main__":
    rig(Path(sys.argv[1]), Path(sys.argv[2]))
    # bpy 4.3 can crash during interpreter teardown after a successful glTF
    # export. This one-job process has already closed and validated its file.
    # Avoid that teardown only here; failing jobs retain their nonzero status.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
