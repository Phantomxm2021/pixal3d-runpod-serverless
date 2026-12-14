"""Run upstream v1 inference and its Blender static GLB export on the main thread."""

from argparse import Namespace
import os
from pathlib import Path
import sys

from handler import UPSTREAM, inspect_output


def rig(source, result):
    sys.path.insert(0, str(UPSTREAM))
    import app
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

    # Same upstream Blender call and defaults as the mesh-only path in
    # app.vis_blender. Deliver its GLB directly, without converting the FBX.
    export(Namespace(
        input_path={
            "mesh": database.mesh, "gs": None, "joints": database.joints,
            "joints_tail": database.joints_tail, "bw": database.bw, "pose": database.pose,
            "bones_idx_dict": dict(app.BONES_IDX_DICT), "pose_ignore_list": [],
        },
        output_path=database.anim_path,
        template_path=app.TEMPLATE_PATH,
        keep_raw=False,
        rest_path=str(result),
        pose_local=False,
        reset_to_rest=False,
        remove_fingers=False,
        animation_path=None,
        retarget=False,
        inplace=False,
    ))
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
