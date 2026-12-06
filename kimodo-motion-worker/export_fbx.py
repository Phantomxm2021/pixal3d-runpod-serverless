import sys

import bpy


def main():
    source, destination, fps, frames = sys.argv[sys.argv.index("--") + 1:]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(fps)
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = int(frames)
    status = bpy.ops.import_anim.bvh(
        filepath=source,
        global_scale=0.01,
        axis_forward="Z",
        axis_up="Y",
        frame_start=1,
        update_scene_fps=False,
        update_scene_duration=False,
    )
    if status != {"FINISHED"}:
        raise RuntimeError("SOMA BVH import failed")
    armature = bpy.context.object
    if armature is None or armature.type != "ARMATURE" or "Hips" not in armature.data.bones:
        raise RuntimeError("SOMA armature was not imported")
    status = bpy.ops.export_scene.fbx(
        filepath=destination,
        object_types={"ARMATURE"},
        add_leaf_bones=False,
        axis_forward="Z",
        axis_up="Y",
        bake_anim=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0.0,
    )
    if status != {"FINISHED"}:
        raise RuntimeError("SOMA FBX export failed")


if __name__ == "__main__":
    main()
