import math


RIGHT_SWORD_SLASH = "right-sword-slash-v1"
POSITION_LIMITS = ((-1.1, .85), (-.85, .4), (.06, .9))
MOTION_POSITION_LIMITS = ((-1.1, 1.1), (-.9, 1), (-.65, .95))
ARM_KEYS = ((.29, -.78, -.16, .36), (.57, .46, -.21, .46), (1, -.38, -.38, .46))


def parse_motion_edit(edit):
    if not isinstance(edit, dict) or set(edit) != {"keys", "lock_heading"} or type(edit["lock_heading"]) is not bool:
        raise ValueError("invalid right-hand keyframe settings")
    keys = edit["keys"]
    if not isinstance(keys, list) or len(keys) != 3:
        raise ValueError("right-hand keyframe editing requires three keys")
    prior = -1
    for key in keys:
        if not isinstance(key, dict) or set(key) != {"time", "position"}:
            raise ValueError("invalid right-hand keyframe")
        time, position = key["time"], key["position"]
        if (type(time) not in (float, int) or not .05 <= time <= 1 or time - prior < .06 - 1e-8
                or not isinstance(position, list) or len(position) != 3
                or any(type(value) not in (float, int) or not lo <= value <= hi
                       for value, (lo, hi) in zip(position, POSITION_LIMITS))):
            raise ValueError("right-hand keyframe time or position is out of bounds")
        prior = time
    return edit


def parse_motion_control(control, seconds):
    if (not isinstance(control, dict) or set(control) != {"keys", "lock_heading"}
            or type(control["lock_heading"]) is not bool):
        raise ValueError("invalid motion controls")
    keys = control["keys"]
    if not isinstance(keys, list) or len(keys) > 16 or (not keys and not control["lock_heading"]):
        raise ValueError("motion controls require up to sixteen keys or a heading lock")
    slots = set()
    last = math.floor(seconds * 30 + .5) - 1
    for key in keys:
        if not isinstance(key, dict) or set(key) != {"hand", "time", "position", "rotation"}:
            raise ValueError("invalid hand keyframe")
        hand, time, position, rotation = (key[k] for k in ("hand", "time", "position", "rotation"))
        if (hand not in ("left", "right") or type(time) not in (float, int) or not 0 <= time <= 1
                or not isinstance(position, list) or len(position) != 3
                or any(type(v) not in (float, int) or not lo <= v <= hi
                       for v, (lo, hi) in zip(position, MOTION_POSITION_LIMITS))
                or not isinstance(rotation, list) or len(rotation) != 3
                or any(type(v) not in (float, int) or not -180 <= v <= 180 for v in rotation)):
            raise ValueError("hand keyframe time, position, or rotation is invalid")
        slot = (hand, math.floor(time * last + .5))
        if slot in slots:
            raise ValueError("a hand can have only one keyframe per frame")
        slots.add(slot)
    return control


def sweep_poses(edit):
    guard = (-.38, -.38, .46, 65)
    if edit is None:
        return ((0, *guard), (*ARM_KEYS[0], 38), (.43, .02, -.15, .68, 88),
                (*ARM_KEYS[1], 128), (1, *guard))
    windup, slash, recovery = edit["keys"]
    a, b, c = (key["position"] for key in edit["keys"])
    middle = [(start + end) * .5 for start, end in zip(a, b)]
    middle[2] = min(.9, middle[2] + .20)
    poses = [(0, *guard), (windup["time"], *a, 38),
             ((windup["time"] + slash["time"]) * .5, *middle, 88),
             (slash["time"], *b, 128), (recovery["time"], *c, 65)]
    if recovery["time"] < 1:
        poses.append((1, *c, 65))
    return poses


def aim_bone(source, target):
    import torch
    from kimodo.geometry import axis_angle_to_matrix

    source = torch.nn.functional.normalize(source, dim=0)
    target = torch.nn.functional.normalize(target, dim=0)
    axis = torch.linalg.cross(source, target)
    cosine = source.dot(target)
    if axis.norm() < 1e-6 and cosine < 0:
        basis = torch.zeros_like(source)
        basis[source.abs().argmin()] = 1
        axis = torch.linalg.cross(source, basis)
        return axis_angle_to_matrix(torch.nn.functional.normalize(axis, dim=0) * math.pi)
    angle = torch.atan2(axis.norm(), cosine)
    return axis_angle_to_matrix(torch.nn.functional.normalize(axis, dim=0) * angle)


def pose_arm(local, rest, arm, target, wrist_rotation, up):
    import torch

    shoulder, elbow, wrist = arm
    upper = rest[elbow] - rest[shoulder]
    lower = rest[wrist] - rest[elbow]
    a, b = upper.norm(), lower.norm()
    reach = target - rest[shoulder]
    direction = torch.nn.functional.normalize(reach, dim=0)
    if reach.norm() < 1e-5:
        direction = torch.nn.functional.normalize(rest[wrist] - rest[shoulder], dim=0)
    distance = reach.norm().clamp((a - b).abs() + .002, a + b - .002)
    elbow_axis = -up + direction * direction.dot(up)
    # A straight overhead target has no downward elbow direction.
    if elbow_axis.norm() < 1e-4:
        outward = torch.nn.functional.normalize(upper, dim=0)
        elbow_axis = outward - direction * direction.dot(outward)
    along = (a.square() - b.square() + distance.square()) / (2 * distance)
    elbow_goal = direction * along + torch.nn.functional.normalize(elbow_axis, dim=0) * (
        a.square() - along.square()
    ).clamp_min(0).sqrt()
    shoulder_rotation = aim_bone(upper, elbow_goal)
    elbow_rotation = aim_bone(lower, direction * distance - elbow_goal)
    local[shoulder] = shoulder_rotation
    local[elbow] = shoulder_rotation.T @ elbow_rotation
    local[wrist] = elbow_rotation.T @ wrist_rotation


def authored_motion_constraints(skeleton, frames, control):
    """Use arbitrary hand keys and an independent heading condition on a SOMA rig."""
    import torch
    from kimodo.constraints import (
        LeftHandConstraintSet, RightHandConstraintSet, Root2DConstraintSet, compute_global_heading,
    )
    from kimodo.geometry import axis_angle_to_matrix

    class HandOnly:
        def update_constraints(self, data_dict, index_dict):
            super().update_constraints(data_dict, index_dict)
            # A hand key must not pin the body's path or orientation.
            for feature in ("root_y_pos", "smooth_root_2d", "global_root_heading"):
                data_dict[feature].pop()
                index_dict[feature].pop()

    class LeftHand(HandOnly, LeftHandConstraintSet):
        pass

    class RightHand(HandOnly, RightHandConstraintSet):
        pass

    class HeadingOnly(Root2DConstraintSet):
        name = "heading-only"

        def update_constraints(self, data_dict, index_dict):
            data_dict["global_root_heading"].append(self.global_root_heading)
            index_dict["global_root_heading"].append(self.frame_indices)

    rest = skeleton.neutral_joints.float()
    joints = skeleton.bone_index
    pelvis = rest[skeleton.root_idx]
    up = rest.new_tensor([0., 1., 0.])
    lateral = rest[joints["LeftArm"]] - rest[joints["RightArm"]]
    lateral[1] = 0
    lateral = torch.nn.functional.normalize(lateral, dim=0)
    forward = torch.linalg.cross(lateral, up)
    hip_height = pelvis[1] - rest[joints["RightFoot"], 1] + .065
    neutral = rest - pelvis + up * hip_height
    center = (neutral[joints["LeftArm"]] + neutral[joints["RightArm"]]) * .5
    by_frame = {}
    for key in control["keys"]:
        frame = math.floor(key["time"] * (frames - 1) + .5)
        by_frame.setdefault(frame, []).append(key)

    constraints = []
    if by_frame:
        frame_keys = sorted(by_frame)
        local = torch.eye(3, device=rest.device, dtype=rest.dtype).repeat(len(frame_keys), len(rest), 1, 1)
        selections = {"left": [], "right": []}
        for i, frame in enumerate(frame_keys):
            for key in by_frame[frame]:
                side = key["hand"]
                selections[side].append(i)
                arm = [joints[side.title() + name] for name in ("Arm", "ForeArm", "Hand")]
                a, b, c = neutral[arm]
                length = (a - b).norm() + (b - c).norm()
                x, y, z = key["position"]
                target = center + (x * lateral + y * up + z * forward) * length
                pitch, yaw, roll = [math.radians(v) for v in key["rotation"]]
                rotation = (axis_angle_to_matrix(forward * roll) @ axis_angle_to_matrix(up * yaw)
                            @ axis_angle_to_matrix(lateral * pitch))
                grip = axis_angle_to_matrix(up * math.radians(65 if side == "right" else -65))
                pose_arm(local[i], neutral, arm, target, rotation @ grip, up)
        rotations, positions, _ = skeleton.fk(local, neutral[skeleton.root_idx].expand(len(frame_keys), -1))
        for side, constraint_type in (("left", LeftHand), ("right", RightHand)):
            indices = selections[side]
            if indices:
                times = torch.tensor([frame_keys[i] for i in indices], dtype=torch.long)
                constraints.append(constraint_type(skeleton, times, positions[indices], rotations[indices], None))
    if control["lock_heading"]:
        heading_frames = torch.tensor([math.floor(i / 8 * (frames - 1) + .5) for i in range(9)], dtype=torch.long)
        heading = compute_global_heading(neutral[None], skeleton).expand(len(heading_frames), -1)
        constraints.append(HeadingOnly(skeleton, heading_frames, rest.new_zeros(len(heading_frames), 2),
                                       global_root_heading=heading))
    return constraints


def right_sword_slash(skeleton, frames, edit=None):
    """Author sparse SOMA wrist and pelvis keys in the model's world space."""
    import torch
    from kimodo.constraints import RightHandConstraintSet, Root2DConstraintSet, compute_global_heading
    from kimodo.geometry import axis_angle_to_matrix

    rest = skeleton.neutral_joints.float()
    joints = skeleton.bone_index
    root = rest[skeleton.root_idx]
    shoulder_id, elbow_id, wrist_id = [joints[name] for name in ("RightArm", "RightForeArm", "RightHand")]
    shoulder = rest[shoulder_id]
    left = rest[joints["LeftArm"]] - shoulder
    left[1] = 0
    left = torch.nn.functional.normalize(left, dim=0)
    up = rest.new_tensor([0.0, 1.0, 0.0])
    front = torch.linalg.cross(left, up)
    arm_length = (rest[elbow_id] - shoulder).norm() + (rest[wrist_id] - rest[elbow_id]).norm()
    hip_height = root[1] - rest[joints["RightFoot"], 1] + .065
    shoulder_height = shoulder[1] - root[1] + hip_height

    # Phase, lateral offset, height below the shoulder, reach, wrist yaw.
    # Offsets use arm length so the targets remain reachable across SOMA variants.
    poses = sweep_poses(edit)
    lock_heading = edit is None or edit["lock_heading"]
    def frames_for(phases):
        # The denoiser transfers indices to its device. Kimodo's correction
        # pass also uses these indices to build masks in CPU memory.
        return torch.tensor([round(phase * (frames - 1)) for phase in phases], dtype=torch.long)

    # An edited recovery near the end can quantize to the same frame as the
    # final hold. Keep just one constraint per frame.
    poses_by_frame = {round(pose[0] * (frames - 1)): pose for pose in poses}
    wrist_frames = torch.tensor(list(poses_by_frame), dtype=torch.long)
    poses = list(poses_by_frame.values())
    neutral = rest - root + up * hip_height
    local = torch.eye(3, device=rest.device, dtype=rest.dtype).repeat(len(poses), len(rest), 1, 1)
    for i, (_, x, y, z, yaw) in enumerate(poses):
        target = (left * x + up * y + front * z) * arm_length + up * shoulder_height
        wrist_rotation = axis_angle_to_matrix(up * math.radians(yaw))
        pose_arm(local[i], neutral, (shoulder_id, elbow_id, wrist_id), target, wrist_rotation, up)

    rotations, positions, _ = skeleton.fk(local, neutral[skeleton.root_idx].expand(len(poses), -1))
    if not lock_heading:
        class RightHandWithFreeHeading(RightHandConstraintSet):
            def update_constraints(self, data_dict, index_dict):
                super().update_constraints(data_dict, index_dict)
                # The upstream hand class implicitly adds heading at wrist keys.
                data_dict["global_root_heading"].pop()
                index_dict["global_root_heading"].pop()

        return [RightHandWithFreeHeading(skeleton, wrist_frames, positions, rotations, None)]
    hand = RightHandConstraintSet(skeleton, wrist_frames, positions, rotations, None)
    root_frames = frames_for([i / 8 for i in range(9)])
    heading = compute_global_heading(neutral[None], skeleton).expand(len(root_frames), -1)
    # Use the same forward heading during the preparation, strike and recovery.
    facing = Root2DConstraintSet(
        skeleton, root_frames, rest.new_zeros(len(root_frames), 2), global_root_heading=heading
    )
    return [hand, facing]


def sword_slash_metrics(joints, skeleton, edit=None):
    """Measure the wrist against the animated chest and check for a whole-body turn."""
    import torch

    index = skeleton.bone_index
    left_shoulder = joints[:, index["LeftArm"]]
    right_shoulder = joints[:, index["RightArm"]]
    across = torch.nn.functional.normalize(left_shoulder - right_shoulder, dim=-1)
    chest = (left_shoulder + right_shoulder) * .5
    wrist = joints[:, index["RightHand"]]
    lateral = ((wrist - chest) * across).sum(dim=-1)
    count = len(joints) - 1
    windup = edit["keys"][0]["time"] if edit else .29
    slash = edit["keys"][1]["time"] if edit else .57
    half = min(.11, (slash - windup) * .42)
    swing_start = lateral[round((windup - min(windup, half)) * count):round((windup + half) * count) + 1].amin()
    swing_end = lateral[round((slash - half) * count):round(min(1, slash + half) * count) + 1].amax()

    def yaw_change(axis):
        axis = torch.nn.functional.normalize(axis[:, [0, 2]], dim=-1)
        cosine = (axis * axis[0]).sum(dim=-1).clamp(-1, 1)
        return float(torch.rad2deg(torch.acos(cosine)).amax())

    right_hip, left_hip = skeleton.hip_joint_idx
    return {
        "right_start_m": round(float(swing_start), 4),
        "left_finish_m": round(float(swing_end), 4),
        "max_hip_yaw_deg": round(yaw_change(joints[:, left_hip] - joints[:, right_hip]), 2),
        "max_shoulder_yaw_deg": round(yaw_change(left_shoulder - right_shoulder), 2),
    }


def sword_slash_passes(metrics, edit=None):
    if edit is not None:
        # The editor allows changes to the sweep amplitude and to body rotation.
        return all(math.isfinite(value) for value in metrics.values()) and (
            not edit["lock_heading"] or (metrics["max_hip_yaw_deg"] <= 35 and metrics["max_shoulder_yaw_deg"] <= 55)
        )
    return (
        metrics["right_start_m"] < -.12
        and metrics["left_finish_m"] > .10
        and metrics["max_hip_yaw_deg"] <= 35
        and metrics["max_shoulder_yaw_deg"] <= 55
    )
