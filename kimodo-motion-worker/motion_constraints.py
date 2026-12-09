import math


RIGHT_SWORD_SLASH = "right-sword-slash-v1"


def aim_bone(source, target):
    import torch
    from kimodo.geometry import axis_angle_to_matrix

    source = torch.nn.functional.normalize(source, dim=0)
    target = torch.nn.functional.normalize(target, dim=0)
    axis = torch.linalg.cross(source, target)
    angle = torch.atan2(axis.norm(), source.dot(target))
    return axis_angle_to_matrix(torch.nn.functional.normalize(axis, dim=0) * angle)


def right_sword_slash(skeleton, frames):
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
    upper = rest[elbow_id] - shoulder
    forearm = rest[wrist_id] - rest[elbow_id]
    upper_length, lower_length = upper.norm(), forearm.norm()
    arm_length = upper_length + lower_length
    hip_height = root[1] - rest[joints["RightFoot"], 1] + .065
    shoulder_height = shoulder[1] - root[1] + hip_height

    # Phase, lateral offset, height below the shoulder, reach, wrist yaw.
    # Offsets use arm length so the targets remain reachable across SOMA variants.
    guard = (-.38, -.38, .46, 65)
    poses = (
        (0, *guard),
        (.29, -.78, -.16, .36, 38),
        (.43, .02, -.15, .68, 88),
        (.57, .46, -.21, .46, 128),
        (1, *guard),
    )
    def frames_for(phases):
        # The denoiser transfers indices to its device. Kimodo's correction
        # pass also uses these indices to build masks in CPU memory.
        return torch.tensor([round(phase * (frames - 1)) for phase in phases], dtype=torch.long)

    wrist_frames = frames_for([pose[0] for pose in poses])
    neutral = rest - root + up * hip_height
    local = torch.eye(3, device=rest.device, dtype=rest.dtype).repeat(len(poses), len(rest), 1, 1)
    for i, (_, x, y, z, yaw) in enumerate(poses):
        target = (left * x + up * y + front * z) * arm_length + up * shoulder_height
        reach = target - neutral[shoulder_id]
        direction = torch.nn.functional.normalize(reach, dim=0)
        distance = reach.norm().clamp((upper_length - lower_length).abs() + .002, arm_length - .002)
        # The elbow bends down. Give Kimodo both the wrist goal and a coherent
        # key pose because its correction pass reconstructs targets using FK.
        elbow_axis = torch.nn.functional.normalize(-up + direction * direction.dot(up), dim=0)
        along = (upper_length.square() - lower_length.square() + distance.square()) / (2 * distance)
        elbow = direction * along + elbow_axis * (upper_length.square() - along.square()).clamp_min(0).sqrt()
        shoulder_rotation = aim_bone(upper, elbow)
        elbow_rotation = aim_bone(forearm, direction * distance - elbow)
        wrist_rotation = axis_angle_to_matrix(up * math.radians(yaw))
        local[i, shoulder_id] = shoulder_rotation
        local[i, elbow_id] = shoulder_rotation.T @ elbow_rotation
        local[i, wrist_id] = elbow_rotation.T @ wrist_rotation

    rotations, positions, _ = skeleton.fk(local, neutral[skeleton.root_idx].expand(len(poses), -1))
    hand = RightHandConstraintSet(skeleton, wrist_frames, positions, rotations, None)
    root_frames = frames_for([i / 8 for i in range(9)])
    heading = compute_global_heading(neutral[None], skeleton).expand(len(root_frames), -1)
    # Use the same forward heading during the preparation, strike and recovery.
    facing = Root2DConstraintSet(
        skeleton, root_frames, rest.new_zeros(len(root_frames), 2), global_root_heading=heading
    )
    return [hand, facing]


def sword_slash_metrics(joints, skeleton):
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
    swing_start = lateral[round(.20 * count):round(.39 * count) + 1].amin()
    swing_end = lateral[round(.46 * count):round(.70 * count) + 1].amax()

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


def sword_slash_passes(metrics):
    return (
        metrics["right_start_m"] < -.12
        and metrics["left_finish_m"] > .10
        and metrics["max_hip_yaw_deg"] <= 35
        and metrics["max_shoulder_yaw_deg"] <= 55
    )
