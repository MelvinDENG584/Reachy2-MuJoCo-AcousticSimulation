"""Import the full Reachy 2 URDF and render audio at a driven neck pose."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh

from furnished_room import add_furnished_room
from reachy_acoustic import simulate_audio
from scene_config import MICROPHONES, SOURCES


URDF = (
    Path(__file__).resolve().parent / "robot_source"
    / "src" / "config_files" / "reachy.urdf"
)
NECK_JOINTS = ("neck_roll", "neck_pitch", "neck_yaw")
# Base translation and equivalent URDF neck angles for the acoustic room USD pose.
BASE_POSITION = (0, 0, -0.7615321256710887)
REFERENCE_NECK = np.array([-0.05068009, -0.00743849, 0.29140566])
# Exact head-local site offsets from the four microphone prims in the same USD.
MIC_OFFSETS = {
    "Mic_Front": (0.08, 0, 0),
    "Mic_Rear": (-0.08, 0, 0),
    "Mic_Left": (0, 0.08, 0),
    "Mic_Right": (0, -0.08, 0),
}


def import_reachy():
    robot = ET.parse(URDF).getroot()
    extension = ET.SubElement(robot, "mujoco")
    ET.SubElement(extension, "compiler", fusestatic="false", discardvisual="false")

    # Bake Collada scene transforms into OBJ vertices for the MuJoCo mesh loader.
    assets = {}
    for mesh in robot.iter("mesh"):
        source = Path(mesh.attrib["filename"])
        name = f"{source.parts[0]}_{source.stem}.obj"
        if name not in assets:
            geometry = trimesh.load_scene(URDF.parent / source).to_mesh()
            assets[name] = geometry.export(file_type="obj", include_texture=False).encode()
        mesh.set("filename", name)

    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"), assets=assets)
    spec.body("base_link").pos = BASE_POSITION
    # Keep collision geometry in the model, but isolate the neck bench from
    # overlapping self-colliders in the imported robot's starting pose.
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    head = spec.body("head")
    for name in MICROPHONES:
        head.add_site(name=name, pos=MIC_OFFSETS[name], size=[0.009, 0, 0], rgba=[0.1, 0.8, 1, 1])
    for name, position in SOURCES.items():
        spec.worldbody.add_site(name=name, pos=position, size=[0.045, 0, 0], rgba=[1, 0.5, 0.1, 1])

    for name in NECK_JOINTS:
        spec.joint(name).armature = 0.005
        actuator = spec.add_actuator(name=f"drive_{name}", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=120, kv=3, inheritrange=True)

    # MuJoCo imports the tripod and gripper mimic relations as joint equalities.
    mimic_joints = {equality.name1 for equality in spec.equalities}
    for joint in spec.joints:
        if joint.name not in NECK_JOINTS and joint.name not in mimic_joints:
            # A small opening keeps the coupled finger joints within their limits.
            position = 0.12 if joint.name in {"l_hand_finger", "r_hand_finger"} else 0
            spec.add_equality(
                name=f"hold_{joint.name}", type=mujoco.mjtEq.mjEQ_JOINT,
                objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=joint.name,
                data=[position] + [0] * (mujoco.mjNEQDATA - 1),
            )
    add_furnished_room(spec)
    return spec


def reference_pose(model):
    data = mujoco.MjData(model)
    for name, reference in zip(NECK_JOINTS, REFERENCE_NECK):
        data.joint(name).qpos[0] = reference
        data.actuator(f"drive_{name}").ctrl[0] = reference

    # Resolve the imported mimic relations after setting the held joints.
    constraints = {model.eq_obj1id[i]: i for i in range(model.neq)}

    def constrained_position(joint_id):
        index = constraints[joint_id]
        source_id = model.eq_obj2id[index]
        offset, multiplier = model.eq_data[index, :2]
        return offset if source_id < 0 else offset + multiplier * constrained_position(source_id)

    for joint_id in constraints:
        data.joint(joint_id).qpos[0] = constrained_position(joint_id)
    mujoco.mj_forward(model, data)
    return data


def drive_neck(model, degrees):
    data = reference_pose(model)
    targets = REFERENCE_NECK + np.deg2rad(degrees)
    for name, target in zip(NECK_JOINTS, targets):
        low, high = model.joint(name).range
        if not np.isfinite(target) or not low <= target <= high:
            raise ValueError(f"{name} target must be within {np.rad2deg([low, high])} degrees")
        data.actuator(f"drive_{name}").ctrl[0] = target

    for _ in range(round(2 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    actual = np.array([data.joint(name).qpos[0] for name in NECK_JOINTS])
    error = np.abs(np.rad2deg(actual - targets))
    if not np.all(error <= 1):
        raise RuntimeError(f"Neck failed to settle within 1 degree; errors: {error}")
    return data, np.rad2deg(actual - REFERENCE_NECK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for axis in ("roll", "pitch", "yaw"):
        parser.add_argument(f"--{axis}-deg", type=float, default=0, help="Offset from the room reference pose")
    parser.add_argument("--output", type=Path, required=True, help="Output WAV path")
    parser.add_argument("--model-output", type=Path, help="Optional self-contained MJZ model path")
    args = parser.parse_args()

    spec = import_reachy()
    model = spec.compile()
    try:
        data, actual = drive_neck(model, [args.roll_deg, args.pitch_deg, args.yaw_deg])
    except ValueError as error:
        parser.error(str(error))
    sources = {name: data.site(name).xpos.copy() for name in SOURCES}
    microphones = {name: data.site(name).xpos.copy() for name in MICROPHONES}
    simulate_audio(sources, microphones, args.output)
    if args.model_output:
        reference = reference_pose(model)
        spec.add_key(name="acoustic_reference", qpos=reference.qpos, ctrl=reference.ctrl)
        spec.encode(str(args.model_output), model=spec.compile())

    print(f"Reachy 2: {model.nbody - 1} links, {model.njnt} movable joints, {model.nmesh} meshes")
    print(f"Achieved roll/pitch/yaw offsets (deg): {np.round(actual, 3)}")
    for name, position in microphones.items():
        print(f"{name}: {position.round(6)} m")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
