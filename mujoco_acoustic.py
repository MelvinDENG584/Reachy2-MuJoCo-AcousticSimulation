"""Render four microphone channels for a fixed MuJoCo head pose."""

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from reachy_acoustic import simulate_audio
from scene_config import MICROPHONES, SOURCES


def mjcf_vector(values):
    return " ".join(str(value) for value in values)


def build_model():
    model = ET.Element("mujoco", model="reachy_acoustic_proxy")
    world = ET.SubElement(model, "worldbody")
    for name, position in SOURCES.items():
        ET.SubElement(world, "site", name=name, pos=mjcf_vector(position))

    # Approximate the head yaw pivot by the array centroid for this prototype.
    center = np.mean(list(MICROPHONES.values()), axis=0)
    head = ET.SubElement(world, "body", name="head", pos=mjcf_vector(center))
    ET.SubElement(head, "joint", name="head_yaw", type="hinge", axis="0 0 1")
    ET.SubElement(head, "geom", type="sphere", size="0.07", mass="0.2")
    for name, position in MICROPHONES.items():
        ET.SubElement(head, "site", name=name, pos=mjcf_vector(position - center))

    return mujoco.MjModel.from_xml_string(ET.tostring(model, encoding="unicode"))


def scene_positions(yaw_deg):
    model = build_model()
    data = mujoco.MjData(model)
    data.joint("head_yaw").qpos[:] = math.radians(yaw_deg)
    mujoco.mj_forward(model, data)
    sources = {name: data.site(name).xpos.copy() for name in SOURCES}
    microphones = {name: data.site(name).xpos.copy() for name in MICROPHONES}
    return sources, microphones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaw-deg", type=float, default=0, help="Fixed head yaw in degrees")
    parser.add_argument("--output", type=Path, required=True, help="Output WAV path")
    args = parser.parse_args()
    if not math.isfinite(args.yaw_deg):
        parser.error("--yaw-deg must be finite")

    sources, microphones = scene_positions(args.yaw_deg)
    simulate_audio(sources, microphones, args.output)
    print(f"Output: {args.output}")
    print(f"Channel order: {', '.join(microphones)}")


if __name__ == "__main__":
    main()
