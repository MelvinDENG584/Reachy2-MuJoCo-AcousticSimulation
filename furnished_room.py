"""Add the textured tevy apartment to the Reachy 2 acoustic scene."""

from pathlib import Path

import mujoco

from scene_config import ROOM_MIN


ASSETS = Path(__file__).with_name("assets")


def add_furnished_room(spec):
    names = ("room.obj", "furniture.obj", "fixtures.obj", "windows.obj", "room-atlas.png")
    spec.assets.update({name: (ASSETS / name).read_bytes() for name in names})
    spec.add_texture(name="apartment_atlas", type=mujoco.mjtTexture.mjTEXTURE_2D, file="room-atlas.png")
    material = spec.add_material(name="apartment_surfaces", rgba=[1, 1, 1, 1], specular=0.12, shininess=0.12)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "apartment_atlas"
    spec.add_material(name="apartment_fixtures", rgba=[1, 0.91, 0.73, 1], emission=0.45)
    spec.add_material(name="apartment_glass", rgba=[0.63, 0.81, 0.88, 0.21], specular=0.4, shininess=0.6)

    surfaces = (
        ("room", "apartment_surfaces", 2),
        ("furniture", "apartment_surfaces", 5),
        ("fixtures", "apartment_fixtures", 5),
        ("windows", "apartment_glass", 2),
    )
    for mesh, material_name, group in surfaces:
        name = f"apartment_{mesh}"
        spec.add_mesh(name=name, file=f"{mesh}.obj", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=material_name,
            pos=[0, 1.2, ROOM_MIN[2]], contype=0, conaffinity=0, group=group,
        )

    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.42, 0.42, 0.42]
    spec.worldbody.add_light(
        name="apartment_fill", pos=[0, -1, 3], dir=[0.1, 0.5, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False,
        diffuse=[0.34, 0.32, 0.29], specular=[0.1, 0.1, 0.1],
    )
