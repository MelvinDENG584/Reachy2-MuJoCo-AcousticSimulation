import numpy as np

# Interior of the tevy apartment, with the floor aligned to the Reachy 2 feet.
ROOM_MIN = np.array([-3.0, -0.8, -0.770])
ROOM_MAX = ROOM_MIN + np.array([6.0, 4.0, 2.6])

ROOM_SIZE = ROOM_MAX - ROOM_MIN
WALL_ABSORPTION = 0.3

# Source3 is deliberately low behind the sofa for the occlusion comparison.
SOURCES = {
    "Source1": [0.63, 2.10, -0.04],
    "Source2": [-1.95, 2.91, 1.17],
    "Source3": [0.34, 3.15, -0.36],
    "Source4": [-1.2, -0.55, 0.73]
}

# Actual microphone coordinates from Isaac Sim
MICROPHONES = {
    "Mic_Front": [0.0654, 0.0230, 0.3356],
    "Mic_Rear": [-0.0854, -0.0230, 0.3634],
    "Mic_Left": [-0.0333, 0.0765, 0.3495],
    "Mic_Right": [0.0133, -0.0765, 0.3495]
}

def world_to_room(position):
    return np.array(position) - ROOM_MIN

if __name__ == "__main__":
    print("Room size:", ROOM_SIZE)

    print("\nSound sources:")
    for name, position in SOURCES.items():
        print(name, world_to_room(position))

    print("\nMicrophones:")
    for name, position in MICROPHONES.items():
        print(name, world_to_room(position))

    print("\nCoordinate conversion completed!")
