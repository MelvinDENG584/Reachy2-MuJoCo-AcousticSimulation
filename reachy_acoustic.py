from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

from furniture_acoustics import apply_furniture
from late_reverb import apply_diffuse_tail
from scene_config import MICROPHONES, ROOM_SIZE, SOURCES, WALL_ABSORPTION, world_to_room


SAMPLE_RATE = 16000
SPEECH_FILES = {
    "Source1": "human_1.wav",
    "Source2": "human_2.wav",
    "Source3": "human_3.wav",
    "Source4": "human_4.wav",
}


def speech_signals():
    signals = {}
    for name, filename in SPEECH_FILES.items():
        audio, original_fs = sf.read(Path(__file__).with_name(filename))
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if original_fs != SAMPLE_RATE:
            raise ValueError(f"{filename} must be 16 kHz")
        audio /= max(np.max(np.abs(audio)), 1e-12)
        signals[name] = audio * 0.25
    return signals


def acoustic_room(sources, microphones, signals=None):
    room = pra.ShoeBox(
        ROOM_SIZE.tolist(),
        fs=SAMPLE_RATE,
        materials=pra.Material(WALL_ABSORPTION),
        max_order=10,
    )

    for name in SPEECH_FILES:
        room.add_source(world_to_room(sources[name]), signal=None if signals is None else signals.get(name, np.zeros(1)))

    mic_positions = np.array([world_to_room(microphones[name]) for name in MICROPHONES])
    room.add_microphone_array(mic_positions.T)
    return room


def room_with_rir(sources, microphones, furnished, signals=None):
    room = acoustic_room(sources, microphones, signals)
    room.compute_rir()
    empty_rirs = [list(row) for row in room.rir]
    ordered_sources = {name: sources[name] for name in SPEECH_FILES}
    ordered_microphones = {name: microphones[name] for name in MICROPHONES}
    if furnished:
        apply_furniture(room, ordered_sources, ordered_microphones)
    apply_diffuse_tail(room, empty_rirs, ordered_sources, ordered_microphones, furnished)
    return room


def simulate_audio(sources, microphones, output_path):
    room = room_with_rir(sources, microphones, True, speech_signals())
    room.simulate()

    received = room.mic_array.signals.T
    peak = np.max(np.abs(received))
    if peak > 0:
        received = received / peak * 0.95

    sf.write(output_path, received, SAMPLE_RATE)
    return room


if __name__ == "__main__":
    output_path = Path("reachy_four_sources_4ch.wav")
    print("Running four-source simulation...")
    simulate_audio(SOURCES, MICROPHONES, output_path)
    print(f"Sources: {len(SOURCES)}")
    print(f"Microphones: {len(MICROPHONES)}")
    print(f"Output: {output_path}")
