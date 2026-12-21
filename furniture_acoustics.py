"""First-order furniture acoustics layered onto Pyroomacoustics' shoebox RIR."""

import numpy as np
from pyroomacoustics import Material, constants, libroom
from scipy.signal import firwin

from scene_config import ROOM_MAX, ROOM_MIN, WALL_ABSORPTION


# Bounds of simple acoustic proxies fitted to the visible apartment geometry.
BOUNDS = np.array([
    [[-.96, 2.19, -.72], [.96, 2.86, -.33]],  # sofa seat
    [[-.96, 2.86, -.61], [.96, 3.075, .10]],  # sofa back
    [[-.55, 1.35, -.315], [.55, 1.95, -.272]],  # wooden tabletop
    [[-2.535, 3.13, .93], [-1.465, 3.155, 1.53]],  # left window fabric
    [[1.465, 3.13, .58], [2.535, 3.155, 1.53]],  # right window fabric
])
MATERIALS = ('chairs_upholstered_cloth', 'chairs_upholstered_cloth', 'wood_16mm', 'curtains_fabric', 'curtains_fabric')
# Estimated amplitude transmission at 250 Hz, 1 kHz and 4 kHz. The material
# database covers absorption; transmission is a separate, uncalibrated input.
TRANSMISSION = np.array([[.38, .16, .07], [.38, .16, .07], [.33, .14, .07], [.68, .48, .32], [.68, .48, .32]])
ABSORPTION = np.array([np.array(Material(name).energy_absorption['coeffs'])[[1, 3, 5]] for name in MATERIALS])
REFLECTION = np.sqrt(np.maximum(1 - ABSORPTION - TRANSMISSION ** 2, 0))
WALL_REFLECTION = np.sqrt(1 - WALL_ABSORPTION)
AXES = np.tile(np.repeat(np.arange(3), 2), len(BOUNDS) + 1)
SIDES = np.tile([0, 1], len(AXES) // 2)
FACE_IDS = np.repeat(np.arange(-1, len(BOUNDS)), 6)
FACE_BOUNDS = np.repeat(np.concatenate((np.array([[ROOM_MIN, ROOM_MAX]]), BOUNDS)), 6, axis=0)
FACE_OFFSETS = FACE_BOUNDS[np.arange(len(AXES)), SIDES, AXES]
FACE_NORMALS = (2 * SIDES - 1) * np.where(FACE_IDS == -1, -1, 1)


def segment_transmission(start, end, ignore=-1):
    """Trace batched segments through the proxy boxes, returning 3 band gains."""
    start, end = np.broadcast_arrays(start, end)
    origin = start[:, None, :]
    vector = end[:, None, :] - origin
    parallel = abs(vector) < 1e-9
    t = (BOUNDS[None, :, :, :] - origin[:, :, None, :]) / np.where(parallel, 1, vector)[:, :, None, :]
    enter = np.max(np.where(parallel, -np.inf, t.min(axis=2)), axis=-1)
    exit = np.min(np.where(parallel, np.inf, t.max(axis=2)), axis=-1)
    within = (~parallel | ((origin >= BOUNDS[None, :, 0]) & (origin <= BOUNDS[None, :, 1]))).all(axis=-1)
    depth = (np.minimum(exit, 1) - np.maximum(enter, 0)) * np.linalg.norm(vector, axis=-1)
    overlap = np.where(within, np.clip(depth / .015, 0, 1), 0)
    overlap = np.where(np.asarray(ignore)[..., None] == np.arange(len(BOUNDS)), 0, overlap)
    return np.prod(1 + overlap[..., None] * (TRANSMISSION - 1), axis=1)


def early_paths(source, microphone):
    """Return direct gain and visible first-order wall and furniture bounces."""
    direct = segment_transmission(source[None], microphone[None])[0]
    source_offset = source[AXES] - FACE_OFFSETS
    mic_offset = microphone[AXES] - FACE_OFFSETS
    eligible = (source_offset * FACE_NORMALS > 1e-6) & (mic_offset * FACE_NORMALS > 1e-6)
    indices = np.flatnonzero(eligible)
    axis = AXES[indices]
    image = np.tile(source, (len(indices), 1))
    image[np.arange(len(indices)), axis] -= 2 * source_offset[indices]
    fraction = source_offset[indices] / (source_offset[indices] + mic_offset[indices])
    bounces = image + fraction[:, None] * (microphone - image)
    bounds = FACE_BOUNDS[indices]
    contained = np.all((bounces >= bounds[:, 0] - 1e-6) & (bounces <= bounds[:, 1] + 1e-6), axis=1)
    bounces, indices = bounces[contained], indices[contained]
    owners = FACE_IDS[indices]
    gains = segment_transmission(source, bounces, owners) * segment_transmission(bounces, microphone, owners)
    return direct, bounces, owners, gains


def apply_furniture(room, sources, microphones):
    """Replace attenuated direct/first-wall paths and add first furniture bounces."""
    taps = 33
    low = firwin(taps, 500, fs=room.fs)
    low_mid = firwin(taps, 2200, fs=room.fs)
    impulse = np.zeros(taps)
    impulse[taps // 2] = 1
    filters = (low, low_mid - low, impulse - low_mid)
    frac_delay = constants.get('frac_delay_length')
    lut = constants.get('sinc_lut_granularity')
    threads = constants.get('num_threads')
    for mic_index, microphone in enumerate(microphones.values()):
        microphone = np.asarray(microphone)
        for src_index, source in enumerate(sources.values()):
            source = np.asarray(source)
            direct, bounces, owners, gains = early_paths(source, microphone)
            lengths = np.linalg.norm(source - bounces, axis=1) + np.linalg.norm(bounces - microphone, axis=1)
            wall = owners == -1
            change = np.empty_like(gains)
            # The empty RIR already includes direct sound and every wall bounce.
            change[wall] = (gains[wall] - 1) * WALL_REFLECTION
            change[~wall] = gains[~wall] * REFLECTION[owners[~wall]]
            lengths = np.r_[np.linalg.norm(source - microphone), lengths]
            change = np.vstack((direct - 1, change))
            keep = np.any(abs(change) > 1e-8, axis=1)
            if not keep.any():
                continue
            lengths, change = lengths[keep], change[keep]
            times = np.asarray(lengths / room.c + (frac_delay // 2) / room.fs, dtype=np.float32)
            gains = np.ascontiguousarray((change / lengths[:, None]).T, dtype=np.float32)
            length = int(np.ceil(times.max() * room.fs)) + frac_delay + taps
            bands = np.zeros((3, length), dtype=np.float32)
            libroom.rir_builder(bands, times, gains, room.fs, frac_delay, lut, threads)
            delta = sum(np.convolve(band, kernel, mode='same') for band, kernel in zip(bands, filters))
            old = room.rir[mic_index][src_index]
            result = np.zeros(max(len(old), len(delta)), dtype=old.dtype)
            result[:len(old)] = old
            result[:len(delta)] += delta
            room.rir[mic_index][src_index] = result
