"""Hybrid diffuse reverberation and decay analysis for the apartment RIRs."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pyroomacoustics import constants
from scipy.fft import irfft, rfft, rfftfreq

from furniture_acoustics import ABSORPTION, BOUNDS
from scene_config import ROOM_SIZE, WALL_ABSORPTION


BAND_CENTERS_HZ = (250, 1000, 4000)
MIX_START = .065
MIX_END = .095
CAL_START = .040
CAL_END = .060
RESPONSE_SECONDS = .55


def decay_targets(speed, furnished):
    """Eyring room decay with additional equivalent absorption by band."""
    width, depth, height = ROOM_SIZE
    area = 2 * (width * depth + width * height + depth * height)
    loss = np.full(3, -area * np.log1p(-WALL_ABSORPTION))
    if furnished:
        x, y, z = (BOUNDS[:, 1] - BOUNDS[:, 0]).T
        # Seat: top/front/ends; back: all exposed except bottom and seat join.
        # Tabletop: top, underside and edges. Fabric replaces its wall patch.
        seat = x[0] * (y[0] + z[0]) + 2 * y[0] * z[0]
        back = x[1] * (2 * z[1] + y[1] - z[0]) + 2 * y[1] * z[1]
        table = 2 * (x[2] * y[2] + x[2] * z[2] + y[2] * z[2])
        loss += np.array([seat, back, table]) @ ABSORPTION[:3]
        fabric_area = x[3:] * z[3:]
        loss += fabric_area @ (np.log1p(-WALL_ABSORPTION) - np.log1p(-ABSORPTION[3:]))
    return 24 * np.log(10) * np.prod(ROOM_SIZE) / (speed * loss)


def direct_sample(source, microphone, speed, fs):
    fractional_delay = constants.get("frac_delay_length") // 2
    return round(np.linalg.norm(np.asarray(source) - microphone) * fs / speed) + fractional_delay


def cosine_ramp(x):
    return .5 - .5 * np.cos(np.pi * np.clip(x, 0, 1))


@lru_cache(maxsize=8)
def diffuse_basis(fs, mic_count, source_count):
    """Deterministic band-limited carriers shared between A/B modes."""
    size = round(RESPONSE_SECONDS * fs)
    rng = np.random.default_rng(7391)
    white = rng.standard_normal((mic_count, source_count, size), dtype=np.float32)
    frequency = rfftfreq(size, 1 / fs)
    low = 1 - cosine_ramp((frequency - 400) / 200)
    low_mid = 1 - cosine_ramp((frequency - 1900) / 600)
    bands = np.array((low, low_mid - low, 1 - low_mid), dtype=np.float32)
    spectrum = rfft(white, axis=-1)
    return irfft(spectrum[:, :, None, :] * bands, n=size, axis=-1)


@lru_cache(maxsize=8)
def tail_templates(fs, speed, furnished, mic_count, source_count):
    basis = diffuse_basis(fs, mic_count, source_count)
    times = np.arange(basis.shape[-1]) / fs
    rates = 3 * np.log(10) / decay_targets(speed, furnished)
    elapsed = times - (CAL_START + CAL_END) / 2
    envelope = np.exp(-rates[:, None] * elapsed)
    envelope *= 1 - cosine_ramp((times - (RESPONSE_SECONDS - .025)) / .02)
    return basis * envelope.astype(np.float32), rates


def apply_diffuse_tail(room, empty_rirs, sources, microphones, furnished):
    """Crossfade the geometric responses into absorption-dependent late tails."""
    fs = room.fs
    basis, rates = tail_templates(fs, room.c, furnished, len(microphones), len(sources))
    blend = np.linspace(0, np.pi / 2, round((MIX_END - MIX_START) * fs), dtype=np.float32)
    early_weight, late_weight = np.cos(blend), np.sin(blend)
    for mic_index, microphone in enumerate(microphones.values()):
        for src_index, source in enumerate(sources.values()):
            onset = direct_sample(source, microphone, room.c, fs)
            early = room.rir[mic_index][src_index]
            reference = empty_rirs[mic_index][src_index]
            calibration = reference[onset + round(CAL_START * fs):onset + round(CAL_END * fs)]
            level = np.sqrt(np.mean(calibration ** 2)) if calibration.size else 0.0
            start = onset + round(MIX_START * fs)
            stop = start + len(blend)
            # Compensate for direct arrival time without shifting the diffuse phases
            # when a microphone moves by a few samples between blocks.
            band_gain = np.asarray(level * np.exp(rates * onset / fs), dtype=np.float32)
            result = np.zeros(basis.shape[-1], dtype=np.float32)
            result[start:] = np.sum(basis[mic_index, src_index, :, start:] * band_gain[:, None], axis=0)
            result[start:stop] *= late_weight
            count = min(stop, len(early))
            result[:min(start, count)] = early[:min(start, count)]
            if count > start:
                result[start:count] += early[start:count] * early_weight[:count - start]
            room.rir[mic_index][src_index] = result


@dataclass(frozen=True)
class DecayMeasurement:
    late_db: np.ndarray
    late_rt60: float
    full_rt60: float


def schroeder_db(impulse):
    energy = np.cumsum(np.square(impulse[::-1], dtype=np.float64))[::-1]
    if energy.size == 0 or energy[0] <= 0:
        return np.full(energy.shape, np.nan)
    return 10 * np.log10(np.maximum(energy / energy[0], 1e-15))


def rt60_from_t20(decay_db, fs):
    """Fit the -5 to -25 dB interval and extrapolate to a 60 dB drop."""
    window = (decay_db <= -5) & (decay_db >= -25)
    indices = np.flatnonzero(window)
    if indices.size < 10 or not np.any(decay_db <= -25):
        return float("nan")
    slope = np.polyfit(indices / fs, decay_db[indices], 1)[0]
    return float(-60 / slope) if slope < 0 else float("nan")


def measure_decay(impulse, source, microphone, speed, fs):
    onset = direct_sample(source, microphone, speed, fs)
    late = schroeder_db(impulse[onset + round(MIX_END * fs):])
    full = schroeder_db(impulse)
    return DecayMeasurement(late, rt60_from_t20(late, fs), rt60_from_t20(full, fs))
