"""Render moving microphone signals with short, crossfaded RIR updates."""

from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import perf_counter

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import fftconvolve
import sounddevice as sd
import soundfile as sf

from late_reverb import RESPONSE_SECONDS
from reachy_acoustic import MICROPHONES, SAMPLE_RATE, room_with_rir, speech_signals


BLOCK = 512
FFT_SIZE = next_fast_len(round(RESPONSE_SECONDS * SAMPLE_RATE) + BLOCK - 1, real=True)
BLOCK_SECONDS = BLOCK / SAMPLE_RATE
BLEND = np.linspace(0, 1, BLOCK)[:, None]
STEREO_MICS = [tuple(MICROPHONES).index(name) for name in ("Mic_Left", "Mic_Right")]


class MovingConvolver:
    def __init__(self, sources, reference):
        self.sources = sources
        self.signals = list(speech_signals().values())
        for signal in self.signals:
            fade = np.linspace(0, 1, 192)
            signal[:len(fade)] *= fade
            signal[-len(fade):] *= fade[::-1]

        empty_reference, impulses = self.filters(reference, False)
        self.reference_filters = {False: empty_reference, True: self.filters(reference, True)[0]}
        # Calibrate playback level once. Keep this gain fixed as the head moves.
        peaks = [sum(np.max(np.abs(fftconvolve(signal, rir))) for signal, rir in zip(self.signals, row)) for row in impulses]
        self.gain = 0.8 / max(max(peaks), 1e-12)
        self.previous = None
        self.history = np.zeros((FFT_SIZE, len(self.signals)))
        self.cursor = 0
        self.offsets = np.arange(BLOCK)

    def filters(self, microphones, furnished):
        room = room_with_rir(self.sources, microphones, furnished)
        responses = np.zeros((len(room.rir), len(self.sources), FFT_SIZE))
        for i, row in enumerate(room.rir):
            for j, impulse in enumerate(row):
                if len(impulse) > FFT_SIZE - BLOCK + 1:
                    raise ValueError("Live convolution window is too short for this room")
                responses[i, j, :len(impulse)] = impulse
        return rfft(responses, axis=-1), room.rir

    def render(self, microphones, source, reference, furnished):
        responses = self.reference_filters[furnished] if reference else self.filters(microphones, furnished)[0]
        if source is not None:
            selected = np.zeros_like(responses)
            selected[:, source] = responses[:, source]
            responses = selected
        self.history[:-BLOCK] = self.history[BLOCK:]
        for i, signal in enumerate(self.signals):
            self.history[-BLOCK:, i] = signal[(self.cursor + self.offsets) % len(signal)]
        self.cursor += BLOCK

        spectrum = rfft(self.history.T, axis=-1)
        new = irfft(np.sum(responses * spectrum, axis=1), axis=-1)[:, -BLOCK:].T
        if self.previous is not None:
            old = irfft(np.sum(self.previous * spectrum, axis=1), axis=-1)[:, -BLOCK:].T
            new = old + (new - old) * BLEND
        self.previous = responses
        return new * self.gain


class LiveAudio:
    def __init__(self, sources, reference):
        self.sources = sources
        self.reference = reference
        self.controls = (reference, 2, None, False, True)
        self.waveform = None
        self.status = "Starting live acoustics..."
        self.playing = None
        self.audio_commands = SimpleQueue()
        self.stop = Event()
        self.thread = Thread(target=self.run, name="live-room-audio", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def play_capture(self, path, label):
        self.audio_commands.put(("play", (path, label)))

    def toggle_sound(self):
        self.audio_commands.put(("toggle", None))

    def stop_audio(self):
        self.audio_commands.put(("stop", None))

    def run(self):
        stream = None
        try:
            renderer = MovingConvolver(self.sources, self.reference)
            history = np.zeros((2 * BLOCK, len(self.reference)))
            captured = None
            cursor = 0
            label = None
            paused = monitor_live = attempted = False
            device_error = capture_error = None
            deadline = perf_counter()
            while not self.stop.is_set():
                microphones, source, mic, reference, furnished = self.controls
                discard_buffer = False
                while True:
                    try:
                        command, args = self.audio_commands.get_nowait()
                    except Empty:
                        break
                    capture_error = None
                    if command == "toggle":
                        if captured is None:
                            monitor_live = not monitor_live
                            discard_buffer |= not monitor_live
                        else:
                            paused = not paused
                            discard_buffer |= paused
                        continue
                    # Both Stop and Play end the previous recording and live monitor.
                    captured = None
                    paused = monitor_live = False
                    discard_buffer = True
                    if command == "play":
                        try:
                            path, label = args
                            samples, fs = sf.read(path, dtype="float32", always_2d=True)
                            if fs != SAMPLE_RATE or samples.shape[1] != len(self.reference):
                                raise ValueError("Expected a four-channel 16 kHz recording")
                            captured, cursor = samples, 0
                        except (OSError, RuntimeError, ValueError) as error:
                            capture_error = f"Recording unavailable: {error}"

                if discard_buffer:
                    if stream is not None:
                        stream.abort()
                        stream.close()
                        stream = None
                    attempted = False
                    device_error = None

                playing_capture = captured is not None
                samples = None
                if not playing_capture:
                    samples = renderer.render(microphones, source, reference, furnished)
                elif not paused:
                    frames = captured[cursor:cursor + BLOCK]
                    samples = np.zeros((BLOCK, captured.shape[1]), dtype=np.float32)
                    samples[:len(frames)] = frames
                    cursor += len(frames)
                    if cursor >= len(captured):
                        captured = None
                self.playing = label if playing_capture else None
                if samples is not None:
                    history = np.concatenate((history[-BLOCK:], samples))
                    self.waveform = history

                output_requested = monitor_live or (playing_capture and not paused)
                if output_requested and not attempted:
                    attempted = True
                    try:
                        stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=2, blocksize=BLOCK, dtype="float32", latency="low")
                        stream.start()
                    except sd.PortAudioError as error:
                        if stream is not None:
                            stream.close()
                            stream = None
                        device_error = f"Audio device unavailable: {error}"
                if output_requested and stream is not None:
                    channels = STEREO_MICS if mic is None else [mic, mic]
                    playback = np.ascontiguousarray(np.clip(samples[:, channels], -1, 1), dtype=np.float32)
                    stream.write(playback)
                if not output_requested:
                    if stream is not None:
                        # Normal completion drains its final block. Explicit controls abort above.
                        stream.stop()
                        stream.close()
                        stream = None
                    attempted = False
                    device_error = None
                if capture_error or device_error:
                    self.status = capture_error or device_error
                elif playing_capture:
                    self.status = f"{'Paused' if paused else 'Playing'} {label}"
                else:
                    self.status = "Listening live" if monitor_live else "Muted"
                deadline = max(deadline + BLOCK_SECONDS, perf_counter())
                self.stop.wait(max(0, deadline - perf_counter()))
        except Exception as error:
            self.status = f"Live audio stopped: {error}"
        finally:
            if stream is not None:
                stream.abort()
                stream.close()
