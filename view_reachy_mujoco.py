"""Open the exported Reachy 2 model in MuJoCo's native viewer."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from itertools import product
import math
from pathlib import Path
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import soundfile as sf

from furniture_acoustics import early_paths
from late_reverb import measure_decay
from live_acoustics import LiveAudio
from reachy_acoustic import SAMPLE_RATE, room_with_rir, speech_signals
from scene_config import ROOM_MAX, ROOM_MIN, ROOM_SIZE, SOURCES


MODEL_PATH = Path(__file__).with_name("outputs") / "reachy2_furniture_comparison.mjz"
PLAYBACK_DIR = MODEL_PATH.parent / "playback"
MIC_COLORS = {
    "Mic_Front": (1.0, 0.38, 0.24, 1),
    "Mic_Rear": (0.96, 0.76, 0.22, 1),
    "Mic_Left": (0.20, 0.82, 1.0, 1),
    "Mic_Right": (0.35, 1.0, 0.50, 1),
}
MIC_NAMES = tuple(MIC_COLORS)
SOURCE_NAMES = tuple(SOURCES)
ROOM_CENTER = (ROOM_MIN + ROOM_MAX) / 2
ORIGIN = np.zeros(3)
IDENTITY = np.eye(3).flatten()
BOX_EDGES = tuple(
    (corner, corner + np.eye(3)[axis] * ROOM_SIZE[axis])
    for bits in product((0, 1), repeat=3)
    for corner in [np.where(bits, ROOM_MAX, ROOM_MIN)]
    for axis in range(3) if not bits[axis]
)


def load_scene():
    model = mujoco.MjSpec.from_file(str(MODEL_PATH)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("acoustic_reference").id)

    # Hide overlapping collision shells where the body has a visual mesh.
    visible_bodies = model.geom_bodyid[model.geom_group == 1]
    model.geom_group[(model.geom_group == 0) & np.isin(model.geom_bodyid, visible_bodies)] = 3
    for site_id in range(model.nsite):
        site = model.site(site_id)
        if site.name in MIC_COLORS:
            site.rgba[:] = MIC_COLORS[site.name]
            site.size[0] = 0.014
        else:
            model.site_group[site_id] = 4
            site.size[0] = 0.13
    mujoco.mj_forward(model, data)
    return model, data


def draw_room(scene, source, microphone, furnished):
    scene.ngeom = 0

    def line(start, end, color, width):
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, ORIGIN, ORIGIN, IDENTITY, color)
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, start, end)

    for start, end in BOX_EDGES:
        line(start, end, [0.49, 0.58, 0.68, 0.42], 1)
    direct, bounces, owners, gains = early_paths(source, microphone)
    for bounce, owner, gain in zip(bounces, owners, gains):
        if owner >= 0 and (not furnished or gain[1] < .1):
            continue
        color = [0.49, 0.95, 0.42, 1] if owner >= 0 else [0.94, 0.67, 0.26, 0.55]
        line(source, bounce, color, 2)
        line(bounce, microphone, color, 2)
    color = [1, 0.25, 0.21, 1] if furnished and direct[1] < 0.95 else [0.27, 0.94, 1, 1]
    line(source, microphone, color, 4)


def capture_audio(sources, microphones, solo):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    signals = speech_signals()
    if solo is not None:
        name = SOURCE_NAMES[solo]
        signals = {name: signals[name]}
    results = {}
    for furnished in (False, True):
        room = room_with_rir(sources, microphones, furnished, signals)
        room.simulate()
        results[furnished] = room
    # Use one gain for the pair, so the comparison retains attenuation.
    peak = max(np.max(np.abs(room.mic_array.signals)) for room in results.values())
    gain = 0.95 / max(peak, 1e-12)
    recording = {}
    for furnished, room in results.items():
        mode = "furnished" if furnished else "empty"
        output = MODEL_PATH.parent / f"reachy2_ab_{stamp}_{mode}_4ch.wav"
        sf.write(output, room.mic_array.signals.T * gain, SAMPLE_RATE)
        recording[furnished] = output
    decays = {
        furnished: [
            [measure_decay(room.rir[i][j], sources[source], microphones[mic], room.c, SAMPLE_RATE)
             for j, source in enumerate(SOURCE_NAMES)]
            for i, mic in enumerate(MIC_NAMES)
        ]
        for furnished, room in results.items()
    }
    report = MODEL_PATH.parent / f"reachy2_ab_{stamp}_rt60.csv"
    with report.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "microphone", "empty_late_rt60_t20_s", "furnished_late_rt60_t20_s",
                         "empty_full_rt60_t20_s", "furnished_full_rt60_t20_s"))
        for j, source in enumerate(SOURCE_NAMES):
            for i, mic in enumerate(MIC_NAMES):
                empty, furnished = (decays[mode][i][j] for mode in (False, True))
                writer.writerow((source, mic, f"{empty.late_rt60:.4f}", f"{furnished.late_rt60:.4f}",
                                 f"{empty.full_rt60:.4f}", f"{furnished.full_rt60:.4f}"))
    return recording, {furnished: room.rir for furnished, room in results.items()}, decays, report


def rir_figure(rirs, source_index, mic_index):
    figure = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(figure)
    figure.title = f"RIR A/B: {SOURCE_NAMES[source_index]} to {MIC_NAMES[mic_index]}"
    figure.xlabel = "Time (ms)"
    for i, furnished in enumerate((False, True)):
        impulse = rirs[furnished][mic_index][source_index][:int(SAMPLE_RATE * 0.1)]
        block_size = 4
        blocks = len(impulse) // block_size
        envelope = np.max(np.abs(impulse[:blocks * block_size].reshape(blocks, block_size)), axis=1)
        milliseconds = np.arange(len(envelope)) * block_size * 1000 / SAMPLE_RATE
        figure.linepnt[i] = len(envelope)
        figure.linedata[i, :2 * len(envelope)] = np.column_stack((milliseconds, envelope)).ravel()
        figure.linename[i] = "Furnished" if furnished else "Empty"
        figure.linergb[i] = (1, .57, .27) if furnished else (.27, .85, 1)
    return figure


def decay_figure(decays, source_index, mic_index):
    figure = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(figure)
    figure.title = f"Late energy decay (dB): {SOURCE_NAMES[source_index]} to {MIC_NAMES[mic_index]}"
    figure.xlabel = "Time after mixing (ms)"
    figure.flg_extend = 0
    figure.range[:] = [[0, 360], [-65, 0]]
    stride = 8
    for i, furnished in enumerate((False, True)):
        stats = decays[furnished][mic_index][source_index]
        energy = stats.late_db[:int(SAMPLE_RATE * .36):stride]
        milliseconds = np.arange(len(energy)) * stride * 1000 / SAMPLE_RATE
        figure.linepnt[i] = len(energy)
        figure.linedata[i, :2 * len(energy)] = np.column_stack((milliseconds, energy)).ravel()
        mode = "Furnished" if furnished else "Empty"
        figure.linename[i] = f"{mode}: {stats.late_rt60:.3f} s"
        figure.linergb[i] = (1, .57, .27) if furnished else (.27, .85, 1)
    return figure


def rt60_summary(decays, source_index):
    lines = [f"{SOURCE_NAMES[source_index]} late RT60 (T20), empty -> furnished"]
    for i, mic in enumerate(MIC_NAMES):
        empty, furnished = (decays[mode][i][source_index].late_rt60 for mode in (False, True))
        lines.append(f"{mic}: {empty:.3f} -> {furnished:.3f} s")
    return "\n".join(lines)


def waveform_figure(samples, reference, playing=None):
    figure = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(figure)
    figure.title = "Four microphone waveforms | " + (playing or ("reference pose" if reference else "live pose"))
    figure.xlabel = "Time (ms)"
    figure.flg_extend = 0
    figure.flg_ticklabel[1] = 0
    figure.range[:] = [[-len(samples) * 1000 / SAMPLE_RATE, 0], [-0.5, 3.5]]
    milliseconds = (np.arange(0, len(samples), 2) - len(samples)) * 1000 / SAMPLE_RATE
    for i, name in enumerate(MIC_NAMES):
        figure.linename[i] = name
        figure.linergb[i] = MIC_COLORS[name][:3]
        figure.linepnt[i] = len(milliseconds)
        # Each channel has its own row, with the same fixed amplitude scale.
        row = 3 - i + np.clip(5 * samples[::2, i], -0.45, 0.45)
        figure.linedata[i, :2 * len(row)] = np.column_stack((milliseconds, row)).ravel()
    return figure


def main():
    model, data = load_scene()
    yaw = data.actuator("drive_neck_yaw").ctrl
    reference_yaw = float(yaw[0])
    head = data.body("head").xpos.copy()
    source_positions = {name: data.site(name).xpos.copy() for name in SOURCE_NAMES}
    reference_positions = {name: data.site(name).xpos.copy() for name in MIC_NAMES}
    demo = True
    view = "room"
    source_index, mic_index = 2, 0
    capture_requested = False
    reference = mix = False
    stereo = True
    furnished = True
    plot_mode = "waveform"
    decays = None
    show_paths = True
    page_captures = {}

    def key_callback(key):
        nonlocal demo, view, source_index, mic_index, capture_requested
        nonlocal reference, mix, plot_mode, stereo, show_paths, furnished
        if key == glfw.KEY_SPACE:
            demo = not demo
        elif key == glfw.KEY_H:
            view = "robot" if view == "head" else "head"
        elif key == glfw.KEY_R:
            view = "room"
        elif glfw.KEY_1 <= key <= glfw.KEY_4:
            source_index = key - glfw.KEY_1
            mix = False
        elif key in (glfw.KEY_5, glfw.KEY_0):
            mix = True
        elif key == glfw.KEY_M:
            if not stereo:
                mic_index = (mic_index + 1) % len(MIC_NAMES)
            stereo = False
        elif key == glfw.KEY_S:
            stereo = True
        elif key == glfw.KEY_V:
            live.toggle_sound()
        elif key == glfw.KEY_B:
            reference = not reference
        elif key == glfw.KEY_W:
            plot_mode = "rir" if plot_mode == "waveform" else "waveform"
        elif key == glfw.KEY_D:
            plot_mode = "decay"
            if decays is None:
                capture_requested = True
        elif key == glfw.KEY_F:
            furnished = not furnished
        elif key == glfw.KEY_G:
            show_paths = not show_paths
        elif key == glfw.KEY_A:
            capture_requested = True
        elif key == glfw.KEY_L:
            page = 5 if mix else source_index + 1
            mode = "furnished" if furnished else "empty"
            capture = page_captures.get(page)
            path = capture[0][furnished] if capture else PLAYBACK_DIR / f"page{page}_{mode}_4ch.wav"
            live.play_capture(path, f"page {page}, {mode}")
            plot_mode = "waveform"
        elif key == glfw.KEY_K:
            live.stop_audio()

    with LiveAudio(source_positions, reference_positions) as live, ThreadPoolExecutor(max_workers=1) as worker, mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback, show_left_ui=False, show_right_ui=False
    ) as viewer:
        shown_view = None
        snapshot = None
        snapshot_page = None
        status = "Press D for decay curves and RT60"
        last_plot = last_text = last_waveform = None
        phase = 0.0
        steps = max(1, round(1 / (60 * model.opt.timestep)))
        frame_time = steps * model.opt.timestep
        while viewer.is_running():
            frame_start = time.perf_counter()
            current_view, current_furnished = view, furnished
            current_source, current_mic = source_index, mic_index
            page = 5 if mix else current_source + 1
            with viewer.lock():
                viewer.opt.geomgroup[3] = 0
                viewer.opt.geomgroup[5] = current_furnished
                viewer.opt.sitegroup[4] = current_view == "room"
                if shown_view != current_view:
                    if current_view == "room":
                        viewer.cam.lookat[:] = [*ROOM_CENTER[:2], 0.25]
                        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 7.9, 78, -34
                    else:
                        close_up = current_view == "head"
                        viewer.cam.lookat[:] = head + ([0, 0, 0.03] if close_up else [0, 0, -0.49])
                        viewer.cam.distance = 0.62 if close_up else 2.40
                        viewer.cam.azimuth = 145
                        viewer.cam.elevation = -17 if close_up else -10
                    viewer.opt.label = mujoco.mjtLabel.mjLABEL_NONE if current_view == "room" else mujoco.mjtLabel.mjLABEL_SITE
                    shown_view = current_view
                if demo:
                    yaw[0] = reference_yaw + math.radians(45) * math.sin(2 * math.pi * phase / 7)
                    phase += frame_time
                mujoco.mj_step(model, data, nstep=steps)
                microphones = {name: data.site(name).xpos.copy() for name in MIC_NAMES}
                if current_view == "room" and show_paths:
                    draw_room(viewer.user_scn, data.site(SOURCE_NAMES[current_source]).xpos, data.site(MIC_NAMES[current_mic]).xpos, current_furnished)
                else:
                    viewer.user_scn.ngeom = 0
                if capture_requested:
                    capture_requested = False
                    if snapshot is None:
                        capture_positions = reference_positions if reference else microphones
                        snapshot_page = page
                        snapshot = worker.submit(capture_audio, source_positions, capture_positions, None if page == 5 else current_source)
                        status = "Rendering four channels..."
            live.controls = (microphones, None if page == 5 else current_source, None if stereo else current_mic, reference, current_furnished)
            if snapshot is not None and snapshot.done():
                try:
                    result = snapshot.result()
                    page_captures[snapshot_page] = result
                    files, _, _, report = result
                    status = f"Page {snapshot_page}: saved both WAVs and the RT60 CSV."
                    if page == snapshot_page:
                        plot_mode = "decay"
                    print(*files.values(), report, sep="\n", flush=True)
                except Exception as error:
                    status = f"Audio render failed: {error}"
                snapshot = None
            recording, rir, decays, _ = page_captures.get(page, (None, None, None, None))
            viewport = viewer.viewport
            waveform = live.waveform
            playing = live.playing
            active_plot = plot_mode if rir is not None else "waveform"
            plot = (page, recording and recording[True], current_source, current_mic, active_plot, reference, playing, viewport.width, viewport.height) if viewport else None
            if plot != last_plot or (active_plot == "waveform" and waveform is not last_waveform):
                if viewport and viewport.width >= 400 and (active_plot != "waveform" or waveform is not None):
                    rect = mujoco.MjrRect(viewport.left + 10, viewport.bottom + 10, min(690, viewport.width - 20), min(250, viewport.height // 3))
                    if active_plot == "decay":
                        figure = decay_figure(decays, current_source, current_mic)
                    elif active_plot == "rir":
                        figure = rir_figure(rir, current_source, current_mic)
                    else:
                        figure = waveform_figure(waveform, reference, playing)
                    viewer.set_figures((rect, figure))
                else:
                    viewer.clear_figures()
                last_plot, last_waveform = plot, waveform
            text = (
                f"Page {page}/5: {'All four sources' if page == 5 else SOURCE_NAMES[current_source]} | Monitor: {'Left + Right' if stereo else MIC_NAMES[current_mic]}\n"
                f"{live.status} | {'Reference pose' if reference else 'Live pose'} | {'Furnished' if current_furnished else 'Empty room'}\n"
                "F: furnished/empty | V: mute/resume | B: compare poses | M/S: mono/stereo\n"
                "1-4: solo (3 behind sofa) | 5: all four sources | L: play | K: stop all audio\n"
                "R: apartment | H: robot/head | G: paths | Space: auto/manual\n"
                "D: decay/RT60 | A: new page capture | W: waveform/RIR\n"
                f"{status}"
            )
            if active_plot == "decay":
                text += "\n\n" + rt60_summary(decays, current_source)
            if text != last_text:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, None, text, None))
                last_text = text
            viewer.sync()
            time.sleep(max(0, frame_time - (time.perf_counter() - frame_start)))


if __name__ == "__main__":
    main()
