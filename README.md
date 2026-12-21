# Reachy 2 MuJoCo Room Acoustics Simulation

This project simulates what the four microphones mounted on Reachy 2's head hear in a furnished apartment. You can watch the robot turn its head, trace sound paths, monitor each microphone, and compare recordings, room impulse responses, and reverberation times for the empty and furnished room.

MuJoCo renders the 3D scene and updates the microphone positions as the robot moves. Pyroomacoustics and the project's acoustic model use those positions to generate four microphone signals. The room interior measures **6 × 4 × 2.6 m**.

![Apartment and Reachy 2 in MuJoCo](outputs/apartment_preview.png)

## Getting started

1. On **64-bit Windows**, download or copy the entire `Reachy2-MuJoCo` folder. If you downloaded a ZIP, extract it first.
2. Double-click [`Open Reachy 2 MuJoCo.cmd`](Open%20Reachy%202%20MuJoCo.cmd). The project bundles Python and its dependencies and runs independently of Isaac Sim.
3. Click the MuJoCo viewport to give it keyboard focus. The robot starts turning its head automatically, with audio muted.

## Demo the empty and furnished room

1. Press **`5`** to select the mix page, where all four sources play simultaneously. For a clearer example of occlusion, press **`3`** to isolate the speaker behind the sofa.
2. Check the **`Furnished`** or **`Empty room`** label in the viewer. Press **`F`** to switch room modes.
3. Press **`L`** to play the recording for the current page and room mode. Then press **`F` → `L`** to hear the other version from the beginning. Each pair uses the same speech, head pose, and playback gain.
4. Press **`V`** to pause and mute the recording, then press it again to resume. Press **`K`** to stop both recording playback and live monitoring. Stereo playback uses the left and right microphones. Press **`M`** to listen to one microphone at a time or **`S`** to restore stereo.

You can also play the [25-second stereo A/B demo](outputs/reachy2_leader_room_AB_stereo.wav) in an audio player. The empty room starts at **0:00**, and the furnished room starts at **0:13**.

## Controls

| Key | Action |
| --- | --- |
| `1`–`4` | Select an individual source, `Source1`–`Source4`. Use `1` to see first reflections from the coffee table and sofa, `2` for reflections from the window fabric, and `3` to hear the effect of the sofa blocking the direct path. |
| `5` | Select the four-source mix. All four sources play simultaneously, and the simulator produces four microphone channels. |
| `F` | Switch between the empty and furnished room. The live monitor updates as you switch. Press `L` to start the recording for the newly selected room mode. |
| `L` / `K` | Play the current page and room recording from the beginning / stop all audio. |
| `V` | Pause or resume a recording. Between recordings, toggle live monitoring. In live mode, the signal and waveforms follow the moving head. |
| `M` / `S` | Cycle through individual microphones / return to left-right stereo. `M` also selects the microphone shown in the impulse response and decay plots. |
| `B` | Switch between the moving head pose and a fixed acoustic reference pose for a controlled room comparison. |
| `Space` | Switch between automatic head motion and manual control. In manual mode, press `Shift` + `Tab` to open the right panel and adjust `drive_neck_yaw`, `drive_neck_pitch`, and `drive_neck_roll` under **Control**. |
| `R` / `H` | Return to the room overview / toggle between the head close-up and the full robot view. Drag to orbit the camera and scroll to zoom. |
| `G` | Show or hide the room boundaries and sound paths. Cyan marks the direct path, red marks a direct path blocked by furniture, yellow marks first reflections from room surfaces, and green marks first reflections from furniture. |
| `D` | Compare late decay curves and RT60 estimates for the four microphones. If the current page has no capture, the viewer creates one. |
| `A` | Capture new empty-room and furnished-room WAV files and an RT60 CSV at the current acoustic pose. The resulting recordings take precedence when you press `L` on that page during the current session. |
| `W` | Switch between live waveforms and the captured room impulse response (RIR). |

## Decay curves and RT60

1. Select a single sound source with `1`–`4`. Press `B` to use the fixed reference pose for repeatable results. Press `D` to view the comparison or `A` to capture it again.
2. The plot overlays the late energy decay curves for the empty and furnished room. Press `M` to change the microphone shown in the plot. The viewer lists the late RT60 estimates for all four microphones for the selected source.
3. Open [`outputs/`](outputs/) for the exports. Each capture produces two **16 kHz, four-channel WAV files** and one CSV. The WAV channel order is **front, rear, left, right**. The CSV lists late-tail and full-RIR RT60 estimates by source and microphone.

The table below shows the bundled reference-pose example for `Source3`, the speaker behind the sofa. See the [RT60 comparison CSV](outputs/reverb_comparison_rt60.csv) for the full results.

| Microphone | Empty room late RT60 | Furnished room late RT60 |
| --- | ---: | ---: |
| Front | 0.278 s | 0.248 s |
| Rear | 0.284 s | 0.253 s |
| Left | 0.274 s | 0.241 s |
| Right | 0.286 s | 0.251 s |

## Acoustic model and scope

- **Early response.** The rectangular room uses an image-source model. Simplified geometry for the sofa, wooden coffee table, and window fabric adds transmission loss to direct paths and first room-surface reflections. The model also computes first reflections from furniture. Absorption varies by frequency band, and the transmission parameters are estimates.
- **Late reverberation.** The model uses a statistical diffuse tail. The Eyring equation gives the empty-room baseline, and the furnished mode adds equivalent absorption area by frequency band. The decay curve uses Schroeder backward integration. The RT60 estimate extrapolates from a fit over the −5 to −25 dB interval.
- **Scope of validation.** Verification covers neck motion, microphone positions, and acoustic comparisons. The parameters have yet to be calibrated against room measurements. Multiple furniture reflections, head occlusion and diffraction, and full-body contact dynamics remain outside the validated scope.

## Project files

| Path | Contents |
| --- | --- |
| [`view_reachy_mujoco.py`](view_reachy_mujoco.py) | MuJoCo viewer, keyboard controls, waveforms, and decay plots. |
| [`reachy_acoustic.py`](reachy_acoustic.py), [`live_acoustics.py`](live_acoustics.py) | Room response, four-channel audio rendering, and live playback. |
| [`furniture_acoustics.py`](furniture_acoustics.py), [`late_reverb.py`](late_reverb.py) | Furniture occlusion, reflection, and absorption, plus late reverberation and RT60 analysis. |
| [`reachy_mujoco.py`](reachy_mujoco.py), [`robot_source/`](robot_source/) | Reachy 2 model builder, URDF, and meshes. |
| [`assets/`](assets/) | Original apartment GLB, converted meshes, and textures. |
| [`outputs/reachy2_furniture_comparison.mjz`](outputs/reachy2_furniture_comparison.mjz), [`outputs/playback/`](outputs/playback/) | Default MuJoCo scene and the bundled A/B recordings for all five pages. |
| `human_1.wav`–`human_4.wav`, `runtime/` | Four input recordings and the portable Python runtime. |

The apartment asset is tevy's [Furnished Apartment Room](https://tevy.dev/models/apartment-room), released under CC0 1.0. See the [asset attribution and conversion notes](assets/ROOM_SOURCE.md). The upstream Reachy 2 licenses are in [`licenses/`](licenses/) and [`robot_source/LICENSE`](robot_source/LICENSE). Confirm the audio distribution rights before publicly sharing the speech recordings or their simulated versions.
