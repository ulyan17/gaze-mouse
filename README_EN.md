<p align="center">
  <img src="docs/assets/banner/gaze_mouse_banner.svg" alt="Gaze Mouse 2.0 — computer control by gaze with an ordinary webcam" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-1B2A49"></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10%E2%80%933.13-2166AC">
  <img alt="Windows and Linux" src="https://img.shields.io/badge/OS-Windows%20%7C%20Linux-1B9E9A">
  <a href="https://github.com/ulyan17/gaze-mouse/actions/workflows/ci.yml?query=branch%3Afeature%2Fgaze-mouse-v2"><img alt="CI status of feature/gaze-mouse-v2" src="https://github.com/ulyan17/gaze-mouse/actions/workflows/ci.yml/badge.svg?branch=feature/gaze-mouse-v2"></a>
  <img alt="Experiment data are synthetic" src="https://img.shields.io/badge/experiment%20data-synthetic-E08214">
  <img alt="No human trials" src="https://img.shields.io/badge/human%20trials-not%20conducted-8C1C3A">
</p>

<p align="center"><a href="README.md">Русский</a> · <b>English</b></p>

# Gaze Mouse 2.0 — computer control by gaze with an ordinary webcam

**Gaze Mouse** is a Windows and Linux application that moves the mouse pointer to where the user is looking and clicks with deliberate blinks, winks or dwell. It needs only a built-in or USB webcam: MediaPipe Face Landmarker finds the face and eyes, and everything else — eye geometry, a personal regression model, filtering and a gesture state machine — runs locally, without sending images anywhere.

It is intended for people who cannot use a mouse because of motor impairments, and for human–computer interaction research. It is not a medical device. The user interface is in Russian; this page is the English summary of the [Russian README](README.md), which contains the complete documentation, all 67 figures, all 45 screenshots, every result table and the full mathematical model.

**Author** — Ulyan V. Belkin, School of Engineering, Saint Petersburg State University of Aerospace Instrumentation (SUAI/GUAP). **Project initiator** — Cognitive Research Laboratory of the GUAP School of Engineering.

> [!IMPORTANT]
> **What is and is not confirmed.** Version 2.0 is implemented and checked by automated tests, by computational experiments on a geometric user simulator, and by driving the user interface on a virtual display. **It has not been tested with a real webcam, on a Windows computer, or with human participants.** Every accuracy, jitter, latency and gesture-recognition number on this page comes from synthetic data and compares algorithms with each other; none of them estimates the accuracy of the real system. The specification target "pointing accuracy of at least 85 %" was **not measured** on people and was **not reached** in simulation with 9-point calibration.

## Contents

1. [How it works](#1-how-it-works)
2. [Verification status and key results](#2-verification-status-and-key-results)
3. [Installation and use](#3-installation-and-use)
4. [Interface](#4-interface)
5. [Mathematical model](#5-mathematical-model)
6. [Architecture](#6-architecture)
7. [Computational experiments](#7-computational-experiments)
8. [Comparison with existing solutions](#8-comparison-with-existing-solutions)
9. [Limitations](#9-limitations)
10. [Reproducibility and tests](#10-reproducibility-and-tests)
11. [Privacy and safety](#11-privacy-and-safety)
12. [References](#12-references)
13. [Authorship and license](#13-authorship-and-license)

## 1. How it works

1. The camera delivers a frame; MediaPipe Face Landmarker returns 478 facial landmarks including five iris points per eye.
2. The landmarks give the **iris position in the eye's own coordinate frame** (not in the image), eyelid opening, and head pose and position.
3. A **personal regression model**, trained during a 1–2 minute calibration, maps these features to a screen point. A separate calibration stage with head rotations gives the model data for head-motion compensation.
4. A **One Euro filter and a fixation stabiliser** suppress jitter, reject single outliers and keep saccades fast.
5. A **finite-state machine** separates natural blinks from deliberate gestures by duration and by which eye is closed; the click is issued at the point the user looked at before closing the eyes.
6. A **safety supervisor** blocks control when the face is lost, a second face appears, the head pose leaves the calibrated range, the physical mouse is used, or the F9 emergency key is pressed.

## 2. Verification status and key results

**Table 1.** Verification categories

| Category | Scope | Status |
|---|---|---|
| Implemented | capture, landmarks, features, 5/9/16-point calibration with a head-motion stage, 4 regression models with automatic selection, 4 filters and a stabiliser, 4 gesture schemes, mouse control on Windows and X11, safety supervisor, UI, on-screen keyboard, drawing, profiles, research protocols | yes |
| Automated tests | 155 tests without a camera, model or real mouse | passed (Linux, Python 3.13) |
| Computational experiment | 7 studies, <!--n:subjects_core-->30 virtual subjects each, <!--n:runs_total-->27559 result rows | done, synthetic data |
| Virtual display | all UI pages, 45 screenshots, 6 animations, accuracy and blink protocols end to end | done (Xvfb) |
| Real hardware | webcam with MediaPipe, Windows computer | **not tested** |
| User trials | pointing accuracy, false clicks, usability | **not conducted** |

**Table 2.** Key experimental results of Gaze Mouse 2.0

| Metric | Value | Target | Conditions | Data | Status |
|---|---|---|---|---|---|
| Median gaze error, 9-point calibration | <!--n:acc9_median-->35.4 px (P95 <!--n:acc9_p95-->103.0 px) | not specified | <!--n:acc_subjects-->29 subjects × 36 test targets, head in calibration pose | `core/targets.csv` | computational experiment |
| Hit rate within R = 60 px, 9 points | <!--n:acc9_hit60-->70.6 % (95 % CI <!--n:acc9_hit60_lo-->59.9–<!--n:acc9_hit60_hi-->80.4 %) | ≥ 85 % on people | failed fixations count as misses | fig. 6 | **not reached in simulation; not measured on people** |
| Hit rate within R = 100 px, 9 points | <!--n:hit9_R100-->85.3 % | — | same | fig. 6 | computational experiment |
| Error at 20° head yaw: C + head stage / B | <!--n:head_yaw_C_max-->84.6 / <!--n:head_yaw_B_max-->663.9 px | — | model trained in the initial pose | fig. 21 | computational experiment |
| Error at 15° head roll: C + head stage / B | <!--n:head_roll_C_max-->345.4 / <!--n:head_roll_B_max-->165.1 px | — | same | fig. 23 | **weak point** |
| Residual fixation jitter: no filter / One Euro + stabiliser | <!--n:flt_none_jitter-->100.5 / <!--n:flt_one_euro_jitter-->38.6 px | — | SD within fixation window | fig. 31 | computational experiment |
| Time to 90 % of a gaze jump: subject's eye / program cursor | <!--n:lag_true_gaze-->300.0 / <!--n:lag_one_euro+stab-->466.7 ms | — | jumps > 300 px, 30 fps | fig. 38b | computational experiment |
| False activations on natural blinks, blink scheme | <!--n:fpnat_blink_n-->0 in <!--n:fpnat_blink_min-->90 min (<!--n:fpnat_blink_nblinks-->1141 blinks); 95 % upper bound <!--n:fpnat_blink_hi-->0.041 per min | as low as possible | 3 min natural behaviour per subject | fig. 43 | computational experiment |
| Recall of deliberate gestures, blink scheme: calibrated / adaptive thresholds | <!--n:scheme_blink_rec-->82.2 / <!--n:scheme_blinkA_rec-->97.8 % | — | 11 gesture classes incl. partial and asymmetric closure | fig. 44 | computational experiment |
| Dwell false activations while viewing the screen | <!--n:scheme_dwell_fp_-->8.49 per min | — | 2 min of browsing-like gaze | fig. 44 | **weak point** |
| Frame processing 1280×720 without MediaPipe, median / p99 | <!--n:perf_p50-->1.30 / <!--n:perf_p99-->3.24 ms | ≤ 33 ms at 30 fps | 2-core Intel Xeon 2.1 GHz, synthetic frames | fig. 49 | measurement; MediaPipe not measured |
| 2-hour run | 30.0 fps; RSS 85.1 → 86.2 MB | no degradation | synthetic stream | fig. 53 | measurement |
| Automated tests | 155 passed | all | Linux, Python 3.13 | `tests/` | automated |

**Summary.** In simulation, eye features in the eye's own frame reduce the error 6–7× compared with iris coordinates in the image; head-pose features together with the head-motion calibration stage reduce the error under head rotation about 2.5×; ridge regression is the best compromise; One Euro with the stabiliser gives the lowest jitter at moderate latency; duration-based blink recognition produced no false activations on <!--n:blink_natural_n-->1141 natural blinks. **Weak points:** the R = 60 px hit rate is below 85 % even in simulation; head roll, distance changes and translation are poorly compensated (the head-motion stage contains no roll and little forward–backward motion); automatic model selection on a static calibration sometimes picks models that are worse under head motion; partial (55 % open) and asymmetric closures are recognised unreliably; dwell produces false activations while viewing. Tuning One Euro on held-out subjects (min cutoff 1.0 Hz instead of 0.6 Hz) reduced lag90 from <!--n:tune_lag_default-->466.7 to <!--n:tune_lag_tuned-->433.3 ms at the cost of jitter rising from <!--n:tune_jit_default-->38.6 to <!--n:tune_jit_tuned-->42.4 px; **the program defaults were not changed** pending review.

## 3. Installation and use

**Windows** (not tested on a real Windows computer in this work): install Python 3.12 from python.org (tick "Add python.exe to PATH"), download the `feature/gaze-mouse-v2` branch (Code → Download ZIP) or `git clone -b feature/gaze-mouse-v2 https://github.com/ulyan17/gaze-mouse.git`, then run `start.bat`. The first run creates a local `.venv`, installs pinned dependencies, downloads the MediaPipe model and starts the program; errors go to `logs\start.log`.

**Linux:**

```bash
sudo apt install python3.12 python3.12-venv libxcb-cursor0
git clone -b feature/gaze-mouse-v2 https://github.com/ulyan17/gaze-mouse.git
cd gaze-mouse
./start.sh                                        # .venv, dependencies, model, start
./start.sh --source synthetic --backend recording # check without camera and without moving the pointer
```

Pointer control requires an **X11** session (XTest); Wayland is not supported for pointer control.

**Workflow:** place the camera above the screen 50–70 cm from the face → blink calibration (≈ 30 s) → gaze calibration (follow the moving target; then look at the centre and slowly turn the head; then validation on new points) → "Start control" → 3-second countdown → the pointer follows the gaze. Stop with the "Stop" button, the **F9** key, or by closing the eyes for more than 3 s.

**Table 3.** Gesture schemes (defaults; thresholds are personalised by blink calibration)

| Scheme | Left click | Right click | Double click |
|---|---|---|---|
| Blink (default) | close both eyes 0.55–1.5 s | 1.5–3 s | two short blinks (0.32–0.55 s) with a gap ≤ 0.7 s |
| Wink | left eye 0.25–1.5 s | right eye | both eyes 0.55–1.5 s |
| Panel | choose the action on the panel by gaze, confirm with a long blink | | |
| Dwell | hold the gaze within 60 px for 0.3–3 s (1 s default) | via panel | via panel |

## 4. Interface

Real application windows captured on Linux with a 1920×1080 virtual display; a synthetic frame source replaced the camera and a recording backend replaced the system mouse. All 45 screenshots with Russian captions are in the [gallery](docs/screenshots/README.md).

| | |
|:---:|:---:|
| <img src="docs/screenshots/01_home_uncalibrated.png" width="430" alt="Home page"><br>Home page: camera, face, eyes, profile status | <img src="docs/screenshots/06_calib_points.png" width="430" alt="Gaze calibration"><br>Gaze calibration: large target and fixation progress |
| <img src="docs/screenshots/09_calib_results.png" width="430" alt="Calibration results"><br>Calibration results: metrics, error map, recommendations | <img src="docs/screenshots/13_control_screen.png" width="430" alt="Active control"><br>Active control: gaze indicator and action panel |
| <img src="docs/screenshots/22_keyboard.png" width="430" alt="On-screen keyboard"><br>On-screen keyboard with word suggestions | <img src="docs/screenshots/30_protocol_accuracy_result.png" width="430" alt="Accuracy protocol"><br>Accuracy protocol result (synthetic source) |

Animations (**simulation** — the gaze comes from the synthetic source, not from a person): [calibration](docs/assets/animations/01_calibration.gif), [target selection](docs/assets/animations/02_demo_targets.gif), [typing](docs/assets/animations/03_keyboard.gif), [drawing](docs/assets/animations/04_drawing.gif), [magnifier](docs/assets/animations/05_magnifier.gif), [accuracy protocol](docs/assets/animations/06_accuracy_protocol.gif).

## 5. Mathematical model

Equation numbers match section 6 of the [Russian README](README.md#6-математическая-модель-и-алгоритмы); the full derivation is in [docs/mathematical_model_ru.md](docs/mathematical_model_ru.md).

* **Eye features** (`vision/eye.py:_measure_eye`): with eye corners $p_L, p_R$, width $w = \lVert p_R - p_L\rVert$, axis $e_x = (p_R - p_L)/w$ and normal $e_y$, the iris centre $p_I$ gives $g_x = (p_I - p_L)^\top e_x / w$ (6.2) and $g_y = (p_I - m)^\top e_y / w$ (6.3); eyelid opening $r = h/w$ (6.5); EAR as in Soukupová and Čech (6.6).
* **Head pose** (`vision/head_pose.py`): yaw, pitch, roll from face axes (6.8); relative position and scale $t_x, t_y, s$ (6.9).
* **Feature set C** (default): $z_C = (g_x, g_y, r, \Delta\text{yaw}, \Delta\text{pitch}, \Delta\text{roll}, \Delta t_x, \Delta t_y, \Delta \ln s)$ (6.10), normalised by fixed scales (6.11).
* **Regression** (`gaze/models.py`): $\hat Y = \Phi(\tilde z) W$ (6.12); ridge $W = (\Phi^\top\Phi + \alpha n I')^{-1}\Phi^\top Y$ (6.13); quadratic polynomial (6.14); RBF on residuals (6.15).
* **Model selection**: leave-one-calibration-point-out cross-validation (6.16); a more complex model replaces a simpler one only if its CV error is at least 3 % lower (6.17).
* **Calibration**: fixation stability test (6.18), MAD outlier removal (6.19), pose confidence outside the calibrated range (6.20).
* **Filtering** (`filtering.py`): EMA (6.21), One Euro $f_c = f_{c,\min} + \beta |\dot{\hat x}|$ (6.22; Casiez et al., 2012), constant-velocity Kalman (6.23), stabiliser with jump confirmation and I-VT saccade test (6.24).
* **Gestures** (`gestures/blink.py`): normalised opening $o = (\text{EAR} - E_c)/(E_o - E_c)$ with hysteresis (6.25), duration classes (6.26), dwell (6.27).
* **Metrics**: hit rate with Wilson interval (6.28), false-activation rate with exact Poisson (Garwood) interval (6.29).

## 6. Architecture

<p align="center"><img src="docs/assets/diagrams/01_system_structure.svg" width="860" alt="System structure"></p>

The capture thread keeps only the latest frame; the processing pipeline (`GazeEngine`) does not depend on Qt and runs in its own thread; the Qt UI only reads state snapshots and posts commands; the global emergency key has its own thread. Packages: `vision` (camera, MediaPipe, eye geometry, head pose, quality), `gaze` (features, models, calibration), `filtering.py`, `gestures`, `control` (Win32 `SendInput`, X11 XTest, ydotool, recording backend), `safety.py`, `research`, `ui`, `simulation.py`. Details: [docs/architecture_ru.md](docs/architecture_ru.md), developer guide: [docs/developer_guide_ru.md](docs/developer_guide_ru.md).

## 7. Computational experiments

**Method.** No human or real-camera trials were run. A geometric user simulator (`gazemouse/simulation.py`) produces the same 478 landmarks as MediaPipe from a 3D head-and-eye model with individual parameters (kappa angle, eye size, interpupillary distance, eyelid behaviour, landmark noise, head sway, camera 640×480 or 1280×720, 15.6″ or 23.8″ monitor), saccade latency 180–250 ms and blinks of controlled duration and depth. The program's own feature, calibration, regression, filter and gesture code processes these landmarks. **Landmarks bypass the MediaPipe detector**, so detector errors, lighting, glasses and real facial diversity are not modelled. Each study uses 30 subjects (seeds 100–129); parameters were tuned only on 10 separate subjects (seeds 500–509); the subject is the unit of analysis; intervals are subject-level bootstrap; paired comparisons use the Wilcoxon signed-rank test with Holm correction; false-activation rates use exact Poisson intervals. In total <!--n:runs_total-->27559 result rows (subject × condition) were computed in about <!--n:time_total_min-->50 min on 2 CPU cores.

| | |
|:---:|:---:|
| <img src="docs/assets/figures/accuracy/fig06_hit_vs_radius.png" width="430" alt="Hit rate vs radius"><br>**Fig. 6.** Hit rate vs target radius, 9 points. *Computational experiment. Synthetic data.* | <img src="docs/assets/figures/head_pose/fig21_yaw_sweep.png" width="430" alt="Head yaw"><br>**Fig. 21.** Error vs head yaw for feature sets A, B, C. *Computational experiment. Synthetic data.* |
| <img src="docs/assets/figures/filtering/fig38b_lag_decomposition.png" width="430" alt="Latency decomposition"><br>**Fig. 38b.** Where the ≈ 400 ms latency comes from: ≈ 300 ms is the simulated eye itself. *Computational experiment. Synthetic data.* | <img src="docs/assets/figures/blink/fig44_schemes.png" width="430" alt="Gesture schemes"><br>**Fig. 44.** Recall and false activations of the gesture schemes. *Computational experiment. Synthetic data.* |
| <img src="docs/assets/figures/ablation/figA2_leave_one_out.png" width="430" alt="Ablation"><br>**Fig. A2.** Leave-one-component-out ablation (Holm-corrected p). *Computational experiment. Synthetic data.* | <img src="docs/assets/figures/performance/fig47_stages.png" width="430" alt="Stage timing"><br>**Fig. 47.** Per-stage processing time, 1280×720. *Measurement; synthetic input frames, MediaPipe excluded.* |

**Table 4.** Model families, 9-point calibration (median over subjects)

| Model | Test error, px | Error with displaced head, px | Selected by automatic selection, % |
|---|---|---|---|
| Linear | <!--n:fam_linear_9-->39.0 | <!--n:fam_linear_9_moved-->111.2 | <!--n:sel_linear-->29.5 |
| Ridge | <!--n:fam_ridge_9-->34.8 | <!--n:fam_ridge_9_moved-->79.3 | <!--n:sel_ridge-->54.5 |
| Quadratic polynomial | <!--n:fam_poly2_9-->29.6 | <!--n:fam_poly2_9_moved-->95.0 | <!--n:sel_poly2-->0.0 |
| RBF | <!--n:fam_rbf_9-->68.3 | <!--n:fam_rbf_9_moved-->80.5 | <!--n:sel_rbf-->15.9 |
| Automatic selection (program) | <!--n:fam_auto_9-->34.8 | <!--n:fam_auto_9_moved-->79.5 | — |

*Computational experiment. Synthetic data.*

**Table 5.** Filters with the fixation stabiliser (median over subjects)

| Filter | Jitter, px | lag90, ms | Overshoot, % |
|---|---|---|---|
| None | <!--n:flt_none_jitter-->100.5 | <!--n:flt_none_lag90-->366.7 | <!--n:flt_none_overshoot-->18.6 |
| EMA | <!--n:flt_ema_jitter-->39.9 | <!--n:flt_ema_lag90-->566.7 | <!--n:flt_ema_overshoot-->4.2 |
| Adaptive EMA | <!--n:flt_adaptive_ema_jitter-->74.8 | <!--n:flt_adaptive_ema_lag90-->366.7 | <!--n:flt_adaptive_ema_overshoot-->12.4 |
| **One Euro (default)** | <!--n:flt_one_euro_jitter-->38.6 | <!--n:flt_one_euro_lag90-->466.7 | <!--n:flt_one_euro_overshoot-->5.8 |
| Kalman | <!--n:flt_kalman_jitter-->63.0 | <!--n:flt_kalman_lag90-->433.3 | <!--n:flt_kalman_overshoot-->17.3 |

*Computational experiment. Synthetic data.* About 300 ms of the cursor latency is the simulated eye's own saccade latency; the program adds about 170 ms (≈ 100 ms One Euro, ≈ 70 ms jump confirmation).

All 67 figures with data sources, observation counts and limitations: [docs/experimental_results.md](docs/experimental_results.md) (Russian); interactive charts: [docs/interactive_report.html](docs/interactive_report.html).

## 8. Comparison with existing solutions

Based only on official sources and publications; no measurements of other software were made, so **no accuracy comparison is given**.

| Solution | Sensor | Purpose | OS pointer control | License |
|---|---|---|---|---|
| **Gaze Mouse 2.0** | ordinary webcam | gaze and blink computer control, research | yes (Windows untested, Linux X11) | MIT |
| Tobii Dynavox PCEye + TD Control | dedicated infrared eye tracker | Windows control by gaze for people with CP, ALS/MND, spinal cord injury | yes, Windows | commercial ([tobiidynavox.com](https://www.tobiidynavox.com/pages/pceye)) |
| GazePointer | ordinary webcam | moving the pointer with the eyes | yes, Windows | free ([SourceForge](https://sourceforge.net/projects/gazepointer/)) |
| WebGazer.js | webcam in the browser | gaze on a web page, self-calibration from clicks | no | GPLv3 / LGPLv3 for small companies; maintenance ended ([webgazer.cs.brown.edu](https://webgazer.cs.brown.edu/)) |
| OpenFace 2.0 | webcam | research toolkit: landmarks, head pose, gaze, action units | no | free for research, separate commercial license |
| MediaPipe Face Landmarker | webcam | developer library: 478 landmarks, blendshapes, pose matrix | no | Apache 2.0 |
| Enable Viacam | webcam | pointer control by **head movement** | yes | GPL v3 ([eviacam.sourceforge.net](https://eviacam.sourceforge.net/)) |

## 9. Limitations

No trials with people or a real camera; landmarks in simulation bypass MediaPipe; eye resolution of 25–50 px in the image limits accuracy; head translation, roll and distance changes are compensated poorly; automatic model selection can hurt under head motion; about 300 ms of latency is the eye itself; dwell clicks produce false activations while viewing; Windows behaviour is untested; Wayland is not supported for pointer control. Details: [docs/limitations.md](docs/limitations.md) (Russian).

## 10. Reproducibility and tests

```bash
pip install -r requirements-dev.txt
python tools/reproduce_experiments.py --full     # tables → benchmarks/results/studies/
python tools/generate_figures.py --all           # figures → docs/assets/figures/, benchmarks/figures/
python tools/build_interactive_report.py         # docs/interactive_report.html
python tools/build_results_doc.py                # docs/experimental_results.md
python tools/validate_readme.py --report         # check README numbers against data
python -m pytest -q                              # automated tests
```

Or `./run_experiments.sh` (Linux) / `run_experiments.bat` (Windows, untested). Every number on this page marked `<!--n:key-->` in the source is checked against `benchmarks/statistics/readme_numbers.json`. CI for `ubuntu-latest` and `windows-latest` is configured in `.github/workflows/ci.yml` but has not run yet because the branch has not been published.

## 11. Privacy and safety

Face and eye images, gaze coordinates and typed text are processed only on the user's computer and never transmitted; no video is recorded. Research data are stored only after participant consent, anonymised, outside the repository. The repository contains no videos, face images, profiles, calibrations or logs. Pointer control starts only after explicit activation, calibration and a countdown, and stops on F9, the Stop button, a 3-second eye closure, face loss, a second face, an out-of-range head pose or physical mouse use.

## 12. References

Hansen and Ji 2010 (TPAMI 32(3):478–500); Zhang et al. 2015 (CVPR); Krafka et al. 2016 (CVPR); Papoutsaki et al. 2016 (IJCAI); Kartynnik et al. 2019 (arXiv:1907.06724); Ablavatski et al. 2020 (arXiv:2006.11341); Lugaresi et al. 2019 (arXiv:1906.08172); Baltrušaitis et al. 2018 (IEEE FG); Murphy-Chutorian and Trivedi 2009 (TPAMI 31(4)); Soukupová and Čech 2016 (CVWW); Casiez, Roussel and Vogel 2012 (CHI, doi:10.1145/2207676.2208639); Kalman 1960 (J. Basic Eng. 82(1)); Salvucci and Goldberg 2000 (ETRA); Jacob 1990 (CHI); Majaranta and Räihä 2002 (ETRA); Feit et al. 2017 (CHI); Hoerl and Kennard 1970 (Technometrics 12(1)); Holm 1979 (Scand. J. Statist. 6(2)). Full list with links: [docs/references_ru.md](docs/references_ru.md).

## 13. Authorship and license

Author — Ulyan V. Belkin, School of Engineering, GUAP. Project initiator — Cognitive Research Laboratory of the GUAP School of Engineering. License — MIT ([LICENSE](LICENSE)); third-party licenses — [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Gaze Mouse is not a medical device.
