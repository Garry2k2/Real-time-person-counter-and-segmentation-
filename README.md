# Conclave Vision: live people segmentation and counting

A real-time computer vision system for the business conclave. One camera watches the entrance or the hall, and a big screen shows:

- every person **segmented** (outlined and filled with a colour): **blue** for male, **pink** for female, **grey** while the model is still unsure
- a **number badge on each person's head** (1, 2, 3, …) that stays with them while they are in the room
- an optional **estimated age** under each number (`main.py`). Use `main_no_age.py` for head count + male / female only
- a **live counter panel** in the top-right corner: people in the room, a male / female / unknown split bar with counts and percentages, entered / exited totals if the door line is on, a clock and FPS

```
┌──────────────────────────────────────────────────────────────────┐
│                                       ╭───────────────────────╮  │
│     (1)          (2)                  │ BUSINESS CONCLAVE ●LIVE│  │
│    ~34 yrs      ~28 yrs               │ ──                    │  │
│   ▓▓▓▓▓▓▓      ░░░░░░░                │ 12                    │  │
│   ▓ blue ▓     ░ pink ░      (3)      │ PEOPLE IN THE ROOM    │  │
│   ▓▓▓▓▓▓▓      ░░░░░░░      ▒grey▒    │ ██████████▓▓▓▓▓▓░░░   │  │
│                                       │ ●MALE  ●FEMALE ●UNKN. │  │
│  (age labels only with main.py)       │ 6 50%  4 33%   2 17%  │  │
│                                       │ ───────────────────── │  │
│                                       │ 10:11:30       28 FPS │  │
│                                       ╰───────────────────────╯  │
└──────────────────────────────────────────────────────────────────┘
```

The panel is a dark rounded card with a soft shadow and a pulsing **LIVE** dot. Numbers use **Bahnschrift** (a DIN-style signage font) and labels use **Segoe UI**. Both come with Windows 10/11.

---

## 1. Model choice: why YOLO11-seg + ByteTrack instead of SAM

SAM (Segment Anything, Meta) is an excellent model, but it is not the best fit here. First, a correction: SAM was trained on the SA-1B dataset, which holds **about 1.1 billion masks on 11 million images**. Its largest version has about **640 million parameters**, not 5 billion.

| Need for this project | SAM / SAM 2 / SAM 3 | YOLO11-seg + ByteTrack (chosen) |
|---|---|---|
| Find *people* automatically | SAM 1/2 need a prompt (point or box) for each object and do not know what a "person" is. SAM 3 accepts a text prompt ("person") but is a large model | Detects the class *person* directly |
| Real-time on a laptop GPU (RTX A2000 8 GB) | Heavy image encoder. Real time needs a server-class GPU | Roughly 25–40 FPS with `yolo11s-seg` in FP16 |
| Stable ID per person across frames | SAM 2/3 can track, but at high compute cost | ByteTrack: fast, accurate, built into Ultralytics |
| Mask quality | Best in class | Good enough for a coloured overlay on a screen |
| Effort to set up | High (prompting pipeline, extra detector) | `pip install ultralytics`. Weights download automatically |

**Recommendation:** use YOLO11-seg (one network gives detection and masks) with ByteTrack for tracking. It is the standard choice for real-time people counting. Change `detector.weights` to pick a size:

| Weights | Speed | Accuracy | When to use |
|---|---|---|---|
| `yolo11n-seg.pt` | fastest | good | CPU-only machine, or FPS too low |
| `yolo11s-seg.pt` | fast | better | **default** for the RTX A2000 |
| `yolo11m-seg.pt` | medium | best | crowded hall, powerful desktop GPU |

---

## 2. How it works

```
 Camera (USB / RTSP CCTV / video file)
        │   newest frame only (no lag build-up)
        ▼
 PersonSegmenter ── YOLO11-seg ──► person boxes + mask polygons
        │           ByteTrack  ──► stable internal track ID per person
        ▼
 IdManager ──────────────────────► short display numbers 1..N (see section 3)
        │
        ├──► AttributeWorker (background thread, every Nth frame)
        │       InsightFace: face detector + gender/age network
        │       faces matched to people ─► AttributeStore (voting over time)
        │
        ├──► LineCounter (optional) ───► entered / exited at the door
        ▼
 Renderer ── coloured masks + number badges + counter panel ──► big screen
```

---

## 3. Numbering: which scenario?

| | **A. Reuse the freed number** (default, `reuse_lowest`) | **B. Shift numbers down** (`compact`) |
|---|---|---|
| #7 leaves the room | 7 becomes free | #8→7, #9→8, #10→9 |
| Next person arrives | gets **7** (the lowest free number) | gets **10** |
| Numbers of people still inside | **never change** | can change at any moment |
| On the big screen | calm and readable | badges keep changing on people who did nothing |
| Highest number shown | always equals or exceeds the head count, with gaps filled first | always equals the head count |

**Recommendation: scenario A (`reuse_lowest`).** A number on someone's head is only useful if it stays the same: guests will look for "their" number on the screen. In a busy hall, scenario B would renumber many people every time someone walks out, and the screen would flicker. The **counter panel always shows the true head count** either way, so nothing is lost. Both strategies are built in. Switch with one line in `config.yaml`:

```yaml
ids:
  strategy: reuse_lowest   # or: compact
  release_after_seconds: 1.5
```

**Grace period:** a number is freed only after the person has been missing for `release_after_seconds`. Without it, a person briefly hidden behind someone else would lose their number and get a new one. Because of this, a person who leaves and a newcomer who walks in within the same 1.5 s will not swap numbers: the newcomer gets the next free number.

---

## 4. Male / female and age: what the system uses

### Parameters used

Gender and age come **only from the face**. A neural network (InsightFace `genderage`, trained on large labelled face datasets) looks at the face crop and outputs:

- a **gender** class (male / female)
- an **apparent age** in years

The network learns its own facial cues from the training data, such as face shape, jaw and brow structure, facial hair, and skin texture. Nobody writes these rules by hand.

**Not used:** hair length, clothing, height or body shape. These are unreliable (long-haired men, suits on everyone at a business event) and would give wrong colours.

### How the result is stabilised

One frame can be wrong (blur, head turned, backlight), so the system votes over time:

1. Face analysis runs every `every_n_frames` frames in a background thread, so the video never slows down.
2. Each face is matched to the person whose box contains it.
3. Faces smaller than `min_face_size` px or with low detector confidence are ignored.
4. A colour is shown only after **`min_votes` observations** and only when the vote is clearly one-sided (**`decision_margin`**). Until then the person is **grey ("unknown")**.
5. Age is the **median** of recent estimates, shown as `~34 yrs`.

### What to expect

- Gender: with a clearly visible, well-lit frontal face, these models are usually correct about 90–95% of the time. Accuracy drops with side views, masks, caps and poor light.
- Age: an **estimate of apparent age**, typically within about ±5–8 years. Present it as fun ("~34 yrs"), never as fact.
- The model predicts **appearance**, not a person's actual gender identity. Some people will be shown in the "wrong" colour. Consider a light-hearted note on screen ("AI estimate").

### The camera angle matters

A camera looking **straight down** (classic ceiling CCTV) sees the tops of heads, not faces. Segmentation and counting still work well from there, but **gender and age cannot be estimated**: everyone would stay grey. See section 5.

---

## 5. Camera placement

| Goal | Placement |
|---|---|
| Counting only | Straight down from the ceiling. Set `label_anchor: center` and `line.anchor: center` |
| Counting + gender + age (**recommended**) | 2.5–3 m high, **tilted 30–45° down**, facing the entrance so people walk *towards* the camera. Keep `label_anchor: top` |
| Entered / exited totals | Same angled camera. Enable `line` and place it across the doorway |

Tips:
- Avoid pointing at bright windows or glass doors (backlight hides faces).
- 1080p or 720p at 25–30 FPS is plenty. Faces should be at least about 40 px wide in the image.
- For an IP/CCTV camera, use its RTSP sub-stream (usually 720p) for lower latency.
- Do a test run at the venue with a few colleagues and adjust `conf`, `min_face_size` and the line position.

---

## 6. Requirements

**Hardware**
- NVIDIA GPU with 4 GB+ VRAM (tested on an RTX 2000 Ada; target RTX A2000 8 GB laptop). CPU-only works, but at a few FPS
- USB webcam, or an IP/CCTV camera with an RTSP stream
- HDMI output to the big screen / projector

**Software**
- Windows 10/11 (tested on Windows 11) or Ubuntu 20.04+
- **Python 3.11**. All packages are pinned for 3.11, and newer Pythons may not have matching PyTorch / InsightFace builds
- An NVIDIA driver that supports **CUDA 12.4 or newer** (check with `nvidia-smi`). The CUDA toolkit itself is *not* needed: PyTorch brings its own CUDA files, and ONNX Runtime reuses them
- No C++ Build Tools needed: `insightface==2.1` installs as a ready-made wheel

**Tested package versions** (all pinned in [requirements.txt](requirements.txt)):

| Package | Version | Used for |
|---|---|---|
| torch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 | runs YOLO on the GPU (CUDA 12.4) |
| ultralytics | 8.4.234 | YOLO11-seg + ByteTrack |
| lap | 0.5.14 | ByteTrack matching (would otherwise be auto-installed on first run) |
| opencv-python | 4.11.0.86 | camera, video, masks, window |
| numpy | 1.26.4 | arrays (stay on 1.x) |
| pillow | 13.0.0 | TrueType fonts in the counter panel |
| PyYAML | 6.0.4 | reads `config.yaml` |
| insightface | 2.1 | face detection + gender/age |
| onnxruntime-gpu | 1.23.2 | runs InsightFace on the GPU. **Must be 1.23.x**: 1.24+ is built for CUDA 13 and does not load next to PyTorch cu124 |
| onnx / protobuf | 1.22.0 / 4.25.9 | needed by insightface. Newer onnx needs protobuf 6+ |
| scipy / scikit-image | 1.17.1 / 0.26.0 | needed by insightface |

---

## 7. Installation

### Windows: one command

```powershell
# 1. Create and activate a Python 3.11 environment (conda or venv)
conda create -n conclave python=3.11 -y
conda activate conclave
#   or:  py -3.11 -m venv .venv  ;  .\.venv\Scripts\Activate.ps1

# 2. Install everything, check the GPU and download the models
install.bat
```

[install.bat](install.bat) does, in order:
1. upgrades pip (old pip versions crash with `BadMetadata` on the PyTorch download)
2. `pip install -r requirements.txt` (PyTorch alone is about 2.5 GB)
3. replaces the CPU-only `onnxruntime` that insightface pulls in with `onnxruntime-gpu==1.23.2` (see below)
4. runs [check_install.py](check_install.py)`--download`: checks every package, the GPU for PyTorch and ONNX Runtime and the fonts, then downloads the YOLO weights and the InsightFace `buffalo_l` pack

It ends with `All good.` when everything works.

### By hand (any OS)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip uninstall -y onnxruntime onnxruntime-gpu
pip install --no-deps onnxruntime-gpu==1.23.2
python check_install.py --download
```

**Why the two onnxruntime lines?** `insightface` depends on the CPU-only `onnxruntime` package. It installs into the same folder as `onnxruntime-gpu` and overwrites it, so face analysis would silently run on the CPU. A requirements file cannot say "use the GPU build instead", so it is fixed after the install. If this ever happens again, the app logs `Face gender analysis is running on the CPU, not the GPU` at start-up.

**No NVIDIA GPU:** in `requirements.txt`, change the two torch lines to `torch==2.6.0` and `torchvision==0.21.0` and skip the onnxruntime lines. Then run with `--device cpu` (or set `device: cpu` and `gpu_id: -1` in `config.yaml`).

### Models

| Model | Size | Where it is stored |
|---|---|---|
| `yolo11s-seg.pt` (YOLO11 segmentation) | 20 MB | the project folder (already included) |
| InsightFace `buffalo_l` (face detector + gender/age) | about 300 MB | `%USERPROFILE%\.insightface\models` (`~/.insightface/models`), outside the project folder |

`python check_install.py --download` downloads both. Otherwise they download on the first run. **Do this with internet before the event.**

### Moving the project to another PC

1. Copy the whole `segmentation` folder. `__pycache__` folders can be left out.
2. Install Python 3.11 and the NVIDIA driver, then follow the steps above (`install.bat`).
3. Optional, for a PC without internet: also copy `%USERPROFILE%\.insightface\models\buffalo_l` from this PC to the same place on the new PC. PyTorch and the packages still have to be installed with internet, or from a pip wheel cache.

If InsightFace will not install, you can still run everything except gender and age:
`python main.py --no-attributes` (everyone is grey, and numbering and counting work as normal).

---

## 8. Running

There are two launchers. They take the same options and show the same screen, except for age:

| Launcher | Shows |
|---|---|
| `python main.py` | head count + male / female + estimated age under each number (if `show_age: true`) |
| `python main_no_age.py` | head count + male / female only. Age is always hidden, whatever `config.yaml` says |

```powershell
python main_no_age.py --source 0                   # webcam 0, no age
python main.py                                     # camera from config.yaml, with age
python main.py --fullscreen                        # for the big screen
python main.py --source "rtsp://user:pass@192.168.1.50:554/stream1"
python main.py --source test_video.mp4 --save annotated.mp4
python main.py --weights yolo11n-seg.pt            # faster model
python main.py --no-attributes                     # skip gender/age (main_no_age.py: --no-gender)
python main.py --device cpu                        # no GPU
```

With a conda environment that is not activated, call its Python directly, e.g.
`& 'C:\Users\<you>\.conda\envs\gesture\python.exe' main_no_age.py --source 0`.

### Using an external USB camera

1. Plug the camera in (a USB 3.0 port if it has a blue connector) and close Teams, Zoom or the Windows Camera app, which can lock it.
2. Find its number. This opens each camera in turn, labelled with its number:
   ```powershell
   python main.py --list-cameras
   ```
   On a laptop, `0` is usually t he built-in webcam and `1` the USB camera.
3. Put that number in `config.yaml` (`camera: source: 1`), or pass it once with `python main.py --source 1`.
4. The log line `Camera 1 opened at 1280x720, 30 FPS` confirms what the camera actually delivers. If you see a lower resolution or about 5–10 FPS, keep `fourcc: MJPG` (the default). Most USB cameras need this compressed mode to send 720p/1080p at 30 FPS.

For a long cable run from the ceiling to the laptop, use an **active (powered) USB extension cable**. Passive USB cables are unreliable beyond about 5 m. For longer distances, an IP/CCTV camera over a network cable (RTSP) is the better choice.

**Keys** (click the video window first):

| Key | Action |
|---|---|
| `f` | toggle fullscreen |
| `r` | reset all numbers and counters (e.g. before the event starts) |
| `q` / `Esc` | quit |

---

## 9. Configuration (`config.yaml`)

All settings live in [config.yaml](config.yaml). Every option is documented with its default in [conclave_vision/config.py](conclave_vision/config.py). A misspelt key raises a clear error instead of being silently ignored.

| Section | Most useful keys |
|---|---|
| `camera` | `source` (index / RTSP / file), `width`, `height`, `flip_horizontal` |
| `detector` | `weights`, `device`, `conf` (raise if chairs or posters get detected, lower if people are missed), `imgsz` |
| `ids` | `strategy` (`reuse_lowest` / `compact`), `release_after_seconds` |
| `attributes` | `enabled`, `estimate_age`, `every_n_frames`, `min_face_size`, `min_votes`, `decision_margin` |
| `line` | `enabled`, `start`, `end` (0–1 fractions of width/height), `invert`, `anchor` |
| `display` | `title`, `fullscreen`, `mask_alpha`, `label_anchor`, `show_age`, `color_male`, `color_female`, `color_unknown` |

> Colours are in **BGR** order (OpenCV), e.g. pure blue = `[255, 0, 0]`.

**Door line:** coordinates are fractions of the frame. `start: [0.0, 0.55]`, `end: [1.0, 0.55]` is a horizontal line 55% of the way down. With that line, walking from the top of the image to the bottom counts as **IN**. If it is the other way round at your door, set `invert: true`.

---

## 10. Project structure: where to change what

```
segmentation/
├── main.py                     # entry point + command-line options (with age)
├── main_no_age.py              # same, but head count + male / female only (no age)
├── main copy.py                # backup of main.py
├── config.yaml                 # all settings for the event
├── requirements.txt            # pinned package versions (see section 6)
├── install.bat                 # one-step Windows install (section 7)
├── check_install.py            # checks packages / GPU / fonts, --download fetches the models
├── yolo11s-seg.pt              # YOLO11 segmentation weights
├── README.md
├── conclave_vision/
│   ├── config.py               # typed settings with defaults & docs
│   ├── camera.py               # webcam / RTSP / file input, lag-free threaded reader
│   ├── segmenter.py            # YOLO11-seg + ByteTrack → PersonDetection list
│   ├── id_manager.py           # display numbers: reuse_lowest / compact + grace period
│   ├── attributes.py           # face → gender/age, background worker, voting store
│   ├── line_counter.py         # optional door line: entered / exited
│   ├── renderer.py             # masks, number badges, counter panel (all visuals, TrueType fonts)
│   ├── renderer_backup.py      # the previous, plain OpenCV renderer (not used)
│   └── app.py                  # main loop wiring everything together, keyboard
└── tests/
    └── test_logic.py           # unit tests for numbering, line counting, voting
```

| I want to… | Edit |
|---|---|
| change colours, title, badge size, panel layout | `renderer.py` / `display` in `config.yaml` |
| change the panel's accent / background colours or fonts | the constants (`ACCENT`, `PANEL_FILL`, …) and `FONT_ROLES` at the top of `renderer.py` |
| go back to the old, plain counter panel | copy `renderer_backup.py` over `renderer.py` |
| change how numbers are assigned | `id_manager.py` |
| use a different segmentation model (e.g. SAM 2 / SAM 3) | `segmenter.py`: return the same `PersonDetection` list and nothing else needs to change |
| use a different gender/age model | `FaceAnalyzer` in `attributes.py`: return `FaceObservation`s |
| add CSV logging of counts per minute | `ConclaveApp.process()` in `app.py` (the `stats` object has every number) |
| use a second camera | run a second `main.py --config other.yaml` |

---

## 11. Testing

The logic tests need no camera, GPU or models:

```powershell
python -m unittest discover tests -v
```

They cover: numbers 1–10, a freed number going to the next arrival, the grace period during occlusion, shifting in `compact` mode, line crossings in/out, and gender voting thresholds.

For an end-to-end test without a camera, record a short phone video of people walking through a door and run `python main.py --source that_video.mp4`.

---

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| Low FPS | `--weights yolo11n-seg.pt`, `imgsz: 480`, `every_n_frames: 5`. Check that `torch.cuda.is_available()` is `True` |
| Everyone stays grey | Faces too small or not visible: tilt the camera, move it closer, lower `min_face_size`, check the lighting |
| Colour flips back and forth | Raise `min_votes` (e.g. 5) and `decision_margin` (e.g. 0.5) |
| Number changes when people cross each other | Raise `release_after_seconds`. Try `tracker: botsort.yaml` |
| Count too high (ghosts) | Raise `detector.conf` to 0.5 |
| RTSP video lags behind | Use the camera's sub-stream. The reader already drops old frames |
| `insightface` install fails | Use Python 3.11 with `insightface==2.1` (a ready-made wheel), or run with `--no-attributes` |
| `ModuleNotFoundError: No module named 'yaml'` (or `torch`, `ultralytics`, …) | The packages are not installed in the Python you are running. Run `install.bat` / `pip install -r requirements.txt` with that same Python |
| `BadMetadata ... invalid metadata entry 'name'` while installing PyTorch | Old pip bug: `python -m pip install --upgrade pip`, then install again |
| `Failed to load cublasLt64_13.dll` / `onnxruntime-gpu is built with CUDA 13.x` | onnxruntime-gpu is too new: `pip uninstall -y onnxruntime onnxruntime-gpu` then `pip install --no-deps onnxruntime-gpu==1.23.2` |
| Log says `Face gender analysis is running on the CPU` | The CPU-only `onnxruntime` overwrote the GPU build. Same fix as the line above |
| `'half' is deprecated ... Use 'quantize'` repeated every frame | Already fixed in `segmenter.py` (uses `quantize=16` on new Ultralytics). Update the project files |
| pip warns `mediapipe requires protobuf<5` | Keep `protobuf==4.25.9` as pinned. Only relevant if mediapipe is in the same environment |
| `Could not open video source: 1` | No camera with that number. Run `python main.py --list-cameras`, then use the number it shows (`--source 0` or `camera: source:` in `config.yaml`) |
| Webcam will not open | Run `python main.py --list-cameras` and use the number it shows. Close Teams/Zoom, which may be holding the camera |
| Counter panel uses a plain font | Bahnschrift / Segoe UI not found (non-Windows PC). `python check_install.py` shows which font is used. Add another font to `FONT_ROLES` in `renderer.py` |
| USB camera only gives 5–10 FPS or low resolution | Keep `fourcc: MJPG`, use a USB 3.0 port, avoid unpowered USB hubs |
| Windows asks for camera permission / black image | Settings → Privacy & security → Camera → allow "Let desktop apps access your camera" |

---

## 13. Privacy, consent and licensing

**Privacy.** Showing people's faces with gender and age on a public screen is processing of personal data in most jurisdictions (e.g. GDPR in the EU, the DPDP Act in India).
- Put up a **visible notice** at the entrance ("This area uses an AI camera display. Gender and age shown are automatic estimates. No images are stored.").
- The system **stores nothing** by default. Do not use `--save` at the live event unless attendees have been informed.
- Provide a way to opt out (e.g. a zone outside the camera's view), and consider turning off age (`python main_no_age.py`, or `estimate_age: false`), which some guests may find sensitive.

**Licences: check these before the event.**
- **Ultralytics YOLO11** is AGPL-3.0. Internal use is generally fine. Distributing it inside a commercial product needs an Ultralytics Enterprise licence.
- **InsightFace pretrained models (`buffalo_l`)** are released for **non-commercial research use only**. A corporate event may count as commercial use. Either obtain a commercial licence from InsightFace, or replace `FaceAnalyzer` in `attributes.py` with a commercially licensed gender/age model (the interface is a single `analyze()` method).

---

## 14. Event-day checklist

- [ ] `python check_install.py --download` ends with `All good.` (packages, GPU and models ready)
- [ ] Camera mounted at an angle facing the entrance, no backlight
- [ ] Test with 3–5 colleagues: numbers, colours and counter look right
- [ ] Door line position and IN/OUT direction verified (if used)
- [ ] Privacy notice placed at the entrance
- [ ] Laptop on mains power, high-performance power plan, sleep disabled
- [ ] Press `r` just before doors open to start counting from zero
- [ ] `python main.py --fullscreen` (or `python main_no_age.py --fullscreen`) on the big screen

---

## 15. Change log

**2026-12-12: setup fixes, no-age launcher, new counter panel**

Code
- `main_no_age.py` (new): same app with age always hidden. Head count + male / female only; `--no-gender` for head count only.
- `conclave_vision/renderer.py`: redesigned counter panel (dark rounded card, shadow, LIVE indicator, big headcount, gender split bar with percentages, entered / exited with arrows, clock + FPS). TrueType fonts via Pillow (Bahnschrift + Segoe UI) for the panel, badge numbers and age labels. The panel is only redrawn when a number changes or once a second, so it costs about 4 ms per 720p frame. The old renderer is kept as `renderer_backup.py`.
- `conclave_vision/segmenter.py`: uses `quantize=16` instead of the deprecated `half=True` on Ultralytics 8.4+ (stops the per-frame warning), and still uses `half` on older versions.
- `conclave_vision/camera.py`: `--list-cameras` no longer crashes (`NULL window`) when a preview window was closed with the X button.
- `conclave_vision/attributes.py`: logs a warning when face analysis falls back to the CPU instead of the GPU.
- `config.yaml`: `camera.source` is `0`, the only camera found on the test PC (`1` gave `Could not open video source: 1`).

Setup
- `requirements.txt`: every package pinned to the tested version. PyTorch cu124 comes through `--extra-index-url`. Added `lap` and `pillow`. `onnxruntime-gpu` pinned to 1.23.2 (CUDA 12), `onnx` 1.22.0 / `protobuf` 4.25.9.
- `install.bat` (new): one-step install including the onnxruntime GPU fix.
- `check_install.py` (new): checks packages, GPU (PyTorch + ONNX Runtime), fonts. `--download` fetches the models.

Installed in the `gesture` conda environment (Python 3.11.18): `pip` 26.3.1, `PyYAML` 6.0.4, `torch` 2.6.0+cu124, `torchvision` 0.21.0+cu124, `ultralytics` 8.4.234, `insightface` 2.1, `onnxruntime-gpu` 1.23.2 (after removing CPU `onnxruntime` and the CUDA 13 `onnxruntime-gpu` 1.32.0), `onnx` 1.22.0, `protobuf` 4.25.9 (back from 7.x, for mediapipe), `scikit-image` 0.26.0 and their dependencies. Downloaded models: `yolo11s-seg.pt`, InsightFace `buffalo_l`.
