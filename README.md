# DefectVision

Finds surface defects on photos of metal parts, outlines them, measures them in millimetres,
grades how serious they are, and writes the inspection report. Everything runs on your own computer or
phone: photos are not sent anywhere.

## Get it

Download from the [latest release](https://github.com/AeintKyiPyarSoe/DefectVision/releases/latest):

| File | For |
|---|---|
| `...-windows-x64-setup.exe` | Windows 10 or 11, installed. No administrator needed |
| `...-windows-x64-portable.zip` | Windows, no install: unpack it and open `DefectVision.exe` |
| `...-android.apk` | Android 10 or later. Asks for no permissions |

Windows may warn that the app is from an unknown publisher, because it is not signed with a paid
certificate. Choose More info, then Run anyway. Both apps contain the same models and rules.

## What it does

| Step | Done by |
|---|---|
| Check the photo is sharp and well lit | OpenCV |
| Find and name each defect | YOLO11n, fine-tuned |
| Outline it pixel by pixel | U-Net, written in PyTorch and trained from scratch |
| Measure length, width, area and position | OpenCV |
| Grade it minor, moderate, severe or critical | Limits you can edit |
| Decide pass, review or fail | Rules, with the reasons listed |
| Report | PDF per part, PDF per batch, CSV, JSON |

It knows six defect types: scratch, crack, dent, porosity, inclusion and corrosion.

## Read this first

**The models were trained on computer-made pictures, not real factory photos.** They show the
whole system working, but they are not ready to accept or reject real parts. Before real use:

1. Label photos of your own parts and fine-tune on them (see "Train on your own photos").
2. Replace the example limits on the Limits page with the ones from your drawing or standard.
3. Set the scale (mm per pixel) for your camera.

One photo cannot show depth, so depth is never reported.

## Run it from the source

Needs Python 3.12.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Then double-click `start.bat`, or:

```powershell
.venv\Scripts\python -m defectvision.server
```

Then open http://127.0.0.1:8742. Only this computer can open it. `python -m defectvision.desktop` opens it in
its own window instead.

Inspect a whole folder without the web page:

```powershell
.venv\Scripts\python -m defectvision.cli C:\photos\batch12 --batch B-12 --mm-per-pixel 0.05
```

The Windows app has the same command as `defectvision-cli.exe`.

## Where your photos are kept

| | Folder |
|---|---|
| Windows app | `%LOCALAPPDATA%\DefectVision`. Uninstalling leaves it there |
| Android app | Inside the app. Uninstalling the app deletes it, so download the reports you need first |
| From the source | `data` |

To remove an inspection and its photo, open it and choose Delete. Photos taken with the phone's camera
button are also in your gallery, in the DefectVision album.

## How a result is decided

YOLO and the U-Net check each other. A finding goes to a person when only one model sees it, when
they disagree on the type, or when confidence is under 50%.

Photos are resized so defects appear at the scale the models learned (0.10 mm per pixel), so the scale
you enter must be right. When a photo is too coarse for that, the part goes to review.

- **Fail:** a severe or critical defect both models support, or more than two moderate ones.
- **Review:** a moderate defect, any doubtful finding, or a poor photo.
- **Pass:** nothing worse than minor.

Each defect is graded on one measurement (length for scratches and cracks, longest side for dents
and inclusions, area for porosity and corrosion). Any crack counts as at least severe.

## Accuracy

Measured on 300 computer-made pictures the models never saw, with the default settings. **Expect lower
numbers on real photos until you fine-tune.**

| Type | Defects | Found and named correctly | Findings that were right | Outline match (Dice, 1 = perfect) | Severity right |
|---|---|---|---|---|---|
| Scratch | 84 | 90% | 92% | 0.77 | 91% |
| Crack | 104 | 98% | 98% | 0.89 | 97% |
| Dent | 91 | 91% | 95% | 0.85 | 88% |
| Porosity | 93 | 97% | 99% | 0.89 | 92% |
| Inclusion | 84 | 94% | 90% | 0.94 | 94% |
| Corrosion | 66 | 97% | 96% | 0.93 | 94% |
| **All** | 522 | 95% | 95% | 0.88 | 93% |

- Clean parts wrongly flagged: 0 of 46.
- Parts with a severe or critical defect: 209 of 218 failed, the other 9 went to review, 0 passed.
- Wrong severities were always just one level off.
- Time: about 0.44 s per 512 px photo on this computer, without a graphics card.

**A surface the models never trained on is a different story.** On 150 pictures of galvanised steel,
28 of 31 clean parts were flagged and only 28% of findings were right, because its crystal pattern
looks like dents and inclusions. No severe part passed. Fine-tune on your own surface first.

**Known weak spot:** thin scratches. The long dark one in the "scratched steel" sample is missed.

A "found" defect overlaps the true one by at least half and has the right name.

## Train on your own photos

Label each photo with a greyscale PNG mask of the same name: 0 background, 1 scratch, 2 crack,
3 dent, 4 porosity, 5 inclusion, 6 corrosion. CVAT, Label Studio and Roboflow can export this.

Training needs more packages than using the app:

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-train.txt
```

```powershell
.venv\Scripts\python -m defectvision.convert C:\photos C:\masks --out datasets\real
.venv\Scripts\python -m defectvision.train_yolo --data datasets\real\data.yaml --weights models\yolo_defects.pt
.venv\Scripts\python -m defectvision.train_unet --data datasets\real --weights models\unet_defects.pt --lr 0.0005
.venv\Scripts\python -m defectvision.export
.venv\Scripts\python -m defectvision.evaluate --data datasets\real --splits test
```

`export` turns the trained `.pt` files into the `.onnx` files the app runs. Once the results on real photos
are good enough, empty `notice` in `config.yaml` to take the warning off the app and the reports.

If your photos have a different scale, set `trained_mm_per_pixel` in `config.yaml` to it after training.
Training and `export` overwrite the files in `models`, so copy those first if you want to keep them.
With an NVIDIA GPU, install the CUDA build of torch and add `--device 0` to the YOLO command.

To train again from the start: `python -m defectvision.synth`, then both training scripts and `export` with no options.
Results will differ a little: the supplied U-Net was trained in two rounds (14, then 18 epochs) and YOLO for 10.

## Files

| Path | What it is |
|---|---|
| `config.yaml` | All default settings |
| `defectvision/synth.py` | Makes the training pictures and their exact masks |
| `defectvision/unet.py`, `train_unet.py`, `train_yolo.py` | The models and their training |
| `defectvision/export.py`, `engine.py` | Turns the trained models into ONNX files, and runs those |
| `defectvision/pipeline.py` | Joins YOLO, U-Net and OpenCV into one inspection |
| `defectvision/measure.py`, `severity.py` | Sizes, grades, verdict |
| `defectvision/report.py`, `store.py` | Reports, saved history |
| `defectvision/server.py`, `web/` | The app's pages, used by Windows and Android |
| `android/` | The Android app. Its Java engine gives the same answers as the Python one |
| `packaging/` | Builds and checks the apps |
| `defectvision/evaluate.py` | Scores the whole pipeline; results in `models/metrics.json` |
| `tests/` | Run with `python -m pytest`, after installing `requirements-dev.txt` |

## Build the apps

GitHub builds both in [apps.yml](.github/workflows/apps.yml), then installs and uses them before anything is
published. A tag such as `v1.0.0` makes a release. Steps to build them by hand are in the same file.

## Licence

[AGPL-3.0](LICENSE). You may use, change and share it, and anything you share or offer over a network must come
with its source under the same licence. The YOLO model comes from
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which has the same licence, so a closed product
needs their commercial licence. Work by others is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

There is no warranty. Whoever releases a part stays responsible for it.
