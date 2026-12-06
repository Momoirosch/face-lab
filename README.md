# Face Lab — Visual Computing 09

Local educational workspace for comparing face detection and skin segmentation and exploring facial-expression classification. No account, cloud API, or training required. Intended for short, single-person experiments, not identity recognition or assessment of emotional states.

## Quick start (Windows)

1. Install **64-bit Python 3.11** from https://www.python.org/downloads/ (include the Python launcher). Use Python 3.11 rather than the latest Python release for model compatibility.
2. Clone/download the repository and extract it if necessary.
3. Double-click `setup.bat` once. It creates `.venv` and installs dependencies; TensorFlow is a large download.
4. Double-click `start.bat`. Open http://127.0.0.1:8000 in Chrome or Edge. Allow camera access if desired. Stop the server with Ctrl+C.
5. First use of RetinaFace or DeepFace may download model weights into `~/.deepface/weights`. An internet connection is needed for initial setup and downloads. Inference is local. No audio is recorded.

Manual PowerShell equivalent (from repository root):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Linux/macOS: use `python3.11 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000`. Platform-specific TensorFlow wheels may require changes; Windows is the intended target.

## Workflow

- Select Comparison or an individual method from the collapsible sidebar. Check the algorithms to include. Camera opens a preview; Live analysis enables sampled inference (slow models can lag). Freeze captures the current frame. Upload accepts images or video. For still images/frozen frames, changing settings triggers analysis; the Analyse button also runs a single frame when no session is open.
- Record a 20–30 second clip, then Stop recording. The original video is saved locally and opened in the workspace. Choose sampling FPS (5 default), methods and transforms; click Analyse saved video. The same decoded frames and transformations are used for each method. The server processes sequentially and records errors separately.
- Review the original video on the left and method results on the right. Drag the playhead or click a timeline track. Results show the closest analysed sample (not necessarily the exact playback timestamp). Cached processed JPEG frames and lossless skin masks are used for reviewed results. Green means a detector returned at least one box, red means no boxes, grey means unavailable/error; skin uses greyscale coverage. Double-click a panel to enlarge it.
- Keyframes summarize persistent detection-state changes (about 0.5 seconds, up to 15 events). Click to jump, or add temporary manual bookmarks. Export comparison PNG, timeline PNG, or per-sample CSV using the toolbar. Exports go to your browser's download folder; move them to private storage if needed.
- Saved sessions reopens original media and analysis runs. Select a different method or settings and analyse again without overwriting previous runs. Changing image settings clears the currently displayed run; select a saved run to restore it.

## Methods

| Method | Output | Reference |
| --- | --- | --- |
| Haar cascade | Face rectangles | https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html |
| MediaPipe legacy Face Detection (BlazeFace) | Boxes, score and six keypoints | https://chuoling.github.io/mediapipe/solutions/face_detection.html |
| RetinaFace | Boxes, scores and landmarks | https://github.com/serengil/retinaface |
| HSV skin segmentation | Mask and pixel coverage, not a face detector | https://pyimagesearch.com/2014/08/18/skin-detection-step-step-example-using-python-opencv/ |
| DeepFace expression model | Seven facial-expression class scores | https://github.com/serengil/deepface |

The expression mode uses OpenCV detection before classification. Expression scores do not establish actual feelings. Skin thresholds are illustrative and sensitive to lighting and skin tone. Confidence values from different models are not calibrated against each other. Detection rate is not accuracy: a returned box may be a false positive. Processing times include initial lazy model loading; repeat runs for warm-model comparisons. No manual ground truth is collected.

Transformations: rotation (fixed canvas, may crop), additive brightness, contrast multiplier, deterministic Gaussian noise (standard deviation in pixel units), blur radius, downsampling and nearest-neighbour upsampling, grayscale, flips, fixed central occlusion. HSV and detector parameters are adjustable. Browser live previews approximate some transformations; server-processed frames are authoritative. The offline video sampler assumes constant FPS; variable frame rate video may have timestamp drift. For careful comparisons use short constant-FPS clips.

## Suggested assignment experiments

1. Record frontal view, head turns, head tilts and occlusion. Compare three detectors and skin mask. Inspect representative failure/recovery frames and report detection rate, not accuracy.
2. Freeze one image and vary one transformation at a time, recording thresholds where detection fails.
3. Test posed facial expressions with DeepFace, describe score changes and misclassifications. Avoid claims about real emotions.

The assignment submission is a single 2–4 page PDF, not this repository.

## Storage and privacy

```
sessions/<random-id>/
  original.webm (or uploaded video extension)
  session.json
  <run-id>.json
  <run-id>.status.json
  <run-id>_frames/    # cached processed frames and masks
```

All session directories and common media formats are ignored by Git. No personal media or demonstration recordings are included. Session metadata can still be sensitive, so never force-add ignored folders. Export files are saved to browser downloads, not committed. Remove a session directory manually with the server stopped to delete it. No authentication: bind only to loopback and do not expose the server publicly. Do not record other people without permission. Do not publish recordings without consent. Browser webcam permissions and local storage remain under your control.

## Publish on GitHub

Create an empty repository named `face-lab` (no generated README). From this project directory:

```powershell
git init -b main
git add .
git status --short
git commit -m "Initial Face Lab visual computing workspace"
git remote add origin https://github.com/YOUR-USERNAME/face-lab.git
git push -u origin main
```

Inspect `git status` before committing. `git check-ignore sessions/test/original.webm` should print the path. Existing tracked files are not protected by `.gitignore` retroactively. Add a license of your choice before public distribution; model weights and dependencies retain their own terms.

## Tests and limitations

Run `python -m unittest discover -s tests` using the environment Python. Tests cover the OpenCV pipeline and local API using synthetic images and video. Full webcam/browser interaction and the optional neural models require testing on the target computer. The application is an educational prototype; manual bookmarks are not persisted, automatic keyframes are derived from saved results rather than saved as separate screenshot files, and expression scores are shown per sample, in a timeline chart, and exported to CSV. No session rename/delete UI yet. Skin mask preview in live mode may differ from exact server output. First-run setup can fail due to platform or package availability; model errors appear in grey rather than being counted as detection failures.
