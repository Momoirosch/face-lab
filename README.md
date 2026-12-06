# Face Lab

An interactive web playground for testing, comparing and evaluating
different face detection algorithms.

Developed as part of the Visual Computing 1 module at ZHAW.

## Installation

### Requirements

- Python 3.11 (64-bit)
- A modern web browser
- Windows (for the included setup and startup scripts)
- Webcam (optional)

Python can be installed from https://www.python.org/downloads/
or through PowerShell:

```powershell
winget install --id Python.Python.3.11 --exact --architecture x64
```

### Setup

Clone the repository:

```powershell
git clone https://github.com/Momoirosch/face-lab.git
cd face-lab
```

Run the setup script:

```powershell
.\setup.bat
```

This creates a Python virtual environment and installs the required
dependencies.

### Start the application

```powershell
.\start.bat
```

Open http://127.0.0.1:8000 in your browser.

The first use of some models may require an internet connection to
download their model weights.

## Supported methods

| Method | Approach |
| --- | --- |
| RetinaFace | Deep learning-based face detection |
| MediaPipe | Lightweight machine learning-based face detection |
| Haar Cascade | Classical Viola–Jones face detection |
| Skin Segmentation | HSV colour-based segmentation |
| DeepFace | Facial expression classification |

## Features

### Camera and media

- Live webcam with camera selection
- Image and video upload
- Video recording and playback
- Freeze-frame analysis
- Individual and combined method analysis

### Image transformations

- Rotation
- Brightness and contrast
- Gaussian blur and noise
- Resolution reduction
- Grayscale
- Horizontal and vertical flipping
- Artificial occlusion
- Sliders and precise numerical inputs

### Comparison and evaluation

- Synchronized comparison of multiple detection methods
- Combined bounding box overlays
- Interactive, zoomable detection timeline
- Configurable reference detector
- Face count and position mismatch detection
- Bounding box comparison using Intersection over Union (IoU)
- Individual detector re-analysis
- Analysis progress indicators
- Manual evaluation of detection results
- Detection and agreement statistics

### Experiments and exports

- Save and reopen recordings
- Rename experiments and individual analysis runs
- Store multiple analyses with different transformations
- Restore previous analysis results without rerunning the models
- Export combined comparison images
- Export detection timelines and statistics

## Usage

1. Open the application and select a camera or upload a media file.
2. Select the methods you want to compare.
3. Record a video or freeze an image.
4. Optionally apply image transformations.
5. Analyse the selected methods.
6. Inspect the results using the interactive timeline.
7. Review disagreements and incorrect detections.
8. Export the results or reopen the saved experiment later.

## Timeline colours

| Colour | Meaning |
| --- | --- |
| Green | Detection or agreement |
| Red | No face detected |
| Blue | Face count mismatch |
| Purple | Bounding box position mismatch |
| Orange | Count and position mismatch |
| Dark green-grey | Neither detector reports a face |
| Grey | Unavailable result or error |

Agreement with the reference detector does not necessarily mean
that a detection is correct.

Skin segmentation uses a grayscale timeline representing skin coverage,
rather than successful face detection.

## Privacy

All recordings, images and analyses are processed locally.

Personal recordings, experiment data, exports, downloaded model weights
and virtual environments are excluded from Git through `.gitignore`.

No personal recordings are included in this repository.

## Testing

Run the automated backend tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Libraries

- [OpenCV](https://opencv.org/)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [RetinaFace](https://github.com/serengil/retinaface)
- [DeepFace](https://github.com/serengil/deepface)
- [FastAPI](https://fastapi.tiangolo.com/)

## Disclaimer

This application is an educational computer vision playground.
It is not intended for biometric identification, surveillance or
reliable inference of a person's emotional state.