# Drone Visual Odometry — SuperPoint + LightGlue

Monocular Visual Odometry for drone flight path reconstruction using deep learning feature matching and classical geometry.
After spending invistigating and learning materials related to the topic I can conclude that I didn't manage to achieve precise 
trajectory map. I still have some problems with the Z axis and feel the lack of the metadata apart from just a simple video.
I've decided to move from Optical Flow Algorithm like Lucas-Kanade and applied SuperPoint + LightGlue which found in open source access
I'm definitely sure that there is a more useful way to resolve, but it is what it is.
In the end I can say that I had fun figuring it out and can thank you for chance resolving.

## How It Works

| Stage | Method | Purpose |
|-------|--------|---------|
| **Feature Extraction** | [SuperPoint](https://arxiv.org/abs/1712.07629) | Detect repeatable keypoints + descriptors |
| **Feature Matching** | [LightGlue](https://arxiv.org/abs/2306.13643) | Match keypoints across frames with precision |
| **Motion Estimation** | `cv2.estimateAffinePartial2D`| Compute rotation, translation, and scale (altitude) |
| **Trajectory** | Custom `TrajectoryAccumulator` | Reconstruct 3D path (X, Y, Z) |

## Features

- **CLI Argument Support**: Flexible `--video`, `--output`, `--headless` flags
- **Docker Ready**: Auto-detects headless environments, real-time terminal logs
- **Cross-Platform**: NVIDIA CUDA, Apple Silicon (MPS), and CPU

---

## Installation

### Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Docker Setup

```bash
docker build -t drone-vo .
```

---

## Usage

### Local Execution (with GUI)

```bash
# Default (uses video1.MP4)
python drone_vo_superpoint.py

# Custom video and output directory
python drone_vo_superpoint.py --video flight.mp4 --output ./results
```

### Docker Execution (Headless)

All GUI is disabled automatically. Logs print in real-time to the terminal.

```bash
docker run \
  -v "$(pwd)":/data \
  -v "$(pwd)"/output:/output \
  -e VIDEO_PATH=/data/video1.MP4 \
  drone-vo
```

> The 3D trajectory plot (`flight_path_3d.png`) is saved to your mounted `/output` directory.

> P.S.  I added docker just in case if you're not using MAC OS and I'm sure if it's gonna behave well on the other machine.
> However It's gonna be long painful and headless but with the result.


### GCP execution (Headless)

* Creation: In the GCP Console, navigate to Vertex AI -> Workbench -> Instances tab and click Create new. Choose available region which supports Nvidia T4 chips

* Environment: In the environment configuration section, select JupyterLab 4.x . This will save you from having to manually install CUDA drivers, cuDNN, and PyTorch itself — everything will be ready out of the box.

* Compute: Select the machine type (e.g., n1-standard-4) and attach a GPU. For your task, 1x NVIDIA T4 (budget-friendly) will be a perfect fit.

* Usage: Once the instance status changes to "Active," click Open JupyterLab. Right in your browser, you can drag and drop your script drone_vo_superpoint.py and the video file into the file manager, open a terminal in that same window, and run:
```bashpython drone_vo_superpoint.py --video flight.mp4 --headless```
> P.S. Due to the fact that everyone is obsessed with the AI no it's a huge challenge to launch an instance.
> I've chosen GCP cause I've got used to use to work with it. It's user-friendly and have a really good infrastructure. You can choose whatever you want either AWS or Azure.
---

## References

- [SuperPoint: Self-Supervised Interest Point Detection and Description](https://arxiv.org/abs/1712.07629)
- [LightGlue: Local Feature Matching at Light Speed (ICCV 2023)](https://arxiv.org/abs/2306.13643)
- [GitHub: cvg/LightGlue](https://github.com/cvg/LightGlue)
