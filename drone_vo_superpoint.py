"""
Drone Visual Odometry — SuperPoint + LightGlue Deep Feature Matching
=====================================================================
Reconstructs the 3-D flight path (X, Y, Z) of a drone from video using:

  1. **SuperPoint** — learned keypoint detector + descriptor
  2. **LightGlue** — learned feature matcher
  3. **Classical geometry** — Essential Matrix & Pose Recovery

Dependencies:
    pip install git+https://github.com/cvg/LightGlue.git
    pip install opencv-python numpy matplotlib torch torchvision

Usage:
    python drone_vo_superpoint.py --video path/to/video.mp4 --output_dir ./output
"""
import argparse
import os
import sys
import torch
import matplotlib.pyplot as plt
from threading import Thread
from queue import Queue

import cv2
import numpy as np

# Import LightGlue components
from lightglue import SuperPoint, LightGlue
from lightglue.utils import rbd

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION & CONSTANTS
# ═══════════════════════════════════════════════════════════════════════
FRAME_SKIP = 2
MAX_KEYPOINTS = 1024
RESIZE_MAX = 720
MIN_MATCHES = 15

# UI Colors (BGR)
TRAIL_COLOR = (0, 255, 0)
POINT_COLOR = (0, 0, 255)
INFO_COLOR = (255, 255, 255)

# ═══════════════════════════════════════════════════════════════════════
# HELPER CLASSES
# ═══════════════════════════════════════════════════════════════════════

class TrajectoryAccumulator:
    """Handles 3D pose integration and smoothing."""
    def __init__(self):
        self.R_global = np.eye(3)
        self.t_global = np.zeros((3, 1))
        self.traj_x, self.traj_y, self.traj_z = [0.0], [0.0], [0.0]

    def update(self, R, t):
        # Update global pose: P_n = R_n * P_{n-1} + t_n
        self.t_global = self.t_global + self.R_global @ t
        self.R_global = R @ self.R_global

        # Store coordinates
        self.traj_x.append(float(self.t_global[0, 0]))
        self.traj_y.append(float(self.t_global[1, 0]))
        self.traj_z.append(float(self.t_global[2, 0]))
        return True


class VideoReader:
    """Threaded video frames loader to prevent I/O blocking."""

    def __init__(self, path, skip=0, resize_max=720):
        self.cap = cv2.VideoCapture(path)
        self.skip = skip
        self.resize_max = resize_max
        self.q = Queue(maxsize=30)
        self.stopped = False

        if not self.cap.isOpened():
            print(f"[ERROR] Could not open video: {path}")
            self.stopped = True
            return

        # Get original dimensions
        orig_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate resize scale
        scale = resize_max / max(orig_w, orig_h)
        self.w, self.h = int(orig_w * scale), int(orig_h * scale)

        self.thread = Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        frame_idx = 0
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                break

            if frame_idx % (self.skip + 1) == 0:
                frame = cv2.resize(frame, (self.w, self.h))
                # ИСПРАВЛЕНИЕ: Теперь поток ждет (блокируется), если очередь полна.
                # Кадры больше не выбрасываются в пустоту!
                self.q.put((frame_idx, frame))
            frame_idx += 1
        self.cap.release()

    def read(self):
        if self.q.empty() and self.stopped:
            return False, None, None
        return True, *self.q.get()

    def stop(self):
        self.stopped = True
        # Очищаем очередь, чтобы поток _update мог безопасно завершиться, если он заблокирован на put()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except:
                break
        self.thread.join(timeout=1.0)

# ═══════════════════════════════════════════════════════════════════════
# MAIN VO PIPELINE
# ═══════════════════════════════════════════════════════════════════════


class VisualOdometry:
    def __init__(self, w, h, device, use_half=False):
        self.device = device
        self.use_half = use_half
        self.K = np.array([[w, 0, w/2], [0, w, h/2], [0, 0, 1]], dtype=np.float64)

        self.extractor = SuperPoint(max_num_keypoints=MAX_KEYPOINTS).eval().to(device)
        self.matcher = LightGlue(features='superpoint').eval().to(device)

        if self.use_half:
            self.extractor = self.extractor.half()
            self.matcher = self.matcher.half()

        self.accum = TrajectoryAccumulator()
        self.prev_feats = None

    def process_frame(self, frame):
        # 1. Convert to tensor
        img_tensor = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img_tensor = img_tensor.half() if self.use_half else img_tensor.float()
        img_tensor = (img_tensor / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feats = self.extractor.extract(img_tensor)
            if self.prev_feats is None:
                self.prev_feats = feats
                return False, 0, None, None

            matches01 = self.matcher({'image0': self.prev_feats, 'image1': feats})

        # 2. Extract matched points
        feats0, feats1, matches = [rbd(x) for x in [self.prev_feats, feats, matches01]]
        kpts0, kpts1 = feats0['keypoints'], feats1['keypoints']
        matches_idx = matches['matches']

        pts0 = kpts0[matches_idx[..., 0]].cpu().numpy()
        pts1 = kpts1[matches_idx[..., 1]].cpu().numpy()

        # 3. Estimate Motion
        accepted = False
        if len(pts0) > MIN_MATCHES:
            E, mask = cv2.findEssentialMat(pts1, pts0, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
            if E is not None and E.shape == (3, 3):
                _, R, t, _ = cv2.recoverPose(E, pts1, pts0, self.K, mask=mask)
                accepted = self.accum.update(R, t)

        self.prev_feats = feats
        return accepted, len(pts0), pts0, pts1

# ═══════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════


def plot_trajectory_3d(xs, ys, zs, output_dir, headless=False):
    if not xs:
        print("[WARNING] No trajectory data to plot.")
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Line
    ax.plot(xs, ys, zs, color="blue", linewidth=2, alpha=0.7, label="Trajectory")

    # Start marker
    ax.scatter(xs[0], ys[0], zs[0], color="green", marker="^", s=180, label="Start")
    # End marker
    ax.scatter(xs[-1], ys[-1], zs[-1], color="red", marker="s", s=180, label="End")

    ax.set_xlabel("X (px)", fontsize=11)
    ax.set_ylabel("Y (px)", fontsize=11)
    ax.set_zlabel("Z (px)", fontsize=11)
    ax.set_title("Reconstructed 3-D Drone Flight Path", fontsize=14, fontweight="bold")
    ax.legend(loc="best")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, "flight_path_3d.png")
    plt.savefig(fname, dpi=150)
    print(f"[INFO] 3-D flight path saved to {fname}")

    if not headless:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Drone VO using SuperPoint and LightGlue")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save outputs")
    parser.add_argument("--headless", action="store_true", help="Run without UI (useful for Docker/Servers)")
    args = parser.parse_args()

    # --- Device Selection ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        use_half = True
        print("[INFO] Using CUDA GPU with FP16 precision.")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        use_half = False
        print("[INFO] Using Apple MPS GPU with FP32 precision.")
    else:
        device = torch.device("cpu")
        use_half = False
        print("[INFO] Using CPU (FP32 precision).")
    # ------------------------

    reader = VideoReader(args.video, skip=FRAME_SKIP, resize_max=RESIZE_MAX)
    if reader.stopped:
        sys.exit(1)

    vo = VisualOdometry(reader.w, reader.h, device, use_half=use_half)

    print(f"[INFO] Starting VO on {args.video}...")

    while not reader.stopped:
        ret, idx, frame = reader.read()
        if not ret:
            break

        success, n_matches, p0, p1 = vo.process_frame(frame)

        # Visualization
        if not args.headless and p1 is not None:
            vis_frame = frame.copy()
            for pt in p1[:50]:  # Draw first 50 matched points
                cv2.circle(vis_frame, tuple(pt.astype(int)), 3, POINT_COLOR, -1)

            status = f"Frame: {idx} | Matches: {n_matches} | Z: {vo.accum.traj_z[-1]:.2f}"
            cv2.putText(vis_frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, INFO_COLOR, 2)
            cv2.imshow("Drone VO (Press 'q' to exit)", vis_frame)

        if not args.headless and cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Interrupted by user.")
            break

    # Cleanup & Plot
    reader.stop()
    cv2.destroyAllWindows()

    print("[INFO] Processing finished. Generating 3D trajectory plot...")
    plot_trajectory_3d(vo.accum.traj_x, vo.accum.traj_y, vo.accum.traj_z, args.output_dir, args.headless)


if __name__ == "__main__":
    main()
