"""Hand-tap detection via a bounding-box CNN model.

TapDetector wraps model loading and single-frame inference.  It knows
nothing about webcam streaming or threading — callers feed it frames and
get back a boolean detection result.
"""

import cv2 as cv
import torch
from time import perf_counter_ns
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt


class LapTimer:
    def __init__(self):
        self.laps = {}
        self.lap_stats = []
        self._start_ns = None
        self.timestamps = []

    def start(self):
        now = perf_counter_ns()
        if self._start_ns is None:
            self._start_ns = now
        self.timestamps.append((now - self._start_ns) / 1e9)
        self._t = now

    def lap(self, name):
        now = perf_counter_ns()
        self.laps.setdefault(name, []).append((now - self._t) / 1e6)
        self._t = now

    def write_lap_stat(self):
        for name, times in self.laps.items():
            self.lap_stats.append({
                "name": name,
                "frame_count": len(times),
                "avg_ms": sum(times) / len(times),
                "min_ms": min(times),
                "max_ms": max(times),
                "last_ms": times[-1],
            })

    def plot_lap_stat(self):
        markers = ['o', 's', '^', 'D', 'x', 'v']
        fig, ax = plt.subplots(figsize=(10, 5))

        for i, (name, times) in enumerate(self.laps.items()):
            x = self.timestamps[:len(times)]
            marker = markers[i % len(markers)]
            every = max(1, len(times) // 20)
            ax.plot(x, times, marker=marker, markevery=every,
                    label=name, markersize=4, linewidth=0.8, alpha=0.8)

        ax.set_xlabel("Time since start (s)")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Per-frame step latency")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig("lap_stats.png", dpi=150)
        plt.close(fig)
        print("  [LapTimer] plot saved to lap_stats.png")

    def summary(self):
        for name, times in self.laps.items():
            avg = sum(times) / len(times)
            print(f"  {name}: {avg:.2f} ms avg ({len(times)} samples)")


DEFAULT_MODEL_PATH = (
    # "models/mobilenet_v3_small_head_model_weights_50_epochs.torchscript"
    "models/mobilenet_v3_small_head_model_weights_50_epochs.torchscript"
)


class TapDetector:
    """Runs hand bounding-box inference on individual BGR frames.

    Parameters
    ----------
    model_path : str
        Path to a TorchScript model that predicts (cx, cy, w, h) in [0, 1].
    img_size : int
        Input resolution the model expects (square).
    min_box_dim : float
        Minimum predicted width/height to count as a valid detection.
    draw_bounding_box : bool
        If True, annotate the frame in-place with the predicted box.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        img_size: int = 224,
        min_box_dim: float = 0.4,
        draw_bounding_box: bool = False,
    ):
        self.model_path = model_path
        self.img_size = img_size
        self.min_box_dim = min_box_dim
        self.draw_bounding_box = draw_bounding_box
        self.model = None
        self.timer = LapTimer()
        self.frame_count = 0

    def load_model(self):
        """Load the TorchScript model into memory (CPU, eval mode)."""
        torch.set_num_threads(1)
        self.model = torch.jit.load(self.model_path, map_location="cpu")
        self.model.eval()

    def detect_hand(self, frame) -> bool:
        """Run hand detection on a single BGR frame.

        Returns True if a hand bounding box was detected.
        If *draw_bounding_box* is enabled, annotates *frame* in-place.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded — call load_model() first")

        self.timer.start()

        img_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        self.timer.lap("cvtColor")

        resized = cv.resize(img_rgb, (self.img_size, self.img_size))
        tensor = (
            torch.from_numpy(resized)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            / 255.0
        )
        self.timer.lap("preprocess")

        with torch.no_grad():
            preds = self.model(tensor)
        self.timer.lap("model")

        cx, cy, w, h = preds[0].tolist()
        detected = (
            0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and w > self.min_box_dim
            and h > self.min_box_dim
        )

        if detected and self.draw_bounding_box:
            fh, fw = frame.shape[:2]
            x1 = int((cx - w / 2) * fw)
            y1 = int((cy - h / 2) * fh)
            x2 = int((cx + w / 2) * fw)
            y2 = int((cy + h / 2) * fh)
            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        self.timer.lap("tap_logic")
        self.frame_count += 1

        if self.frame_count % 10 == 0:
            print(f"\n[LapTimer] after {self.frame_count} frames:")
            self.timer.write_lap_stat()
            self.timer.summary()

        if self.frame_count % 50 == 0:
            self.timer.plot_lap_stat()

        return detected
