"""Abstraction for clicker input devices.

Swap the ClickerInput implementation to support physical clicker hardware
(e.g. USB HID, serial, camera) without changing game logic.
"""

import threading
import pygame

from tap_detector import TapDetector


class ClickerInput:
    """Base interface for a clicker input source."""

    def start(self):
        """Called when entering the play state."""

    def stop(self):
        """Called when leaving the play state."""

    def poll(self, events: list[pygame.event.Event]) -> int:
        """Return the number of taps detected this frame."""
        raise NotImplementedError

    def get_latest_frame(self):
        """Return the most recent camera frame, or None if unsupported."""
        return None


class KeyboardMouseClicker(ClickerInput):
    """Detects taps from mouse left-click or spacebar."""

    def poll(self, events):
        taps = 0
        for event in events:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                taps += 1
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                taps += 1
        return taps


class FingerTapClicker(ClickerInput):
    """Camera-driven tap input using a bounding-box CNN.

    Owns the webcam stream loop, threading, and frame state.
    Detection is delegated to a TapDetector instance.
    """

    def __init__(self, **detector_kwargs):
        self._detector = TapDetector(**detector_kwargs)
        self._thread: threading.Thread | None = None
        self._running = False
        self._tap_signal = False
        self._latest_frame = None
        self._lock = threading.Lock()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._detector.load_model()
        self._running = True
        self._thread = threading.Thread(target=self._run_stream, daemon=True)
        self._thread.start()

    def _run_stream(self):
        from webcam_streamer import stream_cam

        frame_count = 0
        for frame in stream_cam():
            if not self._running:
                break

            with self._lock:
                self._latest_frame = frame

            if frame_count % 2 == 0:
                if self._detector.detect_hand(frame):
                    self._tap_signal = True

            frame_count += 1

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        with self._lock:
            self._latest_frame = None

    def poll(self, events):
        if self._tap_signal:
            self._tap_signal = False
            return 1
        return 0

    def get_latest_frame(self):
        with self._lock:
            return self._latest_frame
