import cv2
#cv2.setLogLevel(5)
import argparse
from tap_detector import TapDetector


def stream_cam(width=1280, height=720, fps=30):
    """Generator that yields BGR frames from the default webcam.

    Handles camera setup and teardown. Consumers iterate with:
        for frame in stream_cam():
            ...
    """
    cap = cv2.VideoCapture(0)

    if not cap or not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Webcam opened: {actual_w}x{actual_h} @ {actual_fps} FPS")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame.")
                break
            yield frame
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A webcam streamer with hand detection insights")
    parser.add_argument("--show-box", action="store_true", help="Enables drawing bounding box on frame")

    args = parser.parse_args()

    hand_detector = None
    if args.show_box:
        hand_detector = TapDetector(draw_bounding_box=True)
        hand_detector.load_model()

    for frame in stream_cam():
        if hand_detector:
            hand_detector.detect_hand(frame)
        cv2.imshow("Webcam Stream", frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord("q") or cv2.getWindowProperty("Webcam Stream", cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
