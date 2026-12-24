"""Webcam hand tracker and finger counter. Press q to quit.

Setup:  pip install mediapipe opencv-python
"""
import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def count_fingers(points):
    """points: 21 (x, y) pixel positions in MediaPipe's landmark order."""
    def dist(a, b):
        return math.dist(points[a], points[b])

    # A finger is up if its tip is farther from the wrist than its middle joint.
    count = sum(dist(tip, 0) > dist(tip - 2, 0) for tip in (8, 12, 16, 20))
    # The thumb is out if its tip is farther from the pinky base than the joint below.
    count += dist(4, 17) > dist(3, 17)
    return count


def main():
    if not MODEL.exists():
        print("Downloading hand model (first run only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam. Check permissions or try index 1.")

    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view
            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = tracker.detect_for_video(image, timestamp_ms)

            total = 0
            for hand in result.hand_landmarks:
                points = [(int(p.x * width), int(p.y * height)) for p in hand]
                for point in points:
                    cv2.circle(frame, point, 4, (0, 255, 0), -1)
                total += count_fingers(points)

            cv2.putText(frame, f"Fingers: {total}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
            cv2.imshow("Hand tracker (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
