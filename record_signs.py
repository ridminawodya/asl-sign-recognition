"""Record ASL sign clips as landmark sequences.

Usage:  python record_signs.py yourname
Keys:   1-6 pick a sign, SPACE record, u delete last clip, q quit
"""
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SIGNS = ["hello", "thank_you", "yes", "no", "help", "not_signing"]
COUNTDOWN, DURATION, FRAMES = 1.5, 2.0, 30
HERE = Path(__file__).parent
BASE_URL = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "hand_landmarker.task": "hand_landmarker/hand_landmarker/float16/1/",
    "pose_landmarker_lite.task": "pose_landmarker/pose_landmarker_lite/float16/1/",
}


def model_options(name):
    path = HERE / name
    if not path.exists():
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(BASE_URL + MODELS[name] + name, path)
    return python.BaseOptions(model_asset_path=str(path))


def features(hands, pose, width, height):
    """96 numbers: two hands, then shoulders, elbows and wrists.

    Positions are relative to the shoulders, so distance from the
    camera matters less. A missing hand stays as zeros.
    """
    if not pose.pose_landmarks:
        return None

    def xy(landmarks):
        return np.array([(p.x * width, p.y * height) for p in landmarks])

    body = xy(pose.pose_landmarks[0][11:17])
    centre = (body[0] + body[1]) / 2
    scale = np.linalg.norm(body[0] - body[1]) + 1e-6

    slots = np.zeros((2, 21, 2))
    for hand, side in zip(hands.hand_landmarks, hands.handedness):
        index = 0 if side[0].category_name == "Left" else 1
        slots[index] = (xy(hand) - centre) / scale

    return np.concatenate([slots.ravel(), ((body - centre) / scale).ravel()])


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python record_signs.py yourname")
    person = sys.argv[1]

    hand_options = vision.HandLandmarkerOptions(
        base_options=model_options("hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    pose_options = vision.PoseLandmarkerOptions(
        base_options=model_options("pose_landmarker_lite.task"),
        running_mode=vision.RunningMode.VIDEO)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam.")

    label, clip, times, started, last_saved = 0, [], [], None, None
    message = "Ready"
    zero = time.monotonic()

    with vision.HandLandmarker.create_from_options(hand_options) as hand_model, \
         vision.PoseLandmarker.create_from_options(pose_options) as pose_model:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            now = time.monotonic()
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            stamp = int((now - zero) * 1000)
            hands = hand_model.detect_for_video(image, stamp)
            pose = pose_model.detect_for_video(image, stamp)

            for hand in hands.hand_landmarks:
                for p in hand:
                    cv2.circle(frame, (int(p.x * width), int(p.y * height)),
                               3, (0, 255, 0), -1)

            if started is not None:
                elapsed = now - started - COUNTDOWN
                if elapsed < 0:
                    message = f"Get ready {-elapsed:.1f}"
                elif elapsed < DURATION:
                    message = "RECORDING"
                    row = features(hands, pose, width, height)
                    if row is not None:
                        clip.append(row)
                        times.append(elapsed)
                else:
                    if len(clip) < 10:
                        message = "Not saved: keep your shoulders in view"
                    else:
                        # Resample to a fixed length, whatever the camera speed.
                        data = np.array(clip)
                        wanted = np.linspace(0, DURATION, FRAMES)
                        data = np.stack([np.interp(wanted, times, column)
                                         for column in data.T], axis=1)
                        folder = HERE / "data" / SIGNS[label]
                        folder.mkdir(parents=True, exist_ok=True)
                        last_saved = folder / f"{person}_{time.time_ns()}.npy"
                        np.save(last_saved, data.astype(np.float32))
                        message = "Saved"
                    started = None

            view = cv2.flip(frame, 1)  # mirror for display only
            count = len(list((HERE / "data" / SIGNS[label]).glob(f"{person}_*.npy")))
            for i, text in enumerate([f"{label + 1}: {SIGNS[label]} ({count} clips)",
                                      message]):
                cv2.putText(view, text, (20, 40 + 40 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow("Sign recorder", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if started is None:
                if ord("1") <= key <= ord("6"):
                    label = key - ord("1")
                    message = "Ready"
                elif key == ord(" "):
                    started, clip, times = now, [], []
                elif key == ord("u") and last_saved:
                    last_saved.unlink()
                    last_saved, message = None, "Deleted last clip"

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
