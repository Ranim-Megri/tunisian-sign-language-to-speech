"""Verify Raspberry Pi Camera (picamera2) capture and optional MediaPipe FPS.

Usage:
    python -u hardware_tests/test_camera.py
    python -u hardware_tests/test_camera.py --fps --frames 30
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def create_camera(width: int, height: int, hflip: bool):
    """Initialize and start Picamera2 with the configured resolution and flip."""
    try:
        from picamera2 import Picamera2
        from libcamera import Transform
    except ImportError as exc:
        raise RuntimeError(
            "picamera2 is not available. Install it on the Pi with: "
            "sudo apt install -y python3-picamera2"
        ) from exc

    picam2 = Picamera2()
    cam_config = picam2.create_preview_configuration(
        main={"size": (width, height), "format": "RGB888"},
        transform=Transform(hflip=1 if hflip else 0),
    )
    picam2.configure(cam_config)
    picam2.start()
    time.sleep(1.0)  # Allow auto-exposure / white balance to settle
    return picam2


def run_capture_test(output_path: Path, width: int, height: int, hflip: bool) -> int:
    """Capture a single frame and save it to disk."""
    from PIL import Image

    print(f"[Camera] Initializing Picamera2 ({width}x{height}, hflip={hflip})...")
    picam2 = create_camera(width, height, hflip)
    try:
        frame = picam2.capture_array()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(output_path)
        print(f"[PASS] Captured frame {frame.shape} -> {output_path}")
        return 0
    finally:
        picam2.stop()
        picam2.close()


def run_fps_benchmark(num_frames: int, width: int, height: int, hflip: bool) -> int:
    """Measure end-to-end camera + MediaPipe HandLandmarker throughput."""
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not config.TASK_PATH.exists():
        print(f"[FAIL] MediaPipe task file not found: {config.TASK_PATH}")
        return 1

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(config.TASK_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=config.NUM_HANDS,
        min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )

    print(f"[Camera] Starting {num_frames}-frame MediaPipe benchmark ({width}x{height})...")
    picam2 = create_camera(width, height, hflip)
    detected_frames = 0
    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            t0 = time.perf_counter()
            for _ in range(num_frames):
                frame = picam2.capture_array()
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                result = landmarker.detect(mp_image)
                if result.hand_landmarks:
                    detected_frames += 1
            elapsed = time.perf_counter() - t0
    finally:
        picam2.stop()
        picam2.close()

    fps = num_frames / elapsed if elapsed > 0 else 0.0
    print(
        f"[PASS] Processed {num_frames} frames in {elapsed:.2f}s "
        f"({fps:.2f} FPS, hands seen in {detected_frames} frames)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Raspberry Pi camera and optional MediaPipe FPS.")
    parser.add_argument("--width", type=int, default=config.CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=config.CAMERA_HEIGHT)
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal flip.")
    parser.add_argument("--output", type=Path, default=config.CAMERA_TEST_OUTPUT_PATH)
    parser.add_argument("--fps", action="store_true", help="Run Camera + MediaPipe FPS benchmark.")
    parser.add_argument("--frames", type=int, default=30, help="Frame count for --fps benchmark.")
    args = parser.parse_args()

    hflip = config.CAMERA_HFLIP and not args.no_mirror
    try:
        if args.fps:
            return run_fps_benchmark(args.frames, args.width, args.height, hflip)
        return run_capture_test(args.output, args.width, args.height, hflip)
    except Exception as exc:
        print(f"[FAIL] Camera test failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
