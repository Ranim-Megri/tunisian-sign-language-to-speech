"""Raspberry Pi 4 runtime for the Tunisian Sign Language to Speech gadget.

Ties together:
    - Camera Module v2 (picamera2)
    - MediaPipe HandLandmarker + landmarks_to_features + model.joblib
    - 8-frame vote buffer and 1.2s pause sentence buffer (matching main_pipeline.py)
    - 128x64 I2C OLED display (luma.oled)
    - Mute / Reset push buttons and Status LED (gpiozero)
    - TunisianTTSEngine playback via MAX98357A I2S amplifier

Usage:
    python -u gadget/main.py
    python -u gadget/main.py --no-oled --no-gpio   # camera + classifier + audio only
"""

import argparse
import signal
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import List, Optional

import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TRAINING_DIR = PROJECT_ROOT / "models" / "sign_classifier" / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))
MODELS_DIR = PROJECT_ROOT / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

import config
from features import landmarks_to_features
from tts.engine import TunisianTTSEngine


class OledDisplay:
    """Wrapper around the 128x64 SSD1306 I2C OLED display."""

    def __init__(self, enabled: bool = True):
        self.device = None
        if not enabled:
            return
        try:
            from luma.core.interface.serial import i2c
            from luma.oled.device import ssd1306

            serial = i2c(port=config.OLED_I2C_PORT, address=config.OLED_I2C_ADDRESS)
            self.device = ssd1306(serial, width=config.OLED_WIDTH, height=config.OLED_HEIGHT)
        except Exception as exc:
            print(f"[WARN] OLED disabled ({exc})")
            self.device = None

    @staticmethod
    def _format_text(text: str) -> str:
        try:
            import arabic_reshaper
            from bidi.algorithm import get_display

            return get_display(arabic_reshaper.reshape(text))
        except Exception:
            return text

    def show(self, header: str, sign_line: str, phrase_line: str) -> None:
        """Render three status lines on the OLED if available."""
        if self.device is None:
            return
        from luma.core.render import canvas

        with canvas(self.device) as draw:
            draw.text((2, 2), header[:21], fill="white")
            draw.line((0, 15, config.OLED_WIDTH - 1, 15), fill="white")
            draw.text((2, 22), sign_line[:21], fill="white")
            draw.text((2, 44), self._format_text(phrase_line)[:21], fill="white")

    def close(self) -> None:
        if self.device is not None:
            try:
                self.device.clear()
            except Exception:
                pass


class SignLanguageGadget:
    """Main state machine for the Raspberry Pi Sign Language to Speech gadget."""

    def __init__(
        self,
        min_confidence: float = config.MIN_SIGN_CONFIDENCE,
        commit_threshold: int = config.COMMIT_THRESHOLD,
        pause_timeout: float = config.PAUSE_TIMEOUT_SEC,
        hflip: bool = config.CAMERA_HFLIP,
        use_oled: bool = True,
        use_gpio: bool = True,
        enable_online_tts: bool = True,
    ):
        self.min_confidence = min_confidence
        self.commit_threshold = commit_threshold
        self.pause_timeout = pause_timeout
        self.hflip = hflip

        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(f"Classifier model not found: {config.MODEL_PATH}")
        if not config.TASK_PATH.exists():
            raise FileNotFoundError(f"MediaPipe task not found: {config.TASK_PATH}")

        print(f"[Gadget] Loading classifier: {config.MODEL_PATH.name}")
        self.model = joblib.load(config.MODEL_PATH)
        self.classes = list(self.model.classes_)

        print("[Gadget] Initializing Tunisian Derja TTS Engine...")
        self.tts = TunisianTTSEngine(enable_online=enable_online_tts)

        self.mp_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(config.TASK_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=config.NUM_HANDS,
            min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

        # Runtime state
        self._lock = threading.Lock()
        self.running = True
        self.is_muted = False
        self.is_speaking = False
        self.vote_buffer = deque(maxlen=config.VOTE_BUFFER_SIZE)
        self.sentence_words: List[str] = []
        self.last_sign_time = time.time()
        self.last_speech_time = 0.0
        self.last_spoken_sign: Optional[str] = None
        self.status_text = "Ready"

        # Peripherals
        self.oled = OledDisplay(enabled=use_oled)
        self.mute_btn = None
        self.reset_btn = None
        self.led = None
        if use_gpio:
            self._init_gpio()

    def _init_gpio(self) -> None:
        try:
            from gpiozero import Button, LED

            self.mute_btn = Button(
                config.MUTE_BUTTON_PIN,
                pull_up=True,
                bounce_time=config.BUTTON_BOUNCE_TIME,
            )
            self.reset_btn = Button(
                config.RESET_BUTTON_PIN,
                pull_up=True,
                bounce_time=config.BUTTON_BOUNCE_TIME,
            )
            self.led = LED(config.LED_PIN)
            self.mute_btn.when_pressed = self.toggle_mute
            self.reset_btn.when_pressed = self.reset_sentence
            self.led.on()
        except Exception as exc:
            print(f"[WARN] GPIO disabled ({exc})")
            self.mute_btn = None
            self.reset_btn = None
            self.led = None

    def toggle_mute(self) -> None:
        with self._lock:
            self.is_muted = not self.is_muted
            state = "MUTED" if self.is_muted else "ACTIVE"
            self.status_text = f"Audio {state}"
            print(f"[Button] Mute toggled -> {state}")
            if self.led is not None:
                self.led.off() if self.is_muted else self.led.on()

    def reset_sentence(self) -> None:
        with self._lock:
            self.vote_buffer.clear()
            self.sentence_words.clear()
            self.last_spoken_sign = None
            self.status_text = "Cleared"
            print("[Button] Sentence buffer cleared.")

    def _speak(self, words: List[str]) -> None:
        tokens = [str(w) for w in words if w is not None and str(w).strip()]
        if not tokens or self.is_muted or self.is_speaking:
            return

        self.is_speaking = True
        self.status_text = " ".join(tokens)
        print(f"[Speech] {tokens}")
        try:
            if self.led is not None:
                self.led.blink(on_time=0.15, off_time=0.15)
            out_wav, _, _ = self.tts.synthesize(tokens)
            self.tts.player.play_wav(out_wav, async_play=True)
            self.last_speech_time = time.time()
        except Exception as exc:
            print(f"[TTS Error] {exc}")
        finally:
            self.is_speaking = False
            if self.led is not None:
                self.led.off() if self.is_muted else self.led.on()

    def _process_frame(self, landmarker, rgb_frame: np.ndarray) -> None:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = landmarker.detect(mp_image)

        current_sign: Optional[str] = None
        current_conf = 0.0
        hands_count = len(result.hand_landmarks) if result.hand_landmarks else 0

        if result.hand_landmarks:
            feats = landmarks_to_features(result.hand_landmarks)
            if feats is not None:
                probs = self.model.predict_proba([feats])[0]
                best_idx = int(np.argmax(probs))
                current_conf = float(probs[best_idx])
                if current_conf >= self.min_confidence:
                    current_sign = str(self.classes[best_idx])

        with self._lock:
            now = time.time()
            if current_sign:
                self.vote_buffer.append(current_sign)
                self.last_sign_time = now
                counts = Counter(self.vote_buffer)
                most_common_sign, count = counts.most_common(1)[0]
                if count >= self.commit_threshold:
                    if not self.sentence_words or self.sentence_words[-1] != most_common_sign:
                        self.sentence_words.append(most_common_sign)
                    if most_common_sign != self.last_spoken_sign or (now - self.last_speech_time) > config.REPEAT_SPEECH_COOLDOWN_SEC:
                        self.last_spoken_sign = most_common_sign
                        self._speak([most_common_sign])
                    self.vote_buffer.clear()
                    self.status_text = most_common_sign
            else:
                if self.vote_buffer:
                    self.vote_buffer.popleft()
                if len(self.sentence_words) > 1 and (now - self.last_sign_time) > self.pause_timeout:
                    phrase = list(self.sentence_words)
                    self.sentence_words.clear()
                    self.last_spoken_sign = None
                    self._speak(phrase)

            audio_tag = "MUTE" if self.is_muted else "SPK"
            header = f"TunSL [{audio_tag}] H:{hands_count}"
            sign_line = f"{current_sign} ({int(current_conf * 100)}%)" if current_sign else "Show hands..."
            phrase_line = " ".join(self.sentence_words) if self.sentence_words else self.status_text

        self.oled.show(header, sign_line, phrase_line)

    def run(self) -> int:
        try:
            from picamera2 import Picamera2
            from libcamera import Transform
        except ImportError as exc:
            print(
                f"[FAIL] picamera2 not available: {exc}\n"
                "Run on Raspberry Pi with python3-picamera2 installed."
            )
            return 1

        picam2 = Picamera2()
        cam_cfg = picam2.create_preview_configuration(
            main={"size": (config.CAMERA_WIDTH, config.CAMERA_HEIGHT), "format": "RGB888"},
            transform=Transform(hflip=1 if self.hflip else 0),
        )
        picam2.configure(cam_cfg)
        picam2.start()
        time.sleep(1.0)
        self.oled.show("TunSL Ready", "Camera active", "Show hands...")
        print("[Gadget] Running. Press Ctrl+C to stop.")

        try:
            with vision.HandLandmarker.create_from_options(self.mp_options) as landmarker:
                while self.running:
                    frame = picam2.capture_array()
                    self._process_frame(landmarker, frame)
        finally:
            picam2.stop()
            picam2.close()
            self.close()
        return 0

    def close(self) -> None:
        self.oled.close()
        for dev in (self.led, self.mute_btn, self.reset_btn):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Raspberry Pi Tunisian Sign Language to Speech gadget.")
    parser.add_argument("--confidence", type=float, default=config.MIN_SIGN_CONFIDENCE)
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal camera flip.")
    parser.add_argument("--no-oled", action="store_true", help="Run without OLED display.")
    parser.add_argument("--no-gpio", action="store_true", help="Run without buttons or status LED.")
    parser.add_argument("--offline-tts", action="store_true", help="Disable online Edge-TTS fallback.")
    args = parser.parse_args()

    gadget = SignLanguageGadget(
        min_confidence=args.confidence,
        hflip=config.CAMERA_HFLIP and not args.no_mirror,
        use_oled=not args.no_oled,
        use_gpio=not args.no_gpio,
        enable_online_tts=not args.offline_tts,
    )

    def _stop(_sig, _frame):
        gadget.running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    return gadget.run()


if __name__ == "__main__":
    sys.exit(main())
