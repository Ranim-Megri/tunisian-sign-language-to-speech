"""Central configuration for the Tunisian Sign Language to Speech Raspberry Pi gadget.

Pin numbers use BCM (GPIO) numbering as documented in ``docs/hardware.md`` and
``docs/Sign Language to Speech Gadget commands and all.docx``.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_PATH = PROJECT_ROOT / "models" / "sign_classifier" / "models" / "model.joblib"

_TASK_CANDIDATES = (
    ASSETS_DIR / "sign_data" / "hand_landmarker.task",
    PROJECT_ROOT / "models" / "sign_classifier" / "models" / "hand_landmarker.task",
    PROJECT_ROOT / "models" / "hand_landmarker.task",
)
TASK_PATH = next((p for p in _TASK_CANDIDATES if p.exists()), _TASK_CANDIDATES[0])

TEST_AUDIO_PATH = ASSETS_DIR / "audio" / "3aslema.wav"
CAMERA_TEST_OUTPUT_PATH = RESULTS_DIR / "test_camera.jpg"

# ---------------------------------------------------------------------------
# GPIO Pin Assignments (BCM numbering)
# ---------------------------------------------------------------------------
# Push buttons (wired between GPIO and shared GND on physical pin 6)
MUTE_BUTTON_PIN = 17   # Physical pin 11
RESET_BUTTON_PIN = 27  # Physical pin 13
BUTTON_BOUNCE_TIME = 0.05  # seconds

# Status LED (green LED + 330 ohm resistor to GPIO, short leg to GND pin 6)
LED_PIN = 22           # Physical pin 15

# OLED Display (128x64 SSD1306 over I2C1: SDA=GPIO2/pin3, SCL=GPIO3/pin5)
OLED_I2C_PORT = 1
OLED_I2C_ADDRESS = 0x3C
OLED_WIDTH = 128
OLED_HEIGHT = 64

# MAX98357A I2S Amplifier (BCLK=GPIO18/pin12, LRC=GPIO19/pin35, DIN=GPIO21/pin40)
# Audio routing is handled by ALSA / I2S overlay in /boot/firmware/config.txt.

# ---------------------------------------------------------------------------
# Camera Settings (Raspberry Pi Camera Module v2 - imx219, fixed focus)
# ---------------------------------------------------------------------------
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_HFLIP = True
CAMERA_VFLIP = False
CAMERA_FPS_TARGET = 10

# ---------------------------------------------------------------------------
# Sign Classification & Speech Pipeline Settings
# ---------------------------------------------------------------------------
NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.35
MIN_HAND_PRESENCE_CONFIDENCE = 0.35
MIN_TRACKING_CONFIDENCE = 0.35

MIN_SIGN_CONFIDENCE = 0.55
VOTE_BUFFER_SIZE = 8
COMMIT_THRESHOLD = 4
PAUSE_TIMEOUT_SEC = 1.2
REPEAT_SPEECH_COOLDOWN_SEC = 2.0
