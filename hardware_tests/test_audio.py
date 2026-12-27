"""Verify I2S MAX98357A amplifier and speaker playback.

Usage:
    python -u hardware_tests/test_audio.py
    python -u hardware_tests/test_audio.py --wav assets/audio/sbitar.wav
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "models") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "models"))

import config
from tts.audio_player import AudioPlayer


def check_alsa_devices() -> None:
    """Print available ALSA playback devices on Linux."""
    if not sys.platform.startswith("linux"):
        return
    try:
        res = subprocess.run(["aplay", "-l"], capture_output=True, text=True)
        print("[Audio] ALSA playback devices (aplay -l):")
        print(res.stdout.strip() or res.stderr.strip())
    except FileNotFoundError:
        print("[WARN] 'aplay' not found. Install alsa-utils: sudo apt install -y alsa-utils")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test MAX98357A I2S speaker playback.")
    parser.add_argument("--wav", type=Path, default=config.TEST_AUDIO_PATH, help="Path to WAV file to play.")
    args = parser.parse_args()

    wav_path = args.wav if args.wav.is_absolute() else (PROJECT_ROOT / args.wav)
    if not wav_path.exists():
        print(f"[FAIL] Test WAV file not found: {wav_path}")
        return 1

    check_alsa_devices()
    print(f"[Audio] Playing {wav_path} ...")
    player = AudioPlayer()
    ok = player.play_wav(wav_path, async_play=False)
    if ok:
        print("[PASS] Audio playback finished cleanly.")
        return 0

    print(
        "[FAIL] Audio playback failed. Check MAX98357A wiring (VIN->5V, GND, BCLK->GPIO18, "
        "LRC->GPIO19, DIN->GPIO21) and I2S overlay in /boot/firmware/config.txt."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
