"""Verify the green status LED on GPIO 22 (with 330 ohm resistor).

Usage:
    python -u hardware_tests/test_led.py
    python -u hardware_tests/test_led.py --blinks 5 --interval 0.4
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def main() -> int:
    parser = argparse.ArgumentParser(description="Test green status LED on GPIO 22.")
    parser.add_argument("--blinks", type=int, default=5, help="Number of on/off blink cycles.")
    parser.add_argument("--interval", type=float, default=0.4, help="Seconds per half-cycle.")
    args = parser.parse_args()

    try:
        from gpiozero import LED
    except ImportError as exc:
        print(f"[FAIL] gpiozero is not installed: {exc}")
        return 1

    print(f"[LED] Blinking GPIO {config.LED_PIN} (physical pin 15) {args.blinks} times...")
    led = LED(config.LED_PIN)
    try:
        for i in range(1, args.blinks + 1):
            led.on()
            print(f"  [{i}/{args.blinks}] LED ON")
            time.sleep(args.interval)
            led.off()
            print(f"  [{i}/{args.blinks}] LED OFF")
            time.sleep(args.interval)
    finally:
        led.off()
        led.close()

    print("[PASS] LED test finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
