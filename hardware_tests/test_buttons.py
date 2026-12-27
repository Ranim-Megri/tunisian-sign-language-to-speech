"""Verify Mute (GPIO 17) and Reset (GPIO 27) push buttons.

Usage:
    python -u hardware_tests/test_buttons.py
    python -u hardware_tests/test_buttons.py --timeout 20
"""

import argparse
import signal
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Mute and Reset push buttons.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Optional seconds to run before exiting (0 = run until Ctrl+C).",
    )
    args = parser.parse_args()

    try:
        from gpiozero import Button
    except ImportError as exc:
        print(f"[FAIL] gpiozero is not installed: {exc}")
        return 1

    mute_btn = Button(
        config.MUTE_BUTTON_PIN,
        pull_up=True,
        bounce_time=config.BUTTON_BOUNCE_TIME,
    )
    reset_btn = Button(
        config.RESET_BUTTON_PIN,
        pull_up=True,
        bounce_time=config.BUTTON_BOUNCE_TIME,
    )

    mute_btn.when_pressed = lambda: print(f"[EVENT] MUTE pressed (GPIO {config.MUTE_BUTTON_PIN})")
    mute_btn.when_released = lambda: print(f"[EVENT] MUTE released (GPIO {config.MUTE_BUTTON_PIN})")
    reset_btn.when_pressed = lambda: print(f"[EVENT] RESET pressed (GPIO {config.RESET_BUTTON_PIN})")
    reset_btn.when_released = lambda: print(f"[EVENT] RESET released (GPIO {config.RESET_BUTTON_PIN})")

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print(
        f"[Buttons] Listening on MUTE=GPIO{config.MUTE_BUTTON_PIN} (pin 11) and "
        f"RESET=GPIO{config.RESET_BUTTON_PIN} (pin 13). Press buttons or Ctrl+C to exit."
    )
    start = time.monotonic()
    try:
        while running:
            if args.timeout > 0 and (time.monotonic() - start) >= args.timeout:
                break
            time.sleep(0.05)
    finally:
        mute_btn.close()
        reset_btn.close()

    print("[PASS] Button test finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
