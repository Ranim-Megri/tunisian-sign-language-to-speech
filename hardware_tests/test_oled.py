"""Verify the 128x64 I2C OLED display (SSD1306 at 0x3C).

Usage:
    python -u hardware_tests/test_oled.py
    python -u hardware_tests/test_oled.py --duration 5
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def format_arabic(text: str) -> str:
    """Reshape and apply BiDi ordering for Arabic text if libraries are installed."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Test 128x64 I2C OLED display.")
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds to keep test pattern visible.")
    args = parser.parse_args()

    try:
        from luma.core.interface.serial import i2c
        from luma.core.render import canvas
        from luma.oled.device import ssd1306
    except ImportError as exc:
        print(f"[FAIL] luma.oled is not installed: {exc}")
        return 1

    print(
        f"[OLED] Connecting to I2C port {config.OLED_I2C_PORT} "
        f"at address 0x{config.OLED_I2C_ADDRESS:02X}..."
    )
    try:
        serial = i2c(port=config.OLED_I2C_PORT, address=config.OLED_I2C_ADDRESS)
        device = ssd1306(serial, width=config.OLED_WIDTH, height=config.OLED_HEIGHT)
    except Exception as exc:
        print(
            f"[FAIL] Could not initialize OLED: {exc}\n"
            "Check wiring (VCC->3.3V pin 1, SDA->pin 3, SCL->pin 5, GND->pin 9) "
            "and run: sudo i2cdetect -y 1"
        )
        return 1

    with canvas(device) as draw:
        draw.rectangle(device.bounding_box, outline="white", fill="black")
        draw.text((6, 6), "TunSL Gadget OK", fill="white")
        draw.text((6, 22), f"I2C: 0x{config.OLED_I2C_ADDRESS:02X} ({config.OLED_WIDTH}x{config.OLED_HEIGHT})", fill="white")
        draw.text((6, 40), "Test: 3aslema", fill="white")

    print(f"[PASS] Test pattern drawn on OLED. Keeping visible for {args.duration:.1f}s...")
    time.sleep(args.duration)
    device.clear()
    print("[OLED] Display cleared.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
