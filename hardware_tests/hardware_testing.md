# Hardware testing
##  Wire the hardware (Pi unplugged)

Check these against your `docs/hardware.md`.

| Part | Connection (physical pin numbers) |
|---|---|
| Camera | CAMERA ribbon port |
| OLED | VCC→1 (3.3 V), GND→9, SDA→3, SCL→5 |
| MAX98357A | VIN→2 (5 V), GND→6, BCLK→12, LRC→35, DIN→40 |
| Mute / Reset buttons | 11 / 13, other leg to GND |
| LED | 15 → 330 Ω → LED → GND |
| Fan | 5 V (pin 4) and GND |

## On the Pi: set up

```bash
ssh ranim@<pi-ip-address>
cd ~/tunisian-sign-language-to-speech
git pull
python3 --version    # your notes expect 3.11
sudo apt update
sudo apt install -y python3-picamera2 python3-venv python3-gpiozero python3-lgpio i2c-tools alsa-utils libgl1 libglib2.0-0
sudo raspi-config nonint do_i2c 0
sudo nano /boot/firmware/config.txt
```

In that file, change `dtparam=audio=on` to `dtparam=audio=off`, add `dtoverlay=max98357a` on a new line at the end, save, then `sudo reboot`. Reconnect and run:

```bash
cd ~/tunisian-sign-language-to-speech
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -r requirements.txt
pip install luma.oled
```

Make sure `model.joblib`, `hand_landmarker.task` and `assets/audio/` are on the Pi, since Git may not include them.

##  Run the tests

| Test | Command | Success |
|---|---|---|
| Camera | `python -u hardware_tests/test_camera.py` | `results/test_camera.jpg` is saved and sharp at 40–60 cm |
| Speed | `python -u hardware_tests/test_camera.py --fps --frames 30` | At least 8 FPS |
| OLED bus | `sudo i2cdetect -y 1` | `3c` appears |
| OLED | `python -u hardware_tests/test_oled.py` | "TunSL Gadget OK" is readable |
| Audio device | `aplay -l` | The MAX98357A card is listed |
| Speaker | `python -u hardware_tests/test_audio.py` | "3aslema" is clearly heard |
| Buttons | `python -u hardware_tests/test_buttons.py` | Each press prints its own event once |
| LED | `python -u hardware_tests/test_led.py` | Blinks 5 times, then turns off |
| Power | `vcgencmd get_throttled` | `throttled=0x0` |
| Temperature | `vcgencmd measure_temp` | Ideally below 70 °C |

## Full pipeline

```bash
python -u gadget/main.py --no-oled --no-gpio
python -u gadget/main.py
```

**Success:** a sign is recognized and spoken, then the OLED, buttons and LED also respond in the second run. Run the power and temperature checks again afterwards.

If a step fails, stop there and note the command and its full error.
