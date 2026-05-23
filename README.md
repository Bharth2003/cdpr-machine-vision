# CDPR Machine Vision — Pick & Place Pipeline

Real-time pick-and-place vision system for a **4-Cable Driven Parallel Robot (CDPR)**. Uses a YOLO object detection model to identify target objects from an IP camera stream, computes pixel-to-robot coordinates within a defined ROI, and commands the robot controller over serial (RS-232) to execute a full pick-and-place sequence.

## Features

- **MJPEG Streaming**: Connects to an IP camera over HTTP/HTTPS, authenticates, and streams live video frames in a background thread.
- **YOLO Object Detection**: Runs Ultralytics YOLO to detect objects (bottle, cup, book, etc.) in real time within a user-defined Region of Interest.
- **Pick & Place Sequence**: Hardcoded 8-step robot motion (approach → descend → grip → lift → move → drop → return → reset) controlled via 5-DOF (x, y, z, pitch, yaw) serial commands.
- **Interactive OpenCV GUI**: Adjust confidence threshold (+/-), redraw ROI (r), toggle crosshair (c), save screenshots (s), or force-trigger the pick sequence (SPACE).
- **Serial Communication**: Bidirectional RS-232 protocol at 115200 baud for position commands and gripper control.

## Requirements

```
opencv-python
numpy
requests
urllib3
ultralytics
pyserial
```

## Usage

```bash
# Default camera URL and serial port
python main.py

# Custom camera URL
python main.py --url http://192.168.1.50:8080/video

# Custom serial port
python main.py --serial COM3
```

### Keyboard Controls (in OpenCV window)

| Key | Action |
|---|---|
| `r` | Redraw ROI |
| `c` | Toggle crosshair overlay |
| `s` | Save screenshot |
| `+` / `-` | Increase / decrease YOLO confidence threshold |
| `SPACE` | Force-trigger pick sequence |
| `q` / `ESC` | Quit |

## Architecture

```
IP Camera → StreamReader (thread) → Frame Queue → YOLO Detection → ROI Cropping
                                                       ↓
                                              Object found?
                                              /          \
                                             Yes          No
                                              |            ↓
                                         SerialBridge  Continue
                                         (pick sequence)  loop
                                              ↓
                                      Robot Controller
                                      (CDPR + Gripper)
```

## Project Structure

```
main.py               — Main vision pipeline (403 lines)
test.py               — Standalone MJPEG stream test
test_serial.py        — Standalone serial communication test
requirement.txt       — Python dependencies
```

## License

MIT
