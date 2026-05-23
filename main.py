"""
CDPR Camera – Pick & Place Vision Pipeline
============================================
Detects objects via YOLO in an ROI, then runs a hardcoded
pick-and-place sequence when a target is found.

Camera is mounted near ground level, pointing at workspace center.

Usage:
    python cdpr_camera.py
    python cdpr_camera.py --url http://192.168.1.50:8080/video
    python cdpr_camera.py --serial COM3

Keys:
    r       – redraw ROI
    c       – toggle crosshair
    s       – screenshot
    +/-     – adjust YOLO confidence
    SPACE   – force-trigger pick sequence (for testing)
    q / ESC – quit
"""

import cv2
import numpy as np
import time
import argparse
import os
from collections import deque
from threading import Thread, Lock, Event

import requests
import urllib3
from ultralytics import YOLO

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
DEFAULT_STREAM_URL = "https://192.168.64.16:4444/stream"
DEFAULT_USERNAME   = "thomas"
DEFAULT_PASSWORD   = "Thomas123?"

DEFAULT_ROI    = (100, 100, 400, 300)  # x, y, w, h in pixels
YOLO_MODEL     = "yolo26m.pt"           # fast & light; swap to yolo11m.pt for accuracy
TARGET_CLASSES = [39, 41, 64, 73]           # COCO: bottle=39, cup=41, book=73, can be adjusted
MIN_CONF       = 0.45

RECONNECT_DELAY = 3
MAX_RECONNECT   = 10


# ══════════════════════════════════════════════
# PICK & PLACE SEQUENCE — edit these values
# ══════════════════════════════════════════════
# Two step formats:
#   Position : (x, y, z, pitch, yaw, pause_seconds, description)
#   Gripper  : ("GO"|"GC",      pause_seconds, description)
#
# "GO" = gripper open, "GC" = gripper close.
# Units: whatever your firmware expects (m, mm, etc.)

PICK_SEQUENCE = [
    #  x     y     z      pitch  yaw   wait  description
    ( 0.0,  0.0,  0.01,  0.0,  0.0,  2.0,  "Move above target"),
    ("GO",                            8.0,  "Open gripper"),
    ( 0.0,  0.0,  0.265, 0.0,  0.0,  3.0,  "Descend to grasp height"),
    ("GC",                            10.0,  "Close gripper"),
    ( 0.0,  0.0,  0.01,  0.0,  0.0,  3.0,  "Lift up"),
    ( 0.0,  0.16, 0.01,  0.0,  0.0,  3.0,  "Move to drop zone"),
    ("GO",                            5.0,  "Release object"),
    ( 0.0,  0.0,  0.01,  0.0,  0.0,  0.1,  "Return to home"),
    ("GC",                            2.0,  "Close gripper (reset)"),
]


# ──────────────────────────────────────────────
# Serial bridge
# ──────────────────────────────────────────────
class SerialBridge:
    def __init__(self, port=None, baud=115200):
        self.ser = None
        if port:
            try:
                import serial
                self.ser = serial.Serial(port, baud, timeout=1)
                print(f"[Serial] Opened {port} @ {baud}")
                time.sleep(2.0)  # wait for Arduino to finish resetting after DTR pulse
                self.ser.reset_input_buffer()
                print("[Serial] Ready.")
            except ImportError:
                print("[Serial] pyserial not installed — dry-run mode")
            except Exception as e:
                print(f"[Serial] Failed to open {port}: {e}")

    def send(self, x, y, z, pitch, yaw):
        """Send a 5-DOF position command. Format: x,y,z,pitch,yaw\\n"""
        msg = f"{x:.1f},{y:.2f},{z:.3f},{pitch:.1f},{yaw:.1f}\r\n"
        if self.ser and self.ser.is_open:
            self.ser.write(msg.encode())
            self.ser.flush()
        print(f"  >> SERIAL: {msg.strip()}")

    def send_gripper(self, cmd):
        """Send a gripper command: 'GO' (open) or 'GC' (close)."""
        msg = f"{cmd}\r\n"
        if self.ser and self.ser.is_open:
            self.ser.write(msg.encode())
            self.ser.flush()
        print(f"  >> SERIAL: {cmd}")

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()


def run_pick_sequence(serial_bridge, sequence=PICK_SEQUENCE):
    """
    Execute a pick-and-place sequence step by step.
    Blocking call — robot finishes before detection resumes.

    Step formats:
      Position : (x, y, z, pitch, yaw, pause, description)
      Gripper  : ("GO"|"GC", pause, description)
    """
    print("\n" + "=" * 50)
    print("  PICK & PLACE SEQUENCE STARTED")
    print("=" * 50)
    for i, step in enumerate(sequence):
        if isinstance(step[0], str):
            cmd, pause, desc = step
            print(f"  Step {i+1}/{len(sequence)}: {desc}")
            serial_bridge.send_gripper(cmd)
        else:
            x, y, z, pitch, yaw, pause, desc = step
            print(f"  Step {i+1}/{len(sequence)}: {desc}")
            serial_bridge.send(x, y, z, pitch, yaw)
        time.sleep(pause)
    print("=" * 50)
    print("  SEQUENCE COMPLETE")
    print("=" * 50 + "\n")


# ──────────────────────────────────────────────
# MJPEG stream reader (background thread)
# ──────────────────────────────────────────────
class StreamReader:
    """Reads MJPEG stream in a thread. Only keeps the latest frame."""

    def __init__(self, url, username, password):
        self.url, self.auth = url, (username, password)
        self._frame, self._lock = None, Lock()
        self._stop, self._connected = Event(), Event()
        self.fps = 0.0

    def start(self):
        self._stop.clear()
        Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    @property
    def connected(self):
        return self._connected.is_set()

    def read(self):
        with self._lock:
            return (True, self._frame.copy()) if self._frame is not None else (False, None)

    def _run(self):
        attempts = 0
        while not self._stop.is_set() and attempts < MAX_RECONNECT:
            try:
                self._loop()
                attempts = 0  # reset on successful connection
            except Exception as e:
                self._connected.clear()
                attempts += 1
                print(f"[Stream] Lost ({e}), retry {attempts}/{MAX_RECONNECT}...")
                time.sleep(RECONNECT_DELAY)

    def _loop(self):
        resp = requests.get(self.url, auth=self.auth, stream=True,
                            verify=False, timeout=10)
        if resp.status_code != 200:
            raise ConnectionError(f"HTTP {resp.status_code}")
        print("[Stream] Connected.")
        self._connected.set()

        buf = bytearray()
        ts = deque(maxlen=30)

        for chunk in resp.iter_content(chunk_size=8192):
            if self._stop.is_set():
                return
            buf.extend(chunk)
            if len(buf) > 2_000_000:
                buf = buf[-500_000:]

            while True:
                soi = buf.find(b'\xff\xd8')
                if soi < 0:
                    buf.clear(); break
                eoi = buf.find(b'\xff\xd9', soi + 2)
                if eoi < 0:
                    if soi > 0: del buf[:soi]
                    break
                frame = cv2.imdecode(
                    np.frombuffer(bytes(buf[soi:eoi+2]), np.uint8),
                    cv2.IMREAD_COLOR)
                del buf[:eoi+2]
                if frame is not None:
                    with self._lock:
                        self._frame = frame
                    now = time.time()
                    ts.append(now)
                    if len(ts) > 1:
                        self.fps = (len(ts)-1) / (ts[-1] - ts[0])


# ──────────────────────────────────────────────
# Drawing
# ──────────────────────────────────────────────
COCO_NAMES = {
    0: "person", 24: "backpack", 25: "umbrella", 39: "bottle", 41: "cup",
    42: "fork", 43: "knife", 44: "spoon", 45: "bowl", 46: "banana",
    47: "apple", 56: "chair", 63: "laptop", 67: "phone", 73: "book",
    74: "clock", 76: "scissors",
}


def sanitize_roi(roi, fw, fh):
    x, y, w, h = (int(v) for v in roi)
    return (max(0, min(x, fw-1)), max(0, min(y, fh-1)),
            max(1, min(w, fw-x)), max(1, min(h, fh-y)))


def roi_pts(roi):
    x, y, w, h = roi
    return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]], np.int32)


def draw_overlay(frame, fps, detections, conf, roi, state, crosshair):
    fh, fw = frame.shape[:2]

    # ROI color: green=idle, red=detected, orange=picking
    colors = {"idle": (0,255,0), "detected": (0,0,255), "picking": (0,165,255)}
    cv2.polylines(frame, [roi_pts(roi)], True, colors[state], 2)

    # Top bar
    cv2.rectangle(frame, (0,0), (fw,42), (20,20,20), -1)
    labels = {"idle": ("Scanning", (0,255,0)),
              "detected": ("TARGET DETECTED", (0,0,255)),
              "picking": ("PICKING...", (0,165,255))}
    txt, col = labels[state]
    cv2.putText(frame, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS:{fps:.0f}  Det:{len(detections)}  Conf>={conf:.2f}",
                (fw//3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1, cv2.LINE_AA)

    # Detection boxes with class labels
    for (x1,y1,x2,y2, cls_id, c) in detections:
        name = COCO_NAMES.get(cls_id, f"cls{cls_id}")
        tag = f"{name} {c:.0%}"
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,165,255), 2)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+6, y1), (0,165,255), -1)
        cv2.putText(frame, tag, (x1+3, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255,255,255), 1, cv2.LINE_AA)
        cv2.circle(frame, ((x1+x2)//2, (y1+y2)//2), 4, (0,0,255), -1)

    # Help bar
    cv2.putText(frame, "q:quit r:ROI c:cross s:snap +/-:conf SPACE:test-pick",
                (8, fh-8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120,120,120), 1, cv2.LINE_AA)

    if crosshair:
        cx, cy = fw//2, fh//2
        cv2.line(frame, (cx-25,cy), (cx+25,cy), (0,255,255), 1)
        cv2.line(frame, (cx,cy-25), (cx,cy+25), (0,255,255), 1)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="CDPR Pick & Place Vision")
    ap.add_argument("--url",      default=DEFAULT_STREAM_URL)
    ap.add_argument("--user",     default=DEFAULT_USERNAME)
    ap.add_argument("--password", default=DEFAULT_PASSWORD)
    ap.add_argument("--serial",   default="COM8", help="e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--baud",     type=int, default=115200)
    ap.add_argument("--model",    default=YOLO_MODEL)
    ap.add_argument("--conf",     type=float, default=MIN_CONF)
    args = ap.parse_args()

    serial_bridge = SerialBridge(args.serial, args.baud)
    stream = StreamReader(args.url, args.user, args.password)
    stream.start()

    print(f"[YOLO] Loading {args.model}...")
    model = YOLO(args.model)
    print(f"[YOLO] Ready. Watching for: {[COCO_NAMES.get(c, c) for c in TARGET_CLASSES]}")

    roi, conf, crosshair = None, args.conf, False
    cooldown_until = 0.0
    COOLDOWN = 45  # seconds after pick before re-triggering

    print("[Main] Waiting for stream...")
    while not stream.connected:
        time.sleep(0.1)
    print("[Main] Live.\n")

    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                cv2.imshow("CDPR Camera", np.zeros((240,480,3), np.uint8))
                if cv2.waitKey(50) & 0xFF in (ord('q'), 27): break
                continue

            fh, fw = frame.shape[:2]
            if roi is None:
                roi = sanitize_roi(DEFAULT_ROI, fw, fh)

            # ---- YOLO on ROI crop ----
            rx, ry, rw, rh = roi
            crop = frame[ry:ry+rh, rx:rx+rw]
            results = model.predict(source=crop, classes=TARGET_CLASSES,
                                    conf=conf, verbose=False)

            detections = []
            for box in results[0].boxes:
                bx1,by1,bx2,by2 = map(int, box.xyxy[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu())
                c = float(box.conf[0].cpu())
                detections.append((bx1+rx, by1+ry, bx2+rx, by2+ry, cls_id, c))

            # ---- Trigger pick if object found ----
            state = "idle"
            if detections and time.time() > cooldown_until:
                state = "detected"
                for d in detections:
                    n = COCO_NAMES.get(d[4], f"cls{d[4]}")
                    print(f"[Detect] {n} ({d[5]:.0%})")

                # Show detection frame before blocking pick
                draw_overlay(frame, stream.fps, detections, conf, roi, "picking", crosshair)
                cv2.imshow("CDPR Camera", frame)
                cv2.waitKey(1)

                run_pick_sequence(serial_bridge)
                cooldown_until = time.time() + COOLDOWN
                state = "idle"
            elif detections:
                state = "detected"  # in cooldown, still show detection

            # ---- Draw & show ----
            draw_overlay(frame, stream.fps, detections, conf, roi, state, crosshair)
            cv2.imshow("CDPR Camera", frame)

            # ---- Keyboard ----
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('r'):
                sel = cv2.selectROI("CDPR Camera", frame, False, True)
                if sel[2] > 0 and sel[3] > 0:
                    roi = sanitize_roi(sel, fw, fh)
                    print(f"[ROI] {roi}")
            elif key == ord('c'):
                crosshair = not crosshair
            elif key == ord('s'):
                os.makedirs("screenshots", exist_ok=True)
                p = f"screenshots/cdpr_{int(time.time())}.png"
                cv2.imwrite(p, frame)
                print(f"[Snap] {p}")
            elif key in (ord('+'), ord('=')):
                conf = min(0.95, conf + 0.05); print(f"[Conf] {conf:.2f}")
            elif key == ord('-'):
                conf = max(0.10, conf - 0.05); print(f"[Conf] {conf:.2f}")
            elif key == ord(' '):
                print("[Manual] Test pick sequence")
                draw_overlay(frame, stream.fps, [], conf, roi, "picking", crosshair)
                cv2.imshow("CDPR Camera", frame); cv2.waitKey(1)
                run_pick_sequence(serial_bridge)
                cooldown_until = time.time() + COOLDOWN

            try:
                if cv2.getWindowProperty("CDPR Camera", cv2.WND_PROP_VISIBLE) < 1: break
            except cv2.error:
                break

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        stream.stop()
        serial_bridge.close()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()