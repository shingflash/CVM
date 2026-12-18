# -*- coding: utf-8 -*-
"""Shared camera/serial helpers for M1 LED closed-loop experiments."""
import sys
import time
import json
import threading
from pathlib import Path

sys.path.append(r"D:\Python312\Lib\site-packages")
import serial
import cv2
import numpy as np
try:
    import duvc_ctl as duvc
except Exception:
    duvc = None

PORT = "COM4"
BAUD = 115200
CAM_INDEX = 0
CAM_W, CAM_H = 640, 480
# Prior camera sessions used 0.0 in this MSMF setup (manual exposure);
# keep that for consistency with the closed-loop selfex data.
CAM_AUTO_EXPOSURE = 0.0
CAM_EXPOSURE = -9.0           # OpenCV-side hint; actual lock is via DirectShow/UVC
CAM_GAIN = 0.0
CAM_AUTO_WB = 0.0
UVC_EXPOSURE = -9
UVC_GAIN = 0
UVC_WHITE_BALANCE = 4600
# Fixed ROI around the onboard 19-LED matrix in the current camera view.
ROI = (168, 330, 400, 480)  # x0, y0, x1, y1

_uvc = None
UVC_INFO = {}


def lock_uvc_controls():
    """Lock real UVC manual exposure/gain/WB through DirectShow.

    OpenCV's CAP_PROP_EXPOSURE on MSMF did not actually pin the sensor on
    this USB2.0 HD UVC camera.  The IAMCameraControl path in duvc-ctl does.
    The camera exposes no focus control (fixed focus or firmware-internal AF).
    """
    global _uvc, UVC_INFO
    if duvc is None:
        raise RuntimeError("duvc_ctl is not installed")
    if _uvc is not None:
        return _uvc
    cam = duvc.CameraController(device_name="USB2.0 HD UVC WebCam")
    controls = {
        "exposure": UVC_EXPOSURE,
        "gain": UVC_GAIN,
        "white_balance": UVC_WHITE_BALANCE,
        "brightness": 0,
        "contrast": 32,
        "saturation": 64,
        "sharpness": 3,
        "gamma": 100,
        "power_line_frequency": 2,
    }
    for name, value in controls.items():
        cam.set(name, value, "manual")
    try:
        cam.set("digital_zoom", 1, "manual")
    except Exception:
        pass
    supported = cam.get_supported_properties()
    UVC_INFO = {
        "device": cam.device_name,
        "exposure": cam.exposure,
        "gain": cam.gain,
        "white_balance": cam.white_balance,
        "supported_camera": list(supported.get("camera", [])),
        "supported_video": list(supported.get("video", [])),
        "focus_supported": "focus" in supported.get("camera", []),
        "focus_note": "camera exposes no focus control; cannot disable firmware AF from software",
    }
    _uvc = cam
    return cam


def uvc_info():
    return dict(UVC_INFO) if UVC_INFO else None


def release_camera(cap):
    global _uvc
    if _uvc is not None:
        try:
            _uvc.close()
        except Exception:
            pass
        _uvc = None
    cap.release()


def setup_camera():
    last_err = None
    for attempt in range(4):
        cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_MSMF)
        try:
            if not cap.isOpened():
                raise RuntimeError("camera open failed")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, CAM_AUTO_EXPOSURE)
            cap.set(cv2.CAP_PROP_EXPOSURE, CAM_EXPOSURE)
            cap.set(cv2.CAP_PROP_GAIN, CAM_GAIN)
            cap.set(cv2.CAP_PROP_AUTO_WB, CAM_AUTO_WB)
            # Verify the stream really delivers frames after configuration.
            ok_count = 0
            for _ in range(12):
                ok, _fr = cap.read()
                if ok:
                    ok_count += 1
                time.sleep(0.02)
            if ok_count < 6:
                raise RuntimeError("camera opened but delivered %d/12 frames" % ok_count)
            lock_uvc_controls()
            time.sleep(0.2)
            return cap
        except Exception as e:
            last_err = e
            try:
                cap.release()
            except Exception:
                pass
            time.sleep(1.5)
    raise RuntimeError("camera setup failed after retries: %r" % (last_err,))


def read_roi(cap):
    """Return (host_time, roi_mean, roi_sat_frac, frame)."""
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera read failed")
    ts = time.time()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x0, y0, x1, y1 = ROI
    roi = gray[y0:y1, x0:x1]
    return ts, float(roi.mean()), float((roi >= 250).mean()), frame, gray


class SerialReader(threading.Thread):
    def __init__(self, out_path=None):
        super().__init__(daemon=True)
        self.ser = serial.Serial(PORT, BAUD, timeout=0.02)
        self.stop_evt = threading.Event()
        self.lock = threading.Lock()
        self.out_path = out_path
        self.fh = open(out_path, "w", encoding="utf-8") if out_path else None
        self.lines = []
        self.p_echoes = []
        self.wdog = []
        self.counts = {}
        self.t0 = time.time()

    def run(self):
        buf = b""
        while not self.stop_evt.is_set():
            d = self.ser.read(8192)
            if not d:
                continue
            now = time.time()
            buf += d
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                rec = (now, line)
                with self.lock:
                    self.lines.append(rec)
                    if self.fh:
                        self.fh.write("%.6f\t%s\n" % (now, line))
                    k = line.split(",", 1)[0]
                    self.counts[k] = self.counts.get(k, 0) + 1
                    if k == "P":
                        parts = line.split(",")
                        if len(parts) == 3:
                            try:
                                self.p_echoes.append((now, int(parts[1]), int(parts[2])))
                            except ValueError:
                                pass
                    elif k == "#WDOG":
                        self.wdog.append(rec)
        if self.fh:
            self.fh.flush()

    def send_level(self, level):
        level = max(0, min(255, int(round(level))))
        self.ser.write(("P,%d\r\n" % level).encode("ascii"))
        return level

    def send_ping(self):
        self.ser.write(b"PING\r\n")

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=2.0)
        try:
            self.ser.close()
        except Exception:
            pass
        if self.fh:
            self.fh.close()

    def latest_echo(self):
        with self.lock:
            return self.p_echoes[-1] if self.p_echoes else None


def save_meta(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)
