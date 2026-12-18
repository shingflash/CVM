# -*- coding: utf-8 -*-
"""M1a static PWM -> camera ROI brightness calibration."""
import csv
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1_led_common as mc


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else time.strftime("m1cal_%Y%m%d_%H%M%S")
    base = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
    out = mc.ensure_dir(os.path.join(base, tag))
    print("output", out, flush=True)

    sr = mc.SerialReader(os.path.join(out, "serial.txt"))
    sr.start()
    cap = mc.setup_camera()
    exposure_get = cap.get(mc.cv2.CAP_PROP_EXPOSURE)
    auto_get = cap.get(mc.cv2.CAP_PROP_AUTO_EXPOSURE)
    time.sleep(0.3)

    levels = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 255]
    rows = []
    frame_rows = []
    fps_times = []
    sample_frames = {}
    for lvl in levels:
        t0 = time.time()
        vals = []
        sat = []
        while time.time() - t0 < 2.0:
            ts, mean, s, frame, gray = mc.read_roi(cap)
            sr.send_level(lvl)
            fps_times.append(ts)
            if ts - t0 >= 0.8:
                vals.append(mean)
                sat.append(s)
                frame_rows.append((ts, lvl, mean, s))
            if lvl in (0, 64, 128, 255) and lvl not in sample_frames and ts - t0 >= 1.0:
                sample_frames[lvl] = frame.copy()
        rows.append((lvl, float(np.mean(vals)), float(np.std(vals)), float(np.mean(sat)), len(vals)))
        print("level %3d  ROI mean %.2f  sd %.2f  sat %.3f  n %d" % rows[-1], flush=True)

    sr.send_level(0)
    time.sleep(0.1)
    sr.stop()
    mc.release_camera(cap)

    with open(os.path.join(out, "calibration.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pwm", "roi_mean", "roi_std", "sat_frac", "n"])
        w.writerows(rows)
    with open(os.path.join(out, "calibration_frames.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["host_time", "pwm", "roi_mean", "sat_frac"])
        w.writerows(frame_rows)
    for lvl, fr in sample_frames.items():
        mc.cv2.imwrite(os.path.join(out, "sample_pwm%03d.png" % lvl), fr)

    fps = None
    if len(fps_times) > 10:
        fps = float((len(fps_times) - 1) / (fps_times[-1] - fps_times[0]))
    meta = {
        "tag": tag, "mode": "static_pwm_calibration",
        "port": mc.PORT, "baud": mc.BAUD, "camera_index": mc.CAM_INDEX,
        "width": mc.CAM_W, "height": mc.CAM_H,
        "auto_exposure_set": mc.CAM_AUTO_EXPOSURE, "exposure_set": mc.CAM_EXPOSURE,
        "gain_set": mc.CAM_GAIN, "auto_wb_set": mc.CAM_AUTO_WB,
        "exposure_get_after_set": exposure_get, "auto_exposure_get_after_set": auto_get,
        "uvc": mc.uvc_info(),
        "roi_xyxy": mc.ROI,
        "fps": fps, "levels": levels,
        "dwell_s": 2.0, "analysis_tail_start_s": 0.8,
        "total_frames": len(fps_times),
        "board_ms_first_echo": sr.p_echoes[0][1] if sr.p_echoes else None,
        "board_ms_last_echo": sr.p_echoes[-1][1] if sr.p_echoes else None,
        "n_p_echoes": len(sr.p_echoes), "n_wdog": len(sr.wdog),
    }
    mc.save_meta(os.path.join(out, "meta.json"), meta)
    with open(os.path.join(out, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"levels": levels, "rows": rows, "meta": meta}, f, ensure_ascii=False, indent=1)
    print("done", out, "fps", fps, "P echoes", len(sr.p_echoes), "wdog", len(sr.wdog), flush=True)


if __name__ == "__main__":
    main()
