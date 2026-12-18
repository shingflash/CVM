#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Capture the 星火一号 (STM32F407) multi-sensor stream from the ST-Link VCP
into a self-describing CSV file on disk (e.g. the 64GB SD card at F:).

Stream format (one ASCII line per sample, board clock in ms):
  I,<ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>   IMU @100Hz  accel 16384LSB/g, gyro 131LSB/dps
  L,<ms>,<lux*100>,<ps>                  AP3216C @10Hz
  T,<ms>,<tempC*100>,<humi*100>          AHT20   @1Hz
  A,<ms>,<red>,<blue>                    LED action channel (1=on, deterministic)
  K,<ms>,<seq>                           KEY0 manual event marker (60ms beep cue)
  S,<ms>,<state>                         WS2812 state cycle (0..9, 3s hold)
  P,<ms>,<level>                         WS2812 self-excitation PRBS level 0..4 (250ms)
  R,<ms>,<raw>,<range>                   AP3216C raw ALS + range bits @10Hz

usage:
  python spark_capture.py --port COM4 --out-dir F:\\ai_sensor_data --duration 60
  (duration 0 = run until Ctrl+C)
"""
import argparse
import collections
import datetime
import json
import os
import sys
import threading
import time

import serial

try:
    import winsound
except Exception:
    winsound = None


def main():
    ap = argparse.ArgumentParser(description='Capture 星火一号 sensor stream')
    ap.add_argument('--port', default='COM4')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--out-dir', default=r'F:\ai_sensor_data')
    ap.add_argument('--duration', type=float, default=0.0, help='seconds; 0 = until Ctrl+C')
    ap.add_argument('--name', default=None, help='file stem without extension')
    ap.add_argument('--stats-every', type=float, default=5.0)
    ap.add_argument('--warmup', type=float, default=1.5,
                    help='seconds to drain the ST-Link VCP backlog before recording')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    name = args.name or ('spark_' + stamp)
    csv_path = os.path.join(args.out_dir, name + '.csv')
    meta_path = os.path.join(args.out_dir, name + '.meta.json')

    counts = collections.Counter()
    bad_lines = 0
    total_bytes = 0
    pending = b''
    k_events = []

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    # The ST-Link virtual COM port hands the host any data buffered while no
    # terminal was open.  Drain it so the file starts with live data.
    t_warm = time.time()
    while time.time() - t_warm < args.warmup:
        ser.read(65536)
    ser.reset_input_buffer()
    # align to a line boundary so the file never starts with a torn record
    t_align = time.time()
    while time.time() - t_align < 1.0:
        c = ser.read(4096)
        if c:
            idx = c.rfind(b'\n')
            if idx >= 0:
                pending = c[idx + 1:]
                break

    t_start = time.time()
    last_status = t_start
    print('capturing %s @ %d -> %s' % (args.port, args.baud, csv_path), flush=True)

    header = (
        '#CAPTURE spark_capture v1 host_time=%s port=%s baud=%d\n'
        '#FMT I,ms,ax,ay,az,gx,gy,gz   (IMU ~100Hz, accel 16384LSB/g, gyro 131LSB/dps, +Z up ~ +16384)\n'
        '#FMT L,ms,lux_x100,ps        (AP3216C ~10Hz)\n'
        '#FMT T,ms,tempC_x100,humi_x100 (AHT20 ~1Hz)\n'
        '#FMT A,ms,red,blue          (LED action ~3.3Hz, 1=on; xorshift32 seed=0x1234567)\n'
        '#FMT K,ms,seq               (KEY0 press marker; beep 60ms on PB0 for video sync)\n'
        '#FMT S,ms,state             (WS2812 19 onboard + 30 ext, 3s state cycle 0..9)\n'
        '#FMT P,ms,level             (WS2812 onboard white PRBS 0/32/64/96/128, 250ms, 320 steps, then 30s state cycle)\n'
        '#FMT R,ms,raw,range         (AP3216C raw ALS + range bits, 10Hz, range forced 20661)\n'
    ) % (datetime.datetime.now().isoformat(timespec='seconds'), args.port, args.baud)

    interrupted = False
    with open(csv_path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.flush()
        try:
            while True:
                now = time.time()
                if args.duration and (now - t_start) >= args.duration:
                    break
                chunk = ser.read(8192)
                if chunk:
                    total_bytes += len(chunk)
                    pending += chunk
                    parts = pending.split(b'\n')
                    pending = parts.pop()
                    out = []
                    for ln in parts:
                        ln = ln.rstrip(b'\r')
                        if not ln:
                            continue
                        kind = ln[:1]
                        if kind == b'#' or kind in (b'I', b'L', b'T', b'A', b'K', b'S', b'P', b'R'):
                            counts[kind.decode('ascii')] += 1
                            if kind == b'K':
                                p = ln.split(b',')
                                if len(p) == 3:
                                    k_events.append([round(time.time(), 4),
                                                     int(p[1]), int(p[2])])
                                    if winsound is not None:
                                        threading.Thread(
                                            target=winsound.Beep,
                                            args=(1200, 150), daemon=True).start()
                            out.append(ln + b'\n')
                        else:
                            bad_lines += 1
                    if out:
                        f.write(b''.join(out))
                        f.flush()
                if now - last_status >= args.stats_every:
                    el = now - t_start
                    print('[%6.1fs] I=%d L=%d T=%d A=%d K=%d S=%d P=%d R=%d bad=%d bytes=%d' % (
                        el, counts['I'], counts['L'], counts['T'], counts['A'], counts['K'],
                        counts['S'], counts['P'], counts['R'], bad_lines, total_bytes), flush=True)
                    last_status = now
        except KeyboardInterrupt:
            interrupted = True
            print('\ninterrupted by user', flush=True)
        finally:
            if pending:
                tail = pending.rstrip(b'\r')
                v = tail.split(b',')
                complete = ((v[0] == b'I' and len(v) == 8) or
                            (v[0] == b'L' and len(v) == 4) or
                            (v[0] == b'T' and len(v) == 4) or
                            (v[0] == b'A' and len(v) == 4) or
                            (v[0] == b'K' and len(v) == 3) or
                            (v[0] == b'S' and len(v) == 3) or
                            (v[0] == b'P' and len(v) == 3) or
                            (v[0] == b'R' and len(v) == 4) or
                            (v[0] == b'#' and len(v) >= 1))
                if complete:
                    f.write(tail + b'\n')
                else:
                    bad_lines += 1   # torn record at stop time, drop it
                f.flush()
            ser.close()

    elapsed = time.time() - t_start
    meta = {
        'csv': csv_path,
        'port': args.port,
        'baud': args.baud,
        'host_start': datetime.datetime.fromtimestamp(t_start).isoformat(timespec='seconds'),
        'elapsed_s': round(elapsed, 2),
        'counts': dict(counts),
        'bad_lines': bad_lines,
        'bytes': total_bytes,
        'rates_hz': {
            'I': round(counts['I'] / elapsed, 2) if elapsed else 0,
            'L': round(counts['L'] / elapsed, 2) if elapsed else 0,
            'T': round(counts['T'] / elapsed, 2) if elapsed else 0,
            'A': round(counts['A'] / elapsed, 2) if elapsed else 0,
            'K': round(counts['K'] / elapsed, 2) if elapsed else 0,
            'S': round(counts['S'] / elapsed, 2) if elapsed else 0,
            'P': round(counts['P'] / elapsed, 2) if elapsed else 0,
            'R': round(counts['R'] / elapsed, 2) if elapsed else 0,
        },
        'interrupted': interrupted,
    }
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(meta, mf, indent=2)
    k_path = os.path.join(args.out_dir, name + '.k.json')
    with open(k_path, 'w', encoding='utf-8') as kf:
        json.dump({'k_events': k_events}, kf, indent=1)
    print('done: %.1fs  I=%d (%.1f Hz)  L=%d  T=%d  A=%d  K=%d  S=%d  P=%d  R=%d  bad=%d  bytes=%d' % (
        elapsed, counts['I'], meta['rates_hz']['I'], counts['L'], counts['T'], counts['A'], counts['K'],
        counts['S'], counts['P'], counts['R'], bad_lines, total_bytes), flush=True)
    print('csv : %s' % csv_path)
    print('meta: %s' % meta_path)


if __name__ == '__main__':
    main()
