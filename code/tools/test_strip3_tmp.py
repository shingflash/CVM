import serial, time, collections
ser = serial.Serial('COM4', 115200, timeout=0.1)
time.sleep(1.2)
ser.reset_input_buffer()
end = time.time() + 33
buf = b''; lines = []
while time.time() < end:
    d = ser.read(4096)
    if d:
        buf += d
        while b'\n' in buf:
            ln, buf = buf.split(b'\n', 1)
            lines.append(ln.decode('ascii', 'ignore').strip())
ser.close()
cur = None; byst = collections.defaultdict(list)
for x in lines:
    if x.startswith('S,'): cur = int(x.split(',')[2])
    elif x.startswith('L,') and cur is not None:
        p = x.split(','); byst[cur].append(int(p[2])/100.0)
for k in sorted(byst):
    v = byst[k]
    print('state', k, 'n', len(v), 'mean %.1f min %.1f max %.1f' % (sum(v)/len(v), min(v), max(v)))
