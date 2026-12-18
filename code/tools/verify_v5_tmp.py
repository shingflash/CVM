import serial, time, collections
ser = serial.Serial('COM4', 115200, timeout=0.2)
time.sleep(1.0)
ser.reset_input_buffer()
end = time.time() + 8
buf = b''; cnt = collections.Counter(); hdr = []; first = {}
while time.time() < end:
    d = ser.read(8192)
    if d:
        buf += d
        while b'\n' in buf:
            ln, buf = buf.split(b'\n', 1)
            s = ln.decode('ascii', 'ignore').strip()
            if not s: continue
            cnt[s[0]] += 1
            if s[0] == '#':
                if len(hdr) < 12: hdr.append(s)
            elif s[0] not in first:
                first[s[0]] = s
ser.close()
print('counts', dict(cnt))
for h in hdr: print(h)
for k, v in first.items(): print('first', v)
