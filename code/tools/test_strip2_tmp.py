import serial, time, collections
ser = serial.Serial('COM4', 115200, timeout=0.1)
time.sleep(1.2)
ser.reset_input_buffer()
end = time.time() + 33
buf = b''
lines = []
while time.time() < end:
    d = ser.read(4096)
    if d:
        buf += d
        while b'\n' in buf:
            ln, buf = buf.split(b'\n', 1)
            lines.append(ln.decode('ascii', 'ignore').strip())
ser.close()
out = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\strip_test.csv'
open(out, 'w', encoding='ascii').write('\n'.join(lines) + '\n')
cur = None
seq = []
for x in lines:
    if x.startswith('S,'):
        if seq: print('state', cur, ' '.join(seq))
        cur = int(x.split(',')[2]); seq = []
    elif x.startswith('L,') and cur is not None:
        p = x.split(',')
        seq.append('%.0f' % (int(p[2]) / 100.0))
if seq: print('state', cur, ' '.join(seq))
