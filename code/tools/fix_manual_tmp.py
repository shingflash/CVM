# -*- coding: utf-8 -*-
p = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\tools\spark_manual.txt'
s = open(p, 'r', encoding='utf-8', errors='replace').read()
try:
    fixed = s.encode('gbk', errors='ignore').decode('utf-8', errors='ignore')
except Exception as e:
    fixed = s
out = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\tools\spark_manual_utf8.txt'
open(out, 'w', encoding='utf-8').write(fixed)
lines = fixed.splitlines()
for i, ln in enumerate(lines):
    if 'ws2812' in ln.lower() or '??' in ln or '??' in ln:
        print(i, ln.strip()[:120])
