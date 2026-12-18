# -*- coding: utf-8 -*-
"""Local sensor page + collector for phone (via adb reverse / USB).
Usage: python phone_sensor_server.py <tag> [port]
Phone opens http://localhost:<port>/ in browser.
Saves JSONL records in spark_phys/data/phone_<tag>.jsonl
"""
import sys, os, json, time, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = sys.argv[1] if len(sys.argv) > 1 else "test"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8123
OUT = os.path.join(BASE, f"phone_{TAG}.jsonl")
lock = threading.Lock()
counts = {}

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phone Sensor Stream</title>
<style>
body{font-family:monospace;background:#111;color:#ddd;padding:12px;font-size:16px}
#st{font-size:22px;font-weight:bold;padding:10px;border-radius:8px;background:#333;margin-bottom:10px}
button{font-size:20px;padding:10px 18px;margin:6px 0;background:#2d6cdf;color:#fff;border:0;border-radius:8px}
pre{white-space:pre-wrap;word-break:break-all;font-size:13px;color:#9f9}
</style></head><body>
<div id="st">等待数据传感器...</div>
<button id="go">开始采集</button>
<button id="stop">停止</button>
<pre id="log"></pre>
<script>
const st=document.getElementById('st'), logEl=document.getElementById('log');
let running=false, buf=[], lastLog=0, nsend=0, nerr=0;
let origin=performance.timeOrigin;
function epoch(e){ return origin + (e && typeof e.timeStamp==='number' ? e.timeStamp : performance.now()); }
function log(s){ const t=new Date().toLocaleTimeString(); logEl.textContent = t+' '+s+'\n'+logEl.textContent; if(logEl.textContent.length>3000) logEl.textContent=logEl.textContent.slice(0,3000); }
function push(kind, e, data){
  if(!running) return;
  buf.push({k:kind, t:epoch(e), seq: sends, d:data});
}
let sends=0;
async function flush(){
  if(!running) return;
  if(buf.length){
    const now=Date.now();
    const arr=buf; buf=[];
    try{
      const r=await fetch('/data',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({msgs:arr})});
      if(r.ok){ nsend+=arr.length; } else { nerr++; }
    }catch(e){ nerr++; buf=arr.concat(buf).slice(-5000); }
  }
  if(Date.now()-lastLog>500){
    lastLog=Date.now();
    st.textContent='运行中 | 已发送 '+nsend+' 条 | 缓存 '+buf.length+' | 错误 '+nerr;
  }
}
function start(){
  if(running) return; running=true; nsend=0; nerr=0; buf=[];
  st.textContent='已启动，等待事件...';
  log('start');
  try{
    window.addEventListener('devicemotion', ev=>{
      const a=ev.accelerationIncludingGravity, l=ev.acceleration, r=ev.rotationRate;
      push('motion', ev, {ag:a?[a.x,a.y,a.z]:null, ac:l?[l.x,l.y,l.z]:null,
        rr:r?[r.alpha,r.beta,r.gamma]:null, iv:ev.interval});
    }, {passive:true});
    window.addEventListener('deviceorientation', ev=>{
      push('orient', ev, {alpha:ev.alpha,beta:ev.beta,gamma:ev.gamma,abs:ev.absolute});
    }, {passive:true});
    window.addEventListener('deviceorientationabsolute', ev=>{
      push('orientabs', ev, {alpha:ev.alpha,beta:ev.beta,gamma:ev.gamma,abs:ev.absolute});
    }, {passive:true});
  }catch(e){ log('addEventListener err: '+e); }
  // Generic Sensor API
  const generic = [
    ['accel', ()=> new Accelerometer({frequency:50})],
    ['gyro', ()=> new Gyroscope({frequency:50})],
    ['magn', ()=> new Magnetometer({frequency:10})],
    ['gravity', ()=> new GravitySensor({frequency:50})],
    ['linacc', ()=> new LinearAccelerationSensor({frequency:50})],
    ['absorient', ()=> new AbsoluteOrientationSensor({frequency:20})],
    ['light', ()=> new AmbientLightSensor({frequency:5})],
  ];
  for(const [name, mk] of generic){
    try{
      const s=mk();
      s.addEventListener('reading', ()=>{
        const x=s.x, y=s.y, z=s.z, q=s.quaternion, il=s.illuminance;
        push('g_'+name, {timeStamp: performance.now()}, {x,y,z,q:q?Array.from(q):null, il});
      });
      s.addEventListener('error', ev=>{ log(name+' error: '+ev.error.name+' '+ev.error.message); });
      s.start();
      log(name+' 已启动');
    }catch(e){ log(name+' 不可用: '+e); }
  }
  try{ if(navigator.wakeLock) navigator.wakeLock.request('screen').catch(e=>log('wakeLock: '+e)); }catch(e){}
  if(!window._interval){ window._interval=setInterval(flush, 250); }
}
function stop(){ running=false; st.textContent='已停止，已发送 '+nsend+' 条'; log('stop'); }
document.getElementById('go').onclick=start;
document.getElementById('stop').onclick=stop;
window.addEventListener('load', ()=>{ start(); });
// heartbeat
setInterval(()=>{ if(running) push('hb', {timeStamp:performance.now()}, {}); }, 1000);
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if urlparse(self.path).path in ("/", "/index.html"):
            b = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        if urlparse(self.path).path != "/data":
            self.send_response(404); self.end_headers(); return
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln)
        recv = time.time()
        try:
            obj = json.loads(raw.decode("utf-8"))
            msgs = obj.get("msgs", [])
            with lock:
                with open(OUT, "a", encoding="utf-8") as f:
                    for m in msgs:
                        f.write(json.dumps({"recv": recv, **m}, ensure_ascii=False) + "\n")
                        counts[m.get("k")] = counts.get(m.get("k"), 0) + 1
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
        except Exception as e:
            self.send_response(500); self.end_headers(); self.wfile.write(str(e).encode())

def status():
    while True:
        time.sleep(2)
        with lock:
            print(time.strftime("%H:%M:%S"), "counts", dict(sorted(counts.items())), "bytes", os.path.getsize(OUT) if os.path.exists(OUT) else 0, flush=True)

if __name__ == "__main__":
    print("serving on 0.0.0.0:%d, output=%s" % (PORT, OUT), flush=True)
    threading.Thread(target=status, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
