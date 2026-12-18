# -*- coding: utf-8 -*-
"""Phone camera HTTP receiver (localhost via adb reverse) for dual-camera capture.
Usage standalone: python phone_cam_server.py <out_dir> [port]
Phone opens http://localhost:<port>/ and taps the start button / allows camera.
POSTs JPEG frames to /frame with seq query, saved as f_000000.jpg and frames.jsonl.
"""
import os
import sys
import json
import time
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phone Camera Stream</title>
<style>
body{margin:0;background:#000;color:#fff;font-family:monospace;text-align:center}
#v{width:100vw;height:55vh;object-fit:contain;background:#000}
#st{font-size:20px;padding:10px;color:#9f9}
button{font-size:22px;padding:14px 26px;margin:10px;background:#2d6cdf;color:#fff;border:0;border-radius:10px}
</style></head><body>
<video id="v" playsinline muted autoplay></video>
<div>
<button id="go">启动手机摄像头</button>
<div id="st">未启动</div>
</div>
<canvas id="cv" style="display:none"></canvas>
<script>
const v=document.getElementById('v'), cv=document.getElementById('cv'), ctx=cv.getContext('2d');
const st=document.getElementById('st');
let running=false, starting=false, pumping=false, waiting=false, seq=0, nsend=0, nerr=0, lastT=0, started=performance.now(), stream=null;
const W=640;
function stopStream(){
  if(stream){ try{ stream.getTracks().forEach(t=>t.stop()); }catch(e){} stream=null; }
}
async function start(){
  if(running || starting) return;
  starting=true;
  st.textContent='请求摄像头权限...';
  try{
    stopStream();
    stream=await navigator.mediaDevices.getUserMedia({
      video:{facingMode:{ideal:'environment'}, width:{ideal:640}, height:{ideal:480}, frameRate:{ideal:30}}, audio:false});
    try{ if(navigator.wakeLock) await navigator.wakeLock.request('screen'); }catch(e){}
    v.srcObject=stream; await v.play();
    running=true; starting=false; waiting=false; seq=0; nsend=0; nerr=0; started=performance.now();
    st.textContent='运行中 seq='+seq;
    pump();
  }catch(e){
    starting=false;
    st.textContent='摄像头不可用，重试中: '+e;
    setTimeout(start, 1500);
  }
}
async function pump(){
  if(!running) return;
  if(pumping) return;
  pumping=true;
  try{
    if(v.videoWidth>0 && v.videoHeight>0){
      const H=Math.round(W*v.videoHeight/v.videoWidth/2)*2;
      if(cv.width!==W || cv.height!==H){ cv.width=W; cv.height=H; }
      ctx.drawImage(v,0,0,W,H);
      const blob=await new Promise(r=>cv.toBlob(r,'image/jpeg',0.62));
      const res=await fetch('/frame?seq='+seq+'&t='+Date.now()+'&w='+W+'&h='+H,
        {method:'POST',body:blob,cache:'no-store'});
      if(!res.ok) throw new Error('HTTP '+res.status);
      if(waiting){
        waiting=false;
        st.textContent='电脑接收端已重连，继续发送…';
      }
      seq++; nsend++;
      if(performance.now()-lastT>500){
        lastT=performance.now();
        st.textContent='运行中 | '+W+'x'+H+' | 已发 '+nsend+' 帧 | seq '+seq;
      }
    }
  }catch(e){
    const msg=String(e);
    if(e && (e.name==='TypeError' || e.name==='AbortError') || msg.indexOf('Failed to fetch')>=0 || msg.indexOf('NetworkError')>=0){
      if(!waiting){
        waiting=true;
        st.textContent='等待电脑接收端…（录制结束后属正常，下次采集会自动重新连接）';
      }
      pumping=false;
      setTimeout(pump, 800);
      return;
    }
    nerr++; st.textContent='错误 '+nerr+' '+msg;
  }
  pumping=false;
  setTimeout(pump, 0);
}
document.getElementById('go').onclick=start;
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden && running && v.paused){ v.play().catch(()=>{}); }
});
window.addEventListener('load',()=>{ setTimeout(start, 1200); });
</script></body></html>"""

class ServerCtx:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.count = 0
        self.last_frame = None
        self.jsonl = open(os.path.join(out_dir, "frames.jsonl"), "a", encoding="utf-8")
        self.pages = 0

def make_handler(ctx):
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
                with ctx.lock:
                    ctx.pages += 1
            else:
                self.send_response(404); self.end_headers()
        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/frame":
                self.send_response(404); self.end_headers(); return
            ln = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(ln)
            recv = time.time()
            qs = parse_qs(u.query)
            seq = int(qs.get("seq", ["0"])[0])
            with ctx.lock:
                fn = "f_%06d.jpg" % ctx.count
                ctx.count += 1
                ctx.last_frame = fn
                with open(os.path.join(ctx.out_dir, fn), "wb") as f:
                    f.write(raw)
                rec = {"recv": recv, "seq": seq, "file": fn,
                       "w": qs.get("w", [None])[0], "h": qs.get("h", [None])[0],
                       "client_t": qs.get("t", [None])[0]}
                ctx.jsonl.write(json.dumps(rec) + "\n")
                ctx.jsonl.flush()
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    return H

class CamServer:
    def __init__(self, out_dir, port=8125):
        self.ctx = ServerCtx(out_dir)
        self.port = port
        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), make_handler(self.ctx))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
    def start(self):
        self.thread.start()
        return self
    def stop(self):
        self.httpd.shutdown(); self.httpd.server_close()
        with self.ctx.lock:
            self.ctx.jsonl.close()
        return self.ctx.count

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\dual_phone"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8125
    srv = CamServer(out, port).start()
    print("phone cam server on %d, out=%s" % (port, out), flush=True)
    try:
        while True:
            time.sleep(2)
            print(time.strftime("%H:%M:%S"), "frames", srv.ctx.count, "pages", srv.ctx.pages, flush=True)
    except KeyboardInterrupt:
        srv.stop()
