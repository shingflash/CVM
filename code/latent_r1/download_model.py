"""直链下载 DeepSeek-R1-Distill-Qwen-1.5B（可断点续传）。"""
import os, sys, time
import requests

REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
BASE = f"https://huggingface.co/{REPO}/resolve/main"
OUT = r"D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
FILES = ["config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "model.safetensors"]

os.makedirs(OUT, exist_ok=True)
for name in FILES:
    url = f"{BASE}/{name}"
    dst = os.path.join(OUT, name)
    total = None
    for attempt in range(8):
        try:
            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            if os.path.exists(dst) and total and os.path.getsize(dst) == total:
                r.close()
                break
            mode = "ab" if os.path.exists(dst) and os.path.getsize(dst) < total else "wb"
            start = os.path.getsize(dst) if mode == "ab" else 0
            if mode == "ab" and start:
                r.close()
                r = requests.get(url, stream=True, timeout=30,
                                 headers={"Range": f"bytes={start}-"})
                r.raise_for_status()
            done = start
            t0 = time.time()
            with open(dst, mode) as f:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done += len(chunk)
                    if total and (time.time() - t0) > 5:
                        mb = done / 1e6
                        print(f"{name}: {done/1e6:.1f}/{total/1e6:.1f} MB "
                              f"({done/max(time.time()-t0,1e-6)/1e6:.1f} MB/s)", flush=True)
                        t0 = time.time()
            r.close()
            if total and os.path.getsize(dst) == total:
                break
            print(f"{name}: got {os.path.getsize(dst)}/{total}, retry", flush=True)
        except Exception as e:
            print(f"{name} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)
    sz = os.path.getsize(dst) if os.path.exists(dst) else -1
    print(f"DONE {name}: {sz}/{total}", flush=True)
    if total and sz != total:
        sys.exit(1)
print("ALL DONE", flush=True)
