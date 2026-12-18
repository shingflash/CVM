import time, torch, torch.nn as nn
from transformers import AutoModel
from r1cv_phys import wrap_lora, R1CVSeq, MODEL_DIR, DEV
torch.backends.cuda.matmul.allow_tf32 = True
b = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map=DEV, use_kernels=False)
for p in b.parameters(): p.requires_grad_(False)
print("loaded", torch.cuda.memory_allocated()/1e9, "GB alloc", torch.cuda.memory_reserved()/1e9, flush=True)
n=wrap_lora(b)
m = R1CVSeq(b, b.config.hidden_size, 1.178).to(DEV)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
for bs in [2,4,8,16]:
    L=60
    z = torch.randn(bs,L,1536, device=DEV, dtype=torch.float32)
    z = torch.nn.functional.normalize(z, dim=-1)
    torch.cuda.reset_peak_memory_stats()
    try:
        t=time.time()
        for it in range(3):
            opt.zero_grad()
            out = m(z)
            loss = out[:, :, :].pow(2).mean()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt=(time.time()-t)/3
        print(f"bs={bs} seq={L} {dt:.2f}s/step peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    except Exception as e:
        print("bs", bs, "ERR", str(e)[:200], flush=True)
    del z
    torch.cuda.empty_cache()
    time.sleep(1)
