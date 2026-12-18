# -*- coding: utf-8 -*-
"""用 tiny Qwen2 验证 run_latent_exp 的代码路径（形状/梯度/缓存），不依赖大模型。"""
import sys, time
sys.path.insert(0, r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1")
import numpy as np
import torch
from transformers import Qwen2Config, Qwen2Model
import run_latent_exp as E

E.W, E.H, E.N_ACT = 6, 3, 5
E.N_FEAT = (E.W + E.H) * (1 + E.N_ACT)
dev = E.DEV
cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
model = Qwen2Model(cfg).to(dev, torch.bfloat16)
model.eval(); model.requires_grad_(False)

N = 32
rng = np.random.RandomState(0)
X = rng.randn(N, E.W + E.H, 6).astype(np.float32)
X[:, :, 0] = 0
X[:, :, 1:] = np.eye(5)[rng.randint(0, 5, size=(N, E.W + E.H))]
Y = rng.randn(N, E.H).astype(np.float32)

ids = E.build_ids(X, np.array([-0.5, 0.0, 0.5]), np.arange(8), np.arange(10, 15))
print("ids", ids.shape, ids.min(), ids.max())
last, pool = E.r1_discrete(model, ids, bs=16)
print("discrete hidden", last.shape, pool.shape, last.dtype)

head = E.train_head(last, torch.from_numpy(Y), last, torch.from_numpy(Y), 0, epochs=5, bs=8)
print("head out", head(last[:4].to(dev)).shape)

enc, head2, bestv = E.train_latent(model, X[:24], Y[:24], X[24:], Y[24:], 8, 0,
                                   epochs=2, bs=8, patience=2)
print("latent best val", bestv)
p = E.latent_eval(model, enc, head2, X[24:])
print("latent pred", p.shape)
with torch.no_grad():
    z, _ = enc(torch.from_numpy(X[:8].reshape(8, -1)).to(dev))
print("z", z.shape, "z.requires_grad", z.requires_grad)

# gradient reaches encoder?
enc.train()
z, e = enc(torch.from_numpy(X[:4].reshape(4, -1)).to(dev))
h = E.r1_embeds(model, e.unsqueeze(1))
loss = E.F.mse_loss(head2(h), torch.from_numpy(Y[:4]).to(dev))
loss.backward()
g = enc.body[0].weight.grad
print("grad on enc first layer:", None if g is None else float(g.abs().mean()))
print("SMOKE OK")
