# -*- coding: utf-8 -*-
"""Fetch public multiple-choice AI benchmarks via the HuggingFace datasets-server API (through proxy)."""
import json
import os
import urllib.parse
import urllib.request

OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\r1_cv\bench_data.json"
PROXY = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler(PROXY))

def api(path, **params):
    url = "https://datasets-server.huggingface.co" + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with OPENER.open(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            if attempt == 2:
                raise
            print("retry", path, params, repr(e)[:120])

def get_rows(dataset, config, split, offset, length=100):
    d = api("/rows", dataset=dataset, config=config, split=split, offset=offset, length=length)
    return d.get("rows", []), d.get("num_rows_total")

def sample_even(items, n):
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]

def collect_pages(dataset, config, split, n_wanted, page=100, pages=4):
    _, total = get_rows(dataset, config, split, 0, 1)
    rows = []
    for p in range(pages):
        off = max(0, int(total * p / pages) - page // 2)
        rs, _ = get_rows(dataset, config, split, off, page)
        rows.extend(r["row"] for r in rs)
    return sample_even(rows, n_wanted), total

def main():
    N = 200
    out = {}

    # ---- MMLU (English knowledge, 57 subjects) ----
    rows, total = collect_pages("cais/mmlu", "all", "test", N, pages=6)
    data = [{"question": r["question"], "options": list(r["choices"]),
             "answer": int(r["answer"]), "subject": r.get("subject", "")} for r in rows]
    out["MMLU"] = {"total": total, "items": data}
    print("MMLU", total, len(data), data[0])

    # ---- C-Eval (Chinese knowledge) ----
    sp = api("/splits", dataset="ceval/ceval-exam")
    cfgs = sorted({s["config"] for s in sp["splits"]})
    chosen = [cfgs[int(i * len(cfgs) / 8)] for i in range(8)]
    chosen = list(dict.fromkeys(chosen))
    data = []
    for c in chosen:
        rs, tot = get_rows("ceval/ceval-exam", c, "val", 0, 30)
        for r in rs:
            row = r["row"]
            data.append({"question": row["question"],
                         "options": [row["A"], row["B"], row["C"], row["D"]],
                         "answer": ["A", "B", "C", "D"].index(row["answer"]),
                         "subject": c})
    data = sample_even(data, N)
    out["C-Eval"] = {"total": len(data), "items": data}
    print("C-Eval", len(cfgs), "configs", chosen, len(data), data[0])

    # ---- ARC-Challenge (science reasoning) ----
    rows, total = collect_pages("allenai/ai2_arc", "ARC-Challenge", "test", N, pages=4)
    data = []
    for r in rows:
        texts = list(r["choices"]["text"])
        labels = list(r["choices"]["label"])
        ak = r["answerKey"]
        idx = labels.index(ak) if ak in labels else ["A", "B", "C", "D"].index(ak)
        data.append({"question": r["question"], "options": texts, "answer": int(idx), "subject": ""})
    out["ARC-Challenge"] = {"total": total, "items": data}
    print("ARC", total, len(data), data[0])

    # ---- HellaSwag (commonsense) ----
    rows, total = collect_pages("Rowan/hellaswag", "default", "validation", N, pages=4)
    data = []
    for r in rows:
        ctx = r.get("ctx") or r.get("context") or ""
        data.append({"question": ctx, "options": list(r["endings"]),
                     "answer": int(r["label"]), "subject": ""})
    out["HellaSwag"] = {"total": total, "items": data}
    print("HellaSwag", total, len(data), data[0])

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", OUT, {k: len(v["items"]) for k, v in out.items()})

if __name__ == "__main__":
    main()
