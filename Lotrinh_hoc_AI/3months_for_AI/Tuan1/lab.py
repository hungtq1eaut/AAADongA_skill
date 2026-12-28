#!/usr/bin/env python3
"""Thực hành lý thuyết tuần 1.

  python3 lab.py token        chữ -> token       (cần: pip install transformers jinja2; tải tokenizer từ Hugging Face)
  python3 lab.py embedding    câu -> vector      (cần model bge-m3 trong Ollama)
  python3 lab.py attention    attention bằng tay (cần: numpy)
"""
import json, math, os, sys, urllib.request


def token():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    for s in ["Tuyển sinh đại học", "Tuyen sinh dai hoc", "University admission", "Đại học Công nghệ Đông Á"]:
        ids = tok.encode(s)
        print(f"{s!r}: {len(s)} ký tự, {len(ids)} token -> {[tok.decode([i]) for i in ids]}")


def embedding():
    s = ["Học phí ngành CNTT là bao nhiêu?", "Một kỳ học công nghệ thông tin tốn bao nhiêu tiền?",
         "Ký túc xá có điều hòa không?", "Hôm nay trời mưa to."]
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/embed"
    req = urllib.request.Request(url, json.dumps({"model": "bge-m3", "input": s}).encode(),
                                 {"Content-Type": "application/json"})
    v = json.load(urllib.request.urlopen(req, timeout=300))["embeddings"]
    cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / math.hypot(*a) / math.hypot(*b)
    print(f"Mỗi câu thành {len(v[0])} con số. Độ giống so với câu gốc: {s[0]}")
    for t, x in zip(s[1:], v[1:]):
        print(f"  {cos(v[0], x):.3f}  {t}")


def attention():
    import numpy as np
    np.set_printoptions(precision=2, suppress=True)
    words = ["Trường", "mở", "ngành", "AI"]
    rng = np.random.default_rng(0)
    d = 8
    X = rng.normal(size=(4, d))                                  # 4 token, mỗi token 1 vector 8 chiều
    Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))     # 3 ma trận này được HỌC, như bộ lọc CNN
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    score = Q @ K.T / np.sqrt(d)                                 # token i quan tâm token j bao nhiêu
    score[np.triu_indices(4, 1)] = -np.inf                       # không được nhìn token phía sau
    A = np.exp(score - score.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)                                 # softmax: mỗi hàng cộng lại bằng 1
    print("Trọng số attention (hàng = token đang xét, cột = token được nhìn):")
    for w, row in zip(words, A):
        print(f"  {w:7}", row)
    print("Đầu vào", X.shape, "-> đầu ra", (A @ V).shape, "(cùng kích thước nên xếp chồng được nhiều lớp)")


if __name__ == "__main__":
    f = {"token": token, "embedding": embedding, "attention": attention}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    f() if f else print(__doc__)
