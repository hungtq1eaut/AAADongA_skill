#!/usr/bin/env python3
"""Đo và so sánh model Ollama. Chỉ dùng thư viện chuẩn của Python 3.

  python3 bench.py speed          đo tốc độ            -> speed.csv
  python3 bench.py temp           thí nghiệm temperature -> temp.csv
  python3 bench.py quality        chạy prompts.json    -> quality.csv, cham.csv (đã che tên)
  python3 bench.py report         gộp điểm + tốc độ    -> in bảng Markdown

Chọn model khác:  python3 bench.py speed --models qwen3:8b gemma3:12b
"""
import argparse, csv, json, os, random, statistics as st, sys, time
import urllib.error, urllib.request

HOST = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODELS = ["qwen3:8b", "gpt-oss:20b", "gemma3:27b"]
NUM_CTX = 8192      # giữ giống nhau cho mọi model thì mới so sánh được
SPEED_PROMPTS = {
    "ngan": "Giới thiệu ngành Công nghệ thông tin trong 5 câu.",
    "dai": "Tóm tắt đoạn sau thành 3 ý.\n\n" + (
        "Thí sinh nộp hồ sơ xét tuyển trực tuyến hoặc trực tiếp tại trường. "
        "Hồ sơ gồm phiếu đăng ký, bản sao học bạ và bản sao căn cước công dân. " * 25),
}


def api(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(HOST + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama báo lỗi {e.code}: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        sys.exit(f"Không kết nối được Ollama ở {HOST}: {e.reason}")


def think_option(model):
    """Tắt suy nghĩ nếu model có; gpt-oss không tắt hẳn được nên đặt mức thấp."""
    if "thinking" not in api("/api/show", {"model": model}).get("capabilities", []):
        return {}
    return {"think": "low" if "gpt-oss" in model else False}


def chat(model, prompt, think, temperature=0.2, seed=42, num_predict=1024):
    return api("/api/chat", {
        "model": model, "stream": False, "keep_alive": "5m", **think,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"num_ctx": NUM_CTX, "temperature": temperature,
                    "seed": seed, "num_predict": num_predict}})


def rate(r, kind):
    n, ns = r.get(f"{kind}_count", 0), r.get(f"{kind}_duration", 0)
    return n / ns * 1e9 if ns else 0.0


def gpu_state(model):
    for m in api("/api/ps").get("models", []):
        if model in (m.get("name"), m.get("model")):
            return m["size_vram"] / 1e9, 100 * m["size_vram"] / max(m["size"], 1)
    return 0.0, 0.0


def each_model(models):
    """Nạp từng model, làm nóng, trả ra cho bước đo, rồi nhả VRAM."""
    others = [m["name"] for m in api("/api/ps").get("models", []) if m["name"] not in models]
    if others:
        print("CẢNH BÁO: model khác đang nằm trong VRAM:", ", ".join(others))
    for model in models:
        print(f"\n=== {model} ===", flush=True)
        try:
            think = think_option(model)
            chat(model, "Chào bạn", think, num_predict=10)
        except RuntimeError as e:
            print("BỎ QUA:", e)
            continue
        gb, pct = gpu_state(model)
        print(f"VRAM {gb:.1f} GB, {pct:.0f}% GPU")
        if pct < 99:
            print("CẢNH BÁO: model tràn sang CPU, số tốc độ không phản ánh đúng card.")
        try:
            yield model, think, gb, pct
        finally:
            api("/api/generate", {"model": model, "keep_alive": 0})


def save(name, rows):
    if not rows:
        sys.exit("Không có kết quả nào để ghi.")
    with open(name, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Excel đọc đúng dấu
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\nĐã ghi", name)


def load(name):
    if not os.path.exists(name):
        sys.exit(f"Chưa có {name}, hãy chạy bước tạo ra file này trước.")
    with open(name, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    # Excel bản tiếng Việt có thể lưu lại bằng dấu chấm phẩy
    sep = ";" if text.split("\n", 1)[0].count(";") > text.split("\n", 1)[0].count(",") else ","
    return list(csv.DictReader(text.splitlines(True), delimiter=sep))


def speed(models):
    rows = []
    for model, think, gb, pct in each_model(models):
        for label, prompt in SPEED_PROMPTS.items():
            for i in range(1, 4):
                # Đổi chữ đầu prompt để Ollama không dùng lại cache, nếu không prefill sẽ sai
                r = chat(model, f"[{time.time_ns()}] {prompt}", think, num_predict=300)
                row = dict(model=model, prompt=label, lan=i, vram_gb=round(gb, 1), gpu_pct=round(pct),
                           token_vao=r.get("prompt_eval_count", 0), token_ra=r.get("eval_count", 0),
                           prefill_tok_s=round(rate(r, "prompt_eval"), 1),
                           decode_tok_s=round(rate(r, "eval"), 1))
                rows.append(row)
                print(f"{label:5} lần {i}: vào {row['token_vao']:5} token, "
                      f"prefill {row['prefill_tok_s']:8} tok/s, decode {row['decode_tok_s']:6} tok/s", flush=True)
    save("speed.csv", rows)


def temp(models):
    rows, q = [], "Viết một câu khẩu hiệu tuyển sinh cho ngành Công nghệ thông tin. Chỉ trả về câu khẩu hiệu."
    for model, think, *_ in each_model(models[:1]):
        for t in (0, 0.7, 1.5):
            for i in range(1, 4):
                a = chat(model, q, think, temperature=t, seed=i)["message"]["content"].strip()
                rows.append(dict(model=model, temperature=t, lan=i, tra_loi=a))
                print(f"T={t:<4} lần {i}: {a}", flush=True)
    save("temp.csv", rows)


def quality(models):
    with open("prompts.json", encoding="utf-8") as f:
        prompts = json.load(f)
    todo = [p["id"] for p in prompts if "<<" in p["prompt"]]
    if todo:
        sys.exit("prompts.json còn chỗ <<...>> chưa điền ở câu: " + ", ".join(todo))
    if os.path.exists("cham.csv") and any(r["dung"].strip() for r in load("cham.csv")):
        sys.exit("cham.csv đã có điểm. Đổi tên file đó trước khi chạy lại để khỏi mất điểm.")
    rows = []
    for model, think, *_ in each_model(models):
        for p in prompts:
            r = chat(model, p["prompt"], think, num_predict=2048)
            rows.append(dict(ma="", model=model, id=p["id"], nhom=p["nhom"], cau_hoi=p["prompt"],
                             tra_loi=r["message"]["content"].strip()))
            cut = "  (BỊ CẮT vì quá dài)" if r.get("done_reason") == "length" else ""
            print(f"{p['id']}: {r.get('eval_count', 0)} token{cut}", flush=True)
    random.shuffle(rows)
    rows.sort(key=lambda r: r["id"])        # cùng câu hỏi đứng cạnh nhau, thứ tự model vẫn ngẫu nhiên
    for n, r in enumerate(rows, 1):
        r["ma"] = f"R{n:03}"
    save("quality.csv", rows)
    save("cham.csv", [dict(ma=r["ma"], nhom=r["nhom"], cau_hoi=r["cau_hoi"], tra_loi=r["tra_loi"],
                           dung="", tieng_viet="", yeu_cau="", bia="") for r in rows])
    print("Mở cham.csv để chấm. ĐỪNG mở quality.csv trước khi chấm xong vì file đó có tên model.")


def report(_):
    key = {r["ma"]: r for r in load("quality.csv")}
    scores, bia, thieu = {}, {}, 0
    for r in load("cham.csv"):
        m = key[r["ma"]]["model"]
        try:
            pts = [float(r[c].replace(",", ".")) for c in ("dung", "tieng_viet", "yeu_cau")]
        except ValueError:
            thieu += 1
            continue
        scores.setdefault(m, []).append(pts)
        if r["nhom"] == "khong_ngu_canh":
            b = bia.setdefault(m, [0, 0])
            b[0] += r["bia"].strip().lower() in ("1", "x", "co", "có")
            b[1] += 1
    if thieu:
        print(f"CẢNH BÁO: {thieu} câu chưa chấm đủ 3 cột, không tính vào bảng.\n")
    sp = {}
    for r in load("speed.csv"):
        sp.setdefault(r["model"], []).append(r)
    print("| Model | VRAM (GB) | % GPU | Prefill tok/s | Decode tok/s | Đúng | Tiếng Việt | Yêu cầu | TB | Câu bịa |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m, pts in sorted(scores.items(), key=lambda kv: -st.mean(map(st.mean, kv[1]))):
        s = sp.get(m, [])
        # Prefill lấy từ prompt dài: prompt ngắn quá ít token nên số dao động mạnh
        pre = [float(x["prefill_tok_s"]) for x in s if x["prompt"] == "dai"]
        dec = [float(x["decode_tok_s"]) for x in s]
        c = [st.mean(x) for x in zip(*pts)]
        b = bia.get(m, [0, 0])
        print(f"| {m} | {s[0]['vram_gb'] if s else '-'} | {s[0]['gpu_pct'] if s else '-'} | "
              f"{f'{st.median(pre):.0f}' if pre else '-'} | {f'{st.median(dec):.0f}' if dec else '-'} | "
              f"{c[0]:.1f} | {c[1]:.1f} | {c[2]:.1f} | {st.mean(c):.2f} | {b[0]}/{b[1]} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["speed", "temp", "quality", "report"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    {"speed": speed, "temp": temp, "quality": quality, "report": report}[a.lenh](a.models)
