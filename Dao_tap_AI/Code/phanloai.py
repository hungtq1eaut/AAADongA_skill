from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import hashlib

ROOT = Path(r"D:\course_khoahoc_thuyloi\BTLTLU\seed-classification\data\LZUPSD")   # sửa thành đường dẫn thật
rows = []
for f in ROOT.rglob("*"):
    if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        rows.append({"path": str(f.relative_to(ROOT)), "label": f.parent.name})
df = pd.DataFrame(rows)
print(len(df), df["label"].nunique())   # kỳ vọng: 4496 88

counts = df["label"].value_counts()          # đếm số ảnh mỗi lớp, sắp từ nhiều đến ít
print(counts.describe())
print("\n5 lớp ít ảnh nhất:\n", counts.tail(5))
print("\n5 lớp nhiều ảnh nhất:\n", counts.head(5))

counts.sort_values().plot(kind="barh", figsize=(9, 16), fontsize=7)
plt.axvline(counts.mean(), color="red", linestyle="--",
            label=f"Trung bình = {counts.mean():.1f}")
plt.xlabel("Số ảnh")
plt.legend()
plt.tight_layout()
plt.savefig("so_anh_moi_lop.png", dpi=120)
# plt.show()   # tắt cửa sổ pop-up, xem file PNG trong VS Code thay thế

def doc_thong_tin(p):
    with Image.open(ROOT / p) as im:      # "with" để đọc xong là đóng file ngay
        return im.size[0], im.size[1], im.mode

df["w"], df["h"], df["mode"] = zip(*[doc_thong_tin(p) for p in df["path"]])
df["ratio"] = (df["w"] / df["h"]).round(2)   # tỷ lệ khung: 1.0 = vuông

print("\n--- Bước 3: kích thước ảnh ---")
print("Số kích thước khác nhau:", df[["w", "h"]].drop_duplicates().shape[0])
print(df[["w", "h"]].value_counts().head(10))
print(df[["w", "h", "ratio"]].describe())
#print(df["mode"].value_counts())       # bước 4 đề nghị đóng lại 
# labels = sorted(df["label"].unique())
# for k in range(0, len(labels), 8):                 # 8 lớp mỗi trang -> 11 trang
#     nhom = labels[k:k + 8]
#     fig, axes = plt.subplots(len(nhom), 6, figsize=(9, 2.2 * len(nhom)))
#     for i, lb in enumerate(nhom):
#         mau = df[df.label == lb].sample(6, random_state=0)["path"]
#         for j, p in enumerate(mau):
#             axes[i, j].imshow(Image.open(ROOT / p)); axes[i, j].axis("off")
#         axes[i, 0].set_title(lb, fontsize=8, loc="left")
#     plt.tight_layout()
#     plt.savefig(f"mau_{k // 8 + 1:02d}.png", dpi=100)
#     plt.close()                                     # giải phóng bộ nhớ sau mỗi trang


print("\n--- Bước 5: tìm ảnh trùng ---")
df["md5"] = [hashlib.md5((ROOT / p).read_bytes()).hexdigest() for p in df["path"]]

trung = df[df.duplicated("md5", keep=False)].sort_values("md5")
print("Số ảnh nằm trong nhóm trùng:", len(trung))
print("Số nhóm trùng:", trung["md5"].nunique())

# Cùng một ảnh nhưng mang 2 nhãn khác nhau -> lỗi gán nhãn
so_lop = trung.groupby("md5")["label"].nunique()
print("Nhóm trùng nằm ở nhiều lớp khác nhau:", (so_lop > 1).sum())

trung[["md5", "label", "path"]].to_csv("anh_trung_md5.csv", index=False)
print("Bước 5 xong: danh sách ảnh trùng lưu ở anh_trung_md5.csv")