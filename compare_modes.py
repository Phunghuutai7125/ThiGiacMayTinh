"""
compare_modes.py — So sánh 3 chế độ phân loại
1. Chỉ Text  (text-only: random image embedding)
2. Chỉ Image (image-only: không dùng text, dùng SVM trên embedding)
3. Kết hợp  (CLIP text + image → SVM)

Không cần chạy lại bước 1 hay 2 — đọc lại data đã lưu!
Chạy: python compare_modes.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb
import clip
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from config import (
    FRAMES_DIR, RESULTS_DIR, CLASS_DIRS, CLIP_MODEL,
    TEXT_PROMPTS, TEST_SIZE, RANDOM_SEED, SVM_C, SVM_GAMMA,
)

# ============================================================
WANDB_API_KEY  = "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"   # dán key wandb vào đây
WANDB_PROJECT  = "violence-detection-btl"
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"


# ── Load CLIP ─────────────────────────────────────────────
def load_clip():
    print(f"  Loading CLIP ({CLIP_MODEL})...")
    m, pre = clip.load(CLIP_MODEL, device=device)
    m.eval()
    return m, pre


def encode_texts(model):
    embs = {}
    for name, prompts in TEXT_PROMPTS.items():
        tokens = clip.tokenize(prompts).to(device)
        with torch.no_grad():
            e = model.encode_text(tokens)
            e = e / e.norm(dim=-1, keepdim=True)
            embs[name] = e.mean(0).cpu().numpy()
    return embs


# ── Load embeddings đã lưu hoặc tính lại ─────────────────
def load_or_build(model, preprocess):
    cache = os.path.join(RESULTS_DIR, "X_embeddings.npy")
    cache_y = os.path.join(RESULTS_DIR, "y_labels.npy")

    if os.path.exists(cache) and os.path.exists(cache_y):
        print("  📂 Load embeddings từ cache...")
        X = np.load(cache)
        y = np.load(cache_y)
        return X, y

    print("  Tính embeddings lần đầu...")
    from PIL import Image as PILImage

    X, y = [], []
    for cls_name, label in CLASS_DIRS.items():
        cls_dir = Path(FRAMES_DIR) / cls_name
        if not cls_dir.exists():
            continue
        video_dirs = sorted([d for d in cls_dir.iterdir() if d.is_dir()])
        print(f"\n  [{cls_name}] {len(video_dirs)} video")
        for vd in tqdm(video_dirs, desc=f"  {cls_name}", ncols=70):
            frames = sorted(vd.glob("*.jpg"))
            if not frames:
                continue
            embeds = []
            for fp in frames:
                img = preprocess(PILImage.open(fp).convert("RGB")).unsqueeze(0).to(device)
                with torch.no_grad():
                    e = model.encode_image(img)
                    e = e / e.norm(dim=-1, keepdim=True)
                embeds.append(e.squeeze(0).cpu().numpy())
            X.append(np.mean(embeds, axis=0))
            y.append(label)

    X, y = np.array(X), np.array(y)
    np.save(cache, X)
    np.save(cache_y, y)
    return X, y


# ── 3 chế độ ──────────────────────────────────────────────
def mode_text_only(X_test, y_test, text_embs):
    """
    Chỉ dùng Text: không nhìn ảnh thật.
    Tạo image embedding ngẫu nhiên → chỉ dựa vào text similarity.
    Tức là: classify bằng cách hỏi 'frame trung bình giống text nào hơn'
    nhưng không có thông tin ảnh thật → baseline thấp.
    """
    v_e  = text_embs["violence"]
    nv_e = text_embs["non_violence"]

    # Dùng vector random để giả lập "không có ảnh"
    rng = np.random.RandomState(RANDOM_SEED)
    preds = []
    for _ in range(len(y_test)):
        rand_emb = rng.randn(512).astype(np.float32)
        rand_emb = rand_emb / (np.linalg.norm(rand_emb) + 1e-8)
        sim_v  = np.dot(rand_emb, v_e)
        sim_nv = np.dot(rand_emb, nv_e)
        preds.append(1 if sim_v > sim_nv else 0)

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, zero_division=0)
    return acc, f1, preds


def mode_image_only(X_train, X_test, y_train, y_test):
    """
    Chỉ dùng Image embedding → SVM, không dùng text prompts.
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    svm = SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA,
              probability=True, random_state=RANDOM_SEED)
    svm.fit(X_tr, y_train)
    preds = svm.predict(X_te)

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, zero_division=0)
    return acc, f1, preds


def mode_combined(X_train, X_test, y_train, y_test, text_embs):
    """
    Kết hợp Image embedding + Text similarity score → SVM.
    """
    v_e  = text_embs["violence"]
    nv_e = text_embs["non_violence"]

    def augment(X):
        sim_v  = X @ v_e
        sim_nv = X @ nv_e
        return np.column_stack([X, sim_v, sim_nv])

    X_tr_aug = augment(X_train)
    X_te_aug = augment(X_test)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_aug)
    X_te_sc = scaler.transform(X_te_aug)

    svm = SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA,
              probability=True, random_state=RANDOM_SEED)
    svm.fit(X_tr_sc, y_train)
    preds = svm.predict(X_te_sc)

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, zero_division=0)
    return acc, f1, preds


# ── Chart ─────────────────────────────────────────────────
def plot_comparison(results: dict, path: str):
    labels  = list(results.keys())
    accs    = [v["accuracy"] * 100 for v in results.values()]
    f1s     = [v["f1"] * 100 for v in results.values()]
    colors  = ["#ff6b6b", "#4ecdc4", "#4b6fff"]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, accs, width, label="Accuracy", color=colors, alpha=0.85)
    bars2 = ax.bar(x + width/2, f1s,  width, label="F1-Score", color=colors, alpha=0.5,
                   edgecolor=colors, linewidth=1.5)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Score (%)")
    ax.set_title("So sánh 3 chế độ phân loại", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  📊 Chart lưu tại: {path}")


# ── main ──────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  SO SÁNH 3 CHẾ ĐỘ PHÂN LOẠI")
    print("=" * 55)

    wandb.login(key=WANDB_API_KEY)
    run = wandb.init(
        project=WANDB_PROJECT,
        name="compare-text-image-combined",
        config={"mode": "comparison", "model": CLIP_MODEL}
    )

    model, preprocess = load_clip()
    text_embs = encode_texts(model)
    X, y = load_or_build(model, preprocess)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    print(f"\n  Train: {len(X_train)}  |  Test: {len(X_test)}")
    print("\n  Đang chạy 3 chế độ...\n")

    # Chạy 3 chế độ
    acc_t,  f1_t,  _ = mode_text_only(X_test, y_test, text_embs)
    print(f"  [1] Chỉ Text    → Accuracy: {acc_t*100:.2f}%  F1: {f1_t*100:.2f}%")

    acc_i,  f1_i,  _ = mode_image_only(X_train, X_test, y_train, y_test)
    print(f"  [2] Chỉ Image   → Accuracy: {acc_i*100:.2f}%  F1: {f1_i*100:.2f}%")

    acc_c,  f1_c,  _ = mode_combined(X_train, X_test, y_train, y_test, text_embs)
    print(f"  [3] Kết hợp     → Accuracy: {acc_c*100:.2f}%  F1: {f1_c*100:.2f}%")

    results = {
        "Chỉ Text":  {"accuracy": acc_t, "f1": f1_t},
        "Chỉ Image": {"accuracy": acc_i, "f1": f1_i},
        "Kết hợp":   {"accuracy": acc_c, "f1": f1_c},
    }

    # Log lên WandB
    run.log({
        "text_only/accuracy":  acc_t,
        "text_only/f1":        f1_t,
        "image_only/accuracy": acc_i,
        "image_only/f1":       f1_i,
        "combined/accuracy":   acc_c,
        "combined/f1":         f1_c,
        "improvement_over_text":  acc_c - acc_t,
        "improvement_over_image": acc_c - acc_i,
    })

    # Vẽ chart
    chart_path = os.path.join(RESULTS_DIR, "mode_comparison.png")
    plot_comparison(results, chart_path)
    run.log({"charts/mode_comparison": wandb.Image(chart_path)})

    # Bảng WandB
    table = wandb.Table(columns=["Chế độ", "Accuracy", "F1-Score"])
    table.add_data("Chỉ Text",  f"{acc_t*100:.2f}%", f"{f1_t*100:.2f}%")
    table.add_data("Chỉ Image", f"{acc_i*100:.2f}%", f"{f1_i*100:.2f}%")
    table.add_data("Kết hợp",   f"{acc_c*100:.2f}%", f"{f1_c*100:.2f}%")
    run.log({"tables/mode_comparison": table})

    print(f"\n  {'─'*50}")
    print(f"  KẾT LUẬN:")
    print(f"  Kết hợp tốt hơn Chỉ Text  : +{(acc_c-acc_t)*100:.1f}%")
    print(f"  Kết hợp tốt hơn Chỉ Image : +{(acc_c-acc_i)*100:.1f}%")
    print(f"  {'─'*50}")
    print(f"\n  ✅ Xem kết quả tại WandB!")

    run.finish()


if __name__ == "__main__":
    main()
