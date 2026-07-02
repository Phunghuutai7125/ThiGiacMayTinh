"""
step2_train.py — CLIP embedding + train SVM + đánh giá
Chạy: python step2_train.py
"""

import os, pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
import clip
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

from config import (
    FRAMES_DIR, RESULTS_DIR, CLASS_DIRS, CLIP_MODEL,
    TEXT_PROMPTS, TEST_SIZE, RANDOM_SEED, SVM_C, SVM_GAMMA,
)

# ── device ────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"


# ── helpers ───────────────────────────────────────────────
def load_clip():
    print(f"  Loading CLIP ({CLIP_MODEL}) trên {device} ...")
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
            embs[name] = e.mean(0)
    return embs


def encode_image(model, preprocess, img_path: Path):
    img = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        e = model.encode_image(img)
        e = e / e.norm(dim=-1, keepdim=True)
    return e.squeeze(0).cpu().numpy()


def build_dataset(model, preprocess):
    """Trả về X (N, 512), y (N,), video_ids (N,)"""
    X, y, ids = [], [], []
    for cls_name, label in CLASS_DIRS.items():
        cls_dir = Path(FRAMES_DIR) / cls_name
        if not cls_dir.exists():
            print(f"\n[LỖI] Chưa có frames tại {cls_dir}")
            print("  → Hãy chạy step1_extract.py trước!")
            continue

        video_dirs = sorted([d for d in cls_dir.iterdir() if d.is_dir()])
        print(f"\n  [{cls_name}]  {len(video_dirs)} video")

        for vd in tqdm(video_dirs, desc=f"    encode", ncols=70):
            frames = sorted(vd.glob("*.jpg"))
            if not frames:
                continue
            embeds = [encode_image(model, preprocess, fp) for fp in frames]
            X.append(np.mean(embeds, axis=0))
            y.append(label)
            ids.append(vd.name)

    return np.array(X), np.array(y), ids


def plot_confusion(cm, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["NonViolence", "Violence"],
                yticklabels=["NonViolence", "Violence"], ax=ax)
    ax.set_title("Confusion Matrix", fontweight="bold")
    ax.set_ylabel("Thực tế")
    ax.set_xlabel("Dự đoán")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  📊  Confusion matrix → {out_path}")


def print_metrics(y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n  {'Metric':<18} {'Giá trị':>9}")
    print(f"  {'─'*28}")
    print(f"  {'Accuracy':<18} {acc*100:>8.2f}%")
    print(f"  {'Precision':<18} {prec*100:>8.2f}%")
    print(f"  {'Recall':<18} {rec*100:>8.2f}%")
    print(f"  {'F1-Score':<18} {f1*100:>8.2f}%")
    print(f"  {'─'*28}")
    print()
    print(classification_report(y_true, y_pred,
          target_names=["NonViolence", "Violence"], digits=4))

    if acc >= 0.85:
        print(f"  ✅  Tốt! Accuracy = {acc*100:.1f}%")
    elif acc >= 0.70:
        print(f"  ⚠️   Khá. Accuracy = {acc*100:.1f}% — thử sửa TEXT_PROMPTS hoặc thêm frames")
    else:
        print(f"  ❌  Accuracy = {acc*100:.1f}% — kiểm tra lại data hoặc prompts")

    return acc, prec, rec, f1


# ── main ──────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  BƯỚC 2 — CLIP EMBEDDING + TRAIN SVM + ĐÁNH GIÁ")
    print("=" * 55)

    model, preprocess = load_clip()
    text_embs = encode_texts(model)

    print("\n  Thu thập embeddings...")
    X, y, ids = build_dataset(model, preprocess)

    if len(X) == 0:
        print("\n  [LỖI] Không có dữ liệu — chạy step1_extract.py trước!")
        return

    print(f"\n  Tổng: {len(X)} video "
          f"| Violence: {y.sum()} | NonViolence: {(y==0).sum()}")

    # ── Split ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── SVM ──────────────────────────────────────────────
    print("\n  Training SVM (RBF kernel)...")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    svm = SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA,
              probability=True, random_state=RANDOM_SEED)
    svm.fit(X_tr, y_train)
    y_pred = svm.predict(X_te)

    # ── Zero-shot (so sánh) ───────────────────────────────
    v_emb  = text_embs["violence"].cpu().numpy()
    nv_emb = text_embs["non_violence"].cpu().numpy()
    zs_pred = np.array([
        1 if np.dot(e, v_emb) > np.dot(e, nv_emb) else 0
        for e in X_test
    ])

    # ── Kết quả ──────────────────────────────────────────
    print("\n" + "─"*55)
    print("  KẾT QUẢ — CLIP + SVM")
    print("─"*55)
    acc, prec, rec, f1 = print_metrics(y_test, y_pred)

    print("─"*55)
    print("  SO SÁNH — Zero-shot vs SVM")
    print("─"*55)
    zs_acc = accuracy_score(y_test, zs_pred)
    sv_acc = accuracy_score(y_test, y_pred)
    print(f"  Zero-shot accuracy : {zs_acc*100:.2f}%")
    print(f"  SVM     accuracy   : {sv_acc*100:.2f}%")
    print(f"  Cải thiện          : +{(sv_acc-zs_acc)*100:.2f}%")

    # ── Lưu model & kết quả ──────────────────────────────
    model_path = os.path.join(RESULTS_DIR, "svm_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"svm": svm, "scaler": scaler}, f)

    np.save(os.path.join(RESULTS_DIR, "y_true.npy"), y_test)
    np.save(os.path.join(RESULTS_DIR, "y_pred.npy"), y_pred)
    np.save(os.path.join(RESULTS_DIR, "X_test.npy"),  X_test)

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, os.path.join(RESULTS_DIR, "confusion_matrix.png"))

    # Lưu metrics tóm tắt
    with open(os.path.join(RESULTS_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"Accuracy : {acc*100:.2f}%\n")
        f.write(f"Precision: {prec*100:.2f}%\n")
        f.write(f"Recall   : {rec*100:.2f}%\n")
        f.write(f"F1-Score : {f1*100:.2f}%\n")
        f.write(f"Zero-shot: {zs_acc*100:.2f}%\n")

    print(f"\n  💾  Model   → {model_path}")
    print(f"  📁  Results → {RESULTS_DIR}")
    print(f"\n  → Chạy web app: python step3_app.py\n")


if __name__ == "__main__":
    main()
