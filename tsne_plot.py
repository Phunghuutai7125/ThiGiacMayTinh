"""
tsne_plot.py — Vẽ t-SNE từ embeddings đã lưu sẵn
Chạy: python tsne_plot.py
KHÔNG cần chạy lại step2 — đọc cache X_embeddings.npy
Chạy khoảng 2-3 phút trên CPU.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import os
import wandb
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from config import RESULTS_DIR, CLASS_DIRS

# ============================================================
WANDB_API_KEY  = "your_wandb_api_key_here"   # dán key wandb vào
WANDB_PROJECT  = "violence-detection-btl"
RANDOM_SEED    = 42
# ============================================================

def load_data():
    X_path = os.path.join(RESULTS_DIR, "X_embeddings.npy")
    y_path = os.path.join(RESULTS_DIR, "y_labels.npy")

    if os.path.exists(X_path) and os.path.exists(y_path):
        print("  📂 Load từ cache X_embeddings.npy ...")
        X = np.load(X_path)
        y = np.load(y_path)
        return X, y

    # Fallback: thử đọc từ X_test
    X_test = os.path.join(RESULTS_DIR, "X_test.npy")
    y_true = os.path.join(RESULTS_DIR, "y_true.npy")
    if os.path.exists(X_test) and os.path.exists(y_true):
        print("  📂 Load từ X_test.npy ...")
        X = np.load(X_test)
        y = np.load(y_true)
        return X, y

    print("  [LỖI] Không tìm thấy cache!")
    print("  → Chạy step2_train_wandb.py trước rồi thử lại.")
    return None, None


def plot_tsne(X, y, out_path):
    print(f"  Tính t-SNE (n={len(X)}, dim={X.shape[1]}) ...")
    print("  Đây mất ~2-3 phút trên CPU, bình thường nhé...")

    # Chuẩn hóa trước khi t-SNE
    X_sc = StandardScaler().fit_transform(X)

    tsne = TSNE(
        n_components=2,
        perplexity=40,
        max_iter=1000,
        random_state=RANDOM_SEED,
        verbose=1,
    )
    X_2d = tsne.fit_transform(X_sc)

    # ── Vẽ ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#F8F9FB")
    ax.set_facecolor("#F8F9FB")

    colors  = {1: "#E24B4A", 0: "#1D9E75"}
    markers = {1: "o",       0: "^"}
    labels  = {1: "Violence (n=1000)", 0: "NonViolence (n=1000)"}

    for cls in [0, 1]:
        mask = y == cls
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=colors[cls], marker=markers[cls],
            s=18, alpha=0.55, linewidths=0.3,
            edgecolors=colors[cls],
            label=labels[cls], zorder=2
        )

    # Annotations for clusters
    for cls in [0, 1]:
        mask = y == cls
        cx, cy = X_2d[mask, 0].mean(), X_2d[mask, 1].mean()
        txt = ax.text(cx, cy, labels[cls].split(" ")[0],
                      fontsize=11, fontweight="bold",
                      color=colors[cls], ha="center", va="center", zorder=3)
        txt.set_path_effects([
            pe.withStroke(linewidth=3, foreground="#F8F9FB")
        ])

    ax.set_xlabel("t-SNE Dimension 1", fontsize=12, color="#555")
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12, color="#555")
    ax.set_title("t-SNE of CLIP Embeddings\n(Violence vs NonViolence)",
                 fontsize=13, fontweight="bold", color="#222", pad=12)

    ax.legend(loc="best", fontsize=10, framealpha=0.85,
              edgecolor="#CCCCCC", facecolor="#FFFFFF")
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Lưu: {out_path}")
    return out_path


def main():
    print("=" * 55)
    print("  T-SNE VISUALIZATION")
    print("=" * 55)

    X, y = load_data()
    if X is None:
        return

    print(f"\n  Dữ liệu: {len(X)} videos | dim={X.shape[1]}")
    print(f"  Violence: {y.sum()} | NonViolence: {(y==0).sum()}")

    out_path = os.path.join(RESULTS_DIR, "tsne_embeddings.png")
    plot_tsne(X, y, out_path)

    # Upload lên WandB
    try:
        wandb.login(key=WANDB_API_KEY)
        run = wandb.init(
            project=WANDB_PROJECT,
            name="tsne-visualization",
            config={"method": "t-SNE", "perplexity": 40, "seed": RANDOM_SEED}
        )
        run.log({"charts/tsne_embeddings": wandb.Image(out_path,
            caption="t-SNE of CLIP embeddings — Violence vs NonViolence")})
        run.finish()
        print("  📊 Đã upload lên WandB!")
    except Exception as e:
        print(f"  [WandB] Bỏ qua: {e}")

    print(f"\n  → Mở file: {out_path}")
    print("  → Hai cụm tách biệt = CLIP embeddings có tính phân biệt tốt!\n")


if __name__ == "__main__":
    main()