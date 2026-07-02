"""
step1_extract.py — Trích xuất frames từ toàn bộ video
Chạy: python step1_extract.py
"""

import cv2
import os
from pathlib import Path
from tqdm import tqdm
from config import DATA_ROOT, FRAMES_DIR, CLASS_DIRS, FPS_EXTRACT, MAX_FRAMES_PER_VIDEO


def extract_video(video_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    interval = max(1, int(fps / FPS_EXTRACT))
    idx, saved = 0, 0

    while saved < MAX_FRAMES_PER_VIDEO:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % interval == 0:
            frame = cv2.resize(frame, (224, 224))
            cv2.imwrite(str(out_dir / f"f{saved:03d}.jpg"), frame)
            saved += 1
        idx += 1

    cap.release()
    return saved


def main():
    print("=" * 55)
    print("  BƯỚC 1 — EXTRACT FRAMES")
    print("=" * 55)

    total_videos = total_frames = 0

    for cls_name in CLASS_DIRS:
        cls_dir = Path(DATA_ROOT) / cls_name
        if not cls_dir.exists():
            print(f"\n[LỖI] Không tìm thấy: {cls_dir}")
            print("  → Kiểm tra lại đường dẫn DATA_ROOT trong config.py")
            continue

        videos = (list(cls_dir.glob("*.avi")) +
                  list(cls_dir.glob("*.mp4")) +
                  list(cls_dir.glob("*.mkv")))

        print(f"\n[{cls_name}]  {len(videos)} video tìm thấy")

        for vp in tqdm(videos, desc=f"  {cls_name}", ncols=70):
            out = Path(FRAMES_DIR) / cls_name / vp.stem
            n = extract_video(vp, out)
            total_frames += n
            total_videos += 1

    print(f"\n{'─'*55}")
    print(f"  ✅  Xong!  {total_videos} video  →  {total_frames} frames")
    print(f"  📁  Lưu tại: {FRAMES_DIR}")
    print(f"{'─'*55}\n")
    print("  → Chạy tiếp:  python step2_train.py")


if __name__ == "__main__":
    main()
