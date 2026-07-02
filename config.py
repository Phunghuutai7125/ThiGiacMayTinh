"""
config.py — Cấu hình toàn bộ project
Chỉ cần sửa file này, các file khác tự nhận.
"""

import os

# ─────────────────────────────────────────────
# ĐỔI ĐƯỜNG DẪN NÀY CHO ĐÚNG MÁY BẠN
# ─────────────────────────────────────────────
DATA_ROOT   = r"D:\ThiGiacC\BTL\archive\Real Life Violence Dataset"
FRAMES_DIR  = r"D:\ThiGiacC\BTL\frames"
RESULTS_DIR = r"D:\ThiGiacC\BTL\results"
# ─────────────────────────────────────────────

# Tên thư mục nhãn trong dataset
CLASS_DIRS = {
    "Violence":    1,
    "NonViolence": 0,
}

# Tham số extract frame
FPS_EXTRACT        = 2    # frame/giây lấy ra
MAX_FRAMES_PER_VIDEO = 10  # tối đa mỗi video

# CLIP model
CLIP_MODEL = "ViT-B/32"

# Text prompts — thay đổi để thử nghiệm
TEXT_PROMPTS = {
    "violence": [
        "a fight between people",
        "people hitting and punching each other",
        "violent physical altercation",
        "people kicking and beating someone",
        "aggressive violent attack",
    ],
    "non_violence": [
        "people walking normally",
        "students studying peacefully",
        "people standing and talking calmly",
        "normal everyday activities",
        "peaceful crowd of people",
    ],
}

# Train/test split
TEST_SIZE   = 0.2
RANDOM_SEED = 42

# SVM
SVM_C     = 10
SVM_GAMMA = "scale"

# Web app
WEB_PORT = 5000

# Tạo thư mục nếu chưa có
os.makedirs(FRAMES_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
# AIzaSyCngDJdJPZcp5pQ__v49OtL1I4rXMNS2nE