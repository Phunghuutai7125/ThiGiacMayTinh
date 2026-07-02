"""
step3_app.py — Web app phân tích video bạo lực
Chạy: python step3_app.py
Mở:   http://localhost:5000
"""

import os, pickle, tempfile, base64
import numpy as np
import cv2
from pathlib import Path
from PIL import Image

import torch
import clip
from flask import Flask, render_template_string, request, jsonify

from config import (
    RESULTS_DIR, CLIP_MODEL, TEXT_PROMPTS,
    FPS_EXTRACT, MAX_FRAMES_PER_VIDEO, WEB_PORT,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

# ── globals ───────────────────────────────────────────────
_model = _preprocess = _text_embs = _svm_data = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def init():
    global _model, _preprocess, _text_embs, _svm_data
    print(f"  Loading CLIP ({CLIP_MODEL}) on {_device}...")
    _model, _preprocess = clip.load(CLIP_MODEL, device=_device)
    _model.eval()

    _text_embs = {}
    for name, prompts in TEXT_PROMPTS.items():
        toks = clip.tokenize(prompts).to(_device)
        with torch.no_grad():
            e = _model.encode_text(toks)
            e = e / e.norm(dim=-1, keepdim=True)
            _text_embs[name] = e.mean(0)

    svm_path = os.path.join(RESULTS_DIR, "svm_model.pkl")
    if os.path.exists(svm_path):
        with open(svm_path, "rb") as f:
            _svm_data = pickle.load(f)
        print("  SVM model loaded ✓")
    else:
        print("  SVM không có → dùng zero-shot")


def _encode_img(img_pil):
    t = _preprocess(img_pil).unsqueeze(0).to(_device)
    with torch.no_grad():
        e = _model.encode_image(t)
        e = e / e.norm(dim=-1, keepdim=True)
    return e.squeeze(0).cpu().numpy()


def predict_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    interval = max(1, int(fps / FPS_EXTRACT))
    idx = saved = 0
    frames_pil, thumb_b64 = [], None

    while saved < MAX_FRAMES_PER_VIDEO:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % interval == 0:
            rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            frames_pil.append(pil)
            if saved == 0:
                _, buf = cv2.imencode(".jpg", cv2.resize(frame, (320, 240)))
                thumb_b64 = base64.b64encode(buf).decode()
            saved += 1
        idx += 1
    cap.release()

    if not frames_pil:
        return None

    embeds = [_encode_img(f) for f in frames_pil]
    mean_e = np.mean(embeds, axis=0)

    v_e  = _text_embs["violence"].cpu().numpy()
    nv_e = _text_embs["non_violence"].cpu().numpy()

    frame_scores = [
        round(float(np.dot(e, v_e) / (abs(np.dot(e, v_e)) + abs(np.dot(e, nv_e)) + 1e-8)) * 100, 1)
        for e in embeds
    ]

    if _svm_data:
        sc  = _svm_data["scaler"]
        svm = _svm_data["svm"]
        x   = sc.transform([mean_e])
        label = int(svm.predict(x)[0])
        prob  = svm.predict_proba(x)[0]
        conf  = round(float(prob[label]) * 100, 1)
        method = "CLIP + SVM"
    else:
        sim_v  = float(np.dot(mean_e, v_e))
        sim_nv = float(np.dot(mean_e, nv_e))
        label  = 1 if sim_v > sim_nv else 0
        conf   = round(max(sim_v, sim_nv) / (abs(sim_v) + abs(sim_nv) + 1e-8) * 100, 1)
        method = "Zero-shot"

    return {
        "label":        label,
        "label_name":   "Violence" if label == 1 else "NonViolence",
        "confidence":   conf,
        "frame_scores": frame_scores,
        "n_frames":     len(frames_pil),
        "method":       method,
        "thumb":        thumb_b64,
    }


# ── HTML ──────────────────────────────────────────────────
PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Violence Detection · CLIP</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=IBM+Plex+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#08080b;--s1:#0f0f14;--s2:#16161d;--b1:#23232e;--b2:#2e2e3e;
  --v:#ff3b5c;--nv:#00e5a0;--blue:#4b6fff;--amber:#ffb830;
  --txt:#eeeef5;--muted:#7070a0;--mono:'IBM Plex Mono',monospace;
  --sans:'DM Sans',sans-serif;--display:'Syne',sans-serif;
}
*{margin:0;padding:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--txt);font-family:var(--sans);min-height:100vh;overflow-x:hidden}

/* grid overlay */
body::before{
  content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(75,111,255,.03)1px,transparent 1px),
    linear-gradient(90deg,rgba(75,111,255,.03)1px,transparent 1px);
  background-size:48px 48px;
}

/* noise texture */
body::after{
  content:'';position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.025;
  background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='4'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

.page{position:relative;z-index:1;max-width:900px;margin:0 auto;padding:56px 28px 96px}

/* ── header ── */
header{margin-bottom:64px}
.eyebrow{font-family:var(--mono);font-size:11px;color:var(--blue);letter-spacing:.18em;text-transform:uppercase;margin-bottom:16px;display:flex;align-items:center;gap:10px}
.eyebrow::before{content:'';width:24px;height:1px;background:var(--blue)}
h1{font-family:var(--display);font-size:clamp(32px,5vw,56px);font-weight:800;line-height:1.05;letter-spacing:-.02em}
h1 .accent{color:var(--v)}
.tagline{margin-top:10px;color:var(--muted);font-size:15px;font-weight:300}
.badges{display:flex;gap:8px;margin-top:18px;flex-wrap:wrap}
.badge{font-family:var(--mono);font-size:10px;padding:4px 10px;border-radius:99px;background:var(--s2);border:.5px solid var(--b2);color:var(--muted);letter-spacing:.06em}

/* ── upload area ── */
.upload-wrap{position:relative}
.drop{
  border:1.5px dashed var(--b2);border-radius:20px;
  padding:72px 32px;text-align:center;cursor:pointer;
  background:var(--s1);transition:border-color .2s,background .2s;
  position:relative;overflow:hidden;
}
.drop:hover,.drop.drag{border-color:var(--blue);background:var(--s2)}
.drop-glow{
  position:absolute;inset:0;opacity:0;
  background:radial-gradient(ellipse at 50% 110%,rgba(75,111,255,.12),transparent 70%);
  transition:opacity .3s;pointer-events:none;
}
.drop:hover .drop-glow,.drop.drag .drop-glow{opacity:1}
.drop-icon{width:56px;height:56px;margin:0 auto 16px;background:var(--s2);border-radius:14px;border:.5px solid var(--b2);display:flex;align-items:center;justify-content:center}
.drop-icon svg{width:24px;height:24px;stroke:var(--muted)}
.drop-title{font-size:16px;font-weight:500;margin-bottom:6px}
.drop-sub{font-size:13px;color:var(--muted)}
#fi{display:none}

/* ── preview row ── */
.preview-row{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:20px}
.preview-card{background:var(--s1);border:.5px solid var(--b1);border-radius:14px;overflow:hidden}
.preview-label{font-family:var(--mono);font-size:10px;color:var(--muted);padding:10px 14px;border-bottom:.5px solid var(--b1);letter-spacing:.08em}
video,img.thumb{width:100%;display:block;max-height:220px;object-fit:contain;background:#000}

/* ── button ── */
.btn-analyze{
  margin-top:18px;width:100%;padding:15px;
  background:var(--blue);color:#fff;border:none;border-radius:12px;
  font-family:var(--display);font-size:16px;font-weight:700;letter-spacing:.02em;
  cursor:pointer;transition:opacity .15s,transform .1s;
}
.btn-analyze:hover{opacity:.9}
.btn-analyze:active{transform:scale(.99)}
.btn-analyze:disabled{opacity:.3;cursor:not-allowed}

/* ── loading ── */
.loading{text-align:center;padding:48px 0}
.spin{width:36px;height:36px;border:2px solid var(--b2);border-top-color:var(--blue);border-radius:50%;animation:spin .65s linear infinite;margin:0 auto 14px}
@keyframes spin{to{transform:rotate(360deg)}}
.loading-txt{font-family:var(--mono);font-size:12px;color:var(--muted)}

/* ── result ── */
.result{margin-top:32px;animation:fadeUp .4s ease}
@keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}

.verdict{
  border-radius:18px;padding:30px 36px;
  display:grid;grid-template-columns:auto 1fr;gap:28px;align-items:center;
  border:1.5px solid;
}
.verdict.vio{background:rgba(255,59,92,.06);border-color:rgba(255,59,92,.25)}
.verdict.safe{background:rgba(0,229,160,.06);border-color:rgba(0,229,160,.25)}
.verdict-icon-wrap{width:72px;height:72px;border-radius:18px;display:flex;align-items:center;justify-content:center;font-size:36px}
.verdict.vio .verdict-icon-wrap{background:rgba(255,59,92,.12)}
.verdict.safe .verdict-icon-wrap{background:rgba(0,229,160,.12)}
.vlabel{font-family:var(--mono);font-size:10px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin-bottom:6px}
.vtitle{font-family:var(--display);font-size:28px;font-weight:800;letter-spacing:-.01em}
.verdict.vio .vtitle{color:var(--v)}
.verdict.safe .vtitle{color:var(--nv)}
.vmeta{font-size:13px;color:var(--muted);margin-top:6px}
.vmethod{display:inline-block;font-family:var(--mono);font-size:10px;padding:3px 8px;border-radius:6px;background:var(--s2);border:.5px solid var(--b2);margin-left:8px;vertical-align:middle}

/* conf bar */
.cbar-wrap{margin-top:20px}
.cbar-head{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-bottom:8px;font-family:var(--mono)}
.cbar-bg{height:5px;background:var(--b1);border-radius:99px;overflow:hidden}
.cbar-fill{height:100%;border-radius:99px;transition:width 1.1s cubic-bezier(.22,1,.36,1)}
.vio .cbar-fill{background:linear-gradient(90deg,#ff3b5c,#ff6b35)}
.safe .cbar-fill{background:linear-gradient(90deg,#00e5a0,#4b6fff)}

/* frame chart */
.chart-section{margin-top:20px;background:var(--s1);border:.5px solid var(--b1);border-radius:16px;padding:22px 24px}
.chart-head{font-family:var(--mono);font-size:10px;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;margin-bottom:18px}
.chart-bars{display:flex;align-items:flex-end;gap:8px;height:80px}
.bar{flex:1;border-radius:5px 5px 0 0;min-height:4px;transition:height .6s cubic-bezier(.34,1.56,.64,1);position:relative;cursor:default}
.bar-tip{
  position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);
  background:var(--s2);border:.5px solid var(--b2);border-radius:6px;
  padding:3px 7px;font-family:var(--mono);font-size:10px;white-space:nowrap;
  opacity:0;pointer-events:none;transition:opacity .15s;
}
.bar:hover .bar-tip{opacity:1}
.bar-lbl{position:absolute;bottom:-18px;left:50%;transform:translateX(-50%);font-size:9px;color:var(--muted);font-family:var(--mono)}

/* stats grid */
.stats-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:16px}
.stat{background:var(--s1);border:.5px solid var(--b1);border-radius:12px;padding:14px 16px}
.stat-label{font-family:var(--mono);font-size:10px;color:var(--muted);letter-spacing:.06em;margin-bottom:6px}
.stat-val{font-family:var(--display);font-size:22px;font-weight:700}

footer{margin-top:80px;padding-top:24px;border-top:.5px solid var(--b1);display:flex;justify-content:space-between;font-family:var(--mono);font-size:11px;color:var(--muted)}
</style>
</head>
<body>
<div class="page">

<header>
  <div class="eyebrow">BTL · Thị giác máy tính</div>
  <h1>School <span class="accent">Violence</span><br>Detection</h1>
  <p class="tagline">Phân tích video thời gian thực bằng CLIP + SVM</p>
  <div class="badges">
    <span class="badge">CLIP ViT-B/32</span>
    <span class="badge">Real Life Violence Dataset</span>
    <span class="badge" id="badge-device">CPU</span>
    <span class="badge" id="badge-method">—</span>
  </div>
</header>

<div class="upload-wrap">
  <div class="drop" id="drop" onclick="document.getElementById('fi').click()">
    <div class="drop-glow"></div>
    <div class="drop-icon">
      <svg fill="none" viewBox="0 0 24 24" stroke-width="1.5"><path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"/></svg>
    </div>
    <div class="drop-title">Kéo thả video vào đây</div>
    <div class="drop-sub">Hoặc click để chọn file &nbsp;·&nbsp; .avi &nbsp;.mp4 &nbsp;.mkv</div>
    <input type="file" id="fi" accept="video/*">
  </div>

  <div class="preview-row" id="prev-row" style="display:none">
    <div class="preview-card">
      <div class="preview-label">INPUT VIDEO</div>
      <video id="vid" controls></video>
    </div>
    <div class="preview-card" id="thumb-card" style="display:none">
      <div class="preview-label">FRAME MẪU</div>
      <img class="thumb" id="thumb-img">
    </div>
  </div>

  <button class="btn-analyze" id="btn" disabled onclick="analyze()">▶ &nbsp;Phân tích video</button>
</div>

<div id="out"></div>

<footer>
  <span>CLIP · OpenAI &nbsp;·&nbsp; SVM · scikit-learn</span>
  <span id="ft-device">device: cpu</span>
</footer>
</div>

<script>
const drop=document.getElementById('drop'),fi=document.getElementById('fi');
let file=null;

drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('drag')});
drop.addEventListener('dragleave',()=>drop.classList.remove('drag'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('drag');if(e.dataTransfer.files[0])setFile(e.dataTransfer.files[0])});
fi.addEventListener('change',()=>{if(fi.files[0])setFile(fi.files[0])});

function setFile(f){
  file=f;
  document.getElementById('vid').src=URL.createObjectURL(f);
  document.getElementById('prev-row').style.display='grid';
  document.getElementById('btn').disabled=false;
  document.getElementById('out').innerHTML='';
}

async function analyze(){
  const btn=document.getElementById('btn');
  btn.disabled=true;
  document.getElementById('out').innerHTML=`
    <div class="loading">
      <div class="spin"></div>
      <div class="loading-txt">Đang trích xuất frames & chạy CLIP...</div>
    </div>`;

  const fd=new FormData();fd.append('video',file);
  try{
    const r=await fetch('/predict',{method:'POST',body:fd});
    const d=await r.json();
    if(d.error)throw new Error(d.error);
    render(d);
  }catch(e){
    document.getElementById('out').innerHTML=`<p style="color:var(--v);margin-top:20px;font-family:var(--mono);font-size:13px">Lỗi: ${e.message}</p>`;
  }
  btn.disabled=false;
}

function render(d){
  const isV=d.label===1;
  const cls=isV?'vio':'safe';
  const icon=isV?'⚠️':'✅';
  const title=isV?'PHÁT HIỆN BẠO LỰC':'KHÔNG CÓ BẠO LỰC';
  const conf=d.confidence;
  const scores=d.frame_scores||[];
  const maxS=Math.max(...scores,1);

  const bars=scores.map((s,i)=>{
    const h=Math.max(4,Math.round((s/100)*80));
    const col=s>50?'var(--v)':'var(--nv)';
    return `<div class="bar" style="height:${h}px;background:${col}">
      <div class="bar-tip">${s}%</div>
      <div class="bar-lbl">F${i+1}</div>
    </div>`;
  }).join('');

  document.getElementById('out').innerHTML=`
  <div class="result">
    <div class="verdict ${cls}">
      <div class="verdict-icon-wrap">${icon}</div>
      <div>
        <div class="vlabel">Kết quả phân tích</div>
        <div class="vtitle">${title}</div>
        <div class="vmeta">Độ tin cậy: <strong>${conf}%</strong> · ${d.n_frames} frames<span class="vmethod">${d.method}</span></div>
      </div>
    </div>

    <div class="cbar-wrap ${cls}">
      <div class="cbar-head"><span>Violence probability</span><span>${conf}%</span></div>
      <div class="cbar-bg"><div class="cbar-fill" id="cfill" style="width:0%"></div></div>
    </div>

    ${scores.length?`
    <div class="chart-section">
      <div class="chart-head">Violence score theo từng frame &nbsp;— hover để xem giá trị</div>
      <div class="chart-bars">${bars}</div>
      <div style="height:24px"></div>
    </div>`:''}

    <div class="stats-grid">
      <div class="stat"><div class="stat-label">LABEL</div><div class="stat-val" style="color:${isV?'var(--v)':'var(--nv)'};font-size:16px">${d.label_name}</div></div>
      <div class="stat"><div class="stat-label">CONFIDENCE</div><div class="stat-val">${conf}<span style="font-size:14px">%</span></div></div>
      <div class="stat"><div class="stat-label">FRAMES</div><div class="stat-val">${d.n_frames}</div></div>
      <div class="stat"><div class="stat-label">METHOD</div><div class="stat-val" style="font-size:13px;font-family:var(--mono)">${d.method}</div></div>
    </div>
  </div>`;

  if(d.thumb){
    document.getElementById('thumb-img').src='data:image/jpeg;base64,'+d.thumb;
    document.getElementById('thumb-card').style.display='block';
  }
  document.getElementById('badge-method').textContent=d.method;
  setTimeout(()=>{const f=document.getElementById('cfill');if(f)f.style.width=conf+'%'},80);
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({"error": "Không có file video"}), 400

    f    = request.files["video"]
    suf  = Path(f.filename).suffix or ".avi"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suf) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = predict_video(tmp_path)
        if result is None:
            return jsonify({"error": "Không đọc được video — kiểm tra định dạng file"}), 400
        return jsonify(result)
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


if __name__ == "__main__":
    print("=" * 55)
    print("  BƯỚC 3 — KHỞI ĐỘNG WEB APP")
    print("=" * 55)
    init()
    print(f"\n  ✅  Mở trình duyệt: http://localhost:{WEB_PORT}\n")
    app.run(debug=False, port=WEB_PORT)
