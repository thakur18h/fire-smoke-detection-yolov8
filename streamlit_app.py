import io
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Fire & Smoke Detector", page_icon="🔥", layout="wide")

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
weights = st.sidebar.text_input("Weights file", "best.pt")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                         help="Lower = finds more (more false alarms). Higher = stricter.")
iou = st.sidebar.slider("IoU (box overlap)", 0.1, 0.9, 0.45, 0.05)
imgsz = st.sidebar.select_slider("Image size", [320, 480, 640, 800], value=640)
classes_on = st.sidebar.multiselect("Classes to detect", ["Fire", "Smoke"], default=["Fire", "Smoke"])
show_labels = st.sidebar.checkbox("Show labels and scores", True)
st.sidebar.caption("YOLOv8n trained on 123,015 images. Test mAP50 = 0.499")


@st.cache_resource(show_spinner="Loading model...")
def load_model(path):
    return YOLO(path)


try:
    model = load_model(weights)
except Exception as e:
    st.error(f"Could not load '{weights}'. Put best.pt in this folder. ({e})")
    st.stop()

name_to_id = {v.lower(): k for k, v in model.names.items()}
class_ids = [name_to_id[c.lower()] for c in classes_on if c.lower() in name_to_id] or None

if "history" not in st.session_state:
    st.session_state.history = []


def detect(bgr):
    t = time.time()
    r = model.predict(bgr, conf=conf, iou=iou, imgsz=imgsz, classes=class_ids, verbose=False)[0]
    ms = (time.time() - t) * 1000
    plotted = r.plot(labels=show_labels, conf=show_labels)[:, :, ::-1]  # BGR -> RGB
    rows = []
    for b in r.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        rows.append({"Class": model.names[int(b.cls)], "Confidence": round(float(b.conf), 3),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return plotted, pd.DataFrame(rows, columns=["Class", "Confidence", "x1", "y1", "x2", "y2"]), ms


def verdict(df):
    nf = int((df["Class"] == "Fire").sum()); ns = int((df["Class"] == "Smoke").sum())
    if nf:
        st.error(f"🔥 FIRE detected ({nf} region{'s' if nf > 1 else ''})" + (f" and smoke ({ns})" if ns else ""))
    elif ns:
        st.warning(f"💨 Smoke detected ({ns} region{'s' if ns > 1 else ''}), no flames seen")
    else:
        st.success("✅ No fire or smoke found at this threshold")
    c1, c2, c3 = st.columns(3)
    c1.metric("Fire regions", nf)
    c2.metric("Smoke regions", ns)
    c3.metric("Top confidence", f"{df['Confidence'].max():.2f}" if len(df) else "-")


def show_result(pil, name):
    bgr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    out, df, ms = detect(bgr)
    left, right = st.columns(2)
    left.image(pil, caption="Original", use_container_width=True)
    right.image(out, caption=f"Detections ({ms:.0f} ms)", use_container_width=True)
    verdict(df)
    if len(df):
        st.dataframe(df, use_container_width=True, hide_index=True)
    buf = io.BytesIO(); Image.fromarray(out).save(buf, format="PNG")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download result image", buf.getvalue(), f"result_{name}.png", "image/png", key=f"i{name}{time.time()}")
    if len(df):
        d2.download_button("⬇️ Download detections (CSV)", df.to_csv(index=False), f"detections_{name}.csv", "text/csv", key=f"c{name}{time.time()}")
    st.session_state.history.append({"Time": time.strftime("%H:%M:%S"), "File": name,
                                     "Fire": int((df["Class"] == "Fire").sum()),
                                     "Smoke": int((df["Class"] == "Smoke").sum()), "ms": round(ms)})


# ---------------------------------------------------------------- page
st.title("🔥 Fire & Smoke Detector")
st.caption("YOLOv8 detection on images, webcam snapshots and videos")

tab_img, tab_cam, tab_vid, tab_hist, tab_about = st.tabs(["🖼️ Images", "📷 Webcam", "🎬 Video", "🕘 History", "ℹ️ About"])

with tab_img:
    files = st.file_uploader("Upload one or more images", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    for f in files:
        with st.expander(f.name, expanded=len(files) == 1):
            show_result(Image.open(f), f.name)
    if not files:
        st.info("Drop images above. Try changing the confidence slider in the sidebar and see how the result changes.")

with tab_cam:
    shot = st.camera_input("Take a picture")
    if shot:
        show_result(Image.open(shot), "camera")

with tab_vid:
    vf = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    step = st.slider("Check every N-th frame", 1, 30, 10, help="Larger = faster")
    if vf and st.button("Analyse video", type="primary"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4"); tmp.write(vf.read()); tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        bar = st.progress(0.0, text="Analysing...")
        frames, stats, i = [], [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                out, df, _ = detect(frame)
                frames.append(out)
                stats.append({"Time (s)": round(i / fps, 2), "Fire": int((df["Class"] == "Fire").sum()),
                              "Smoke": int((df["Class"] == "Smoke").sum())})
            i += 1
            bar.progress(min(i / total, 1.0), text=f"Frame {i}/{total}")
        cap.release(); bar.empty()
        st.session_state.vid = (frames, pd.DataFrame(stats))
    if "vid" in st.session_state:
        frames, st_df = st.session_state.vid
        if len(frames):
            hit = st_df[(st_df.Fire > 0) | (st_df.Smoke > 0)]
            if len(hit):
                st.error(f"First detection at {hit.iloc[0]['Time (s)']} s")
            else:
                st.success("Nothing detected in the checked frames")
            st.line_chart(st_df.set_index("Time (s)"))
            k = st.slider("Browse analysed frames", 0, len(frames) - 1, 0)
            st.image(frames[k], caption=f"Frame at {st_df.iloc[k]['Time (s)']} s", use_container_width=True)

with tab_hist:
    if st.session_state.history:
        h = pd.DataFrame(st.session_state.history)
        st.dataframe(h, use_container_width=True, hide_index=True)
        if st.button("Clear history"):
            st.session_state.history = []; st.rerun()
    else:
        st.info("Results of this session appear here.")

with tab_about:
    st.markdown("""
**Model:** YOLOv8n, COCO-pretrained, trained 15 epochs on 25% of 100,000 images (Colab T4).

| Test set (3,010 images) | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| All | 0.598 | 0.482 | 0.499 | 0.260 |
| Fire | 0.561 | 0.466 | 0.479 | 0.243 |
| Smoke | 0.635 | 0.498 | 0.518 | 0.276 |

**Limits:** short training, smallest YOLOv8 model, recall below precision (some objects are missed).
Sunsets, lamps and steam may cause false alarms.
""")
