"""仪表数字识别 — Gradio 界面。"""
import gradio as gr
import cv2, numpy as np
from ultralytics import YOLO
from pathlib import Path

model_path = "runs/detect/runs/digit_detect_ft/weights/best.pt"
if not Path(model_path).exists():
    candidates = list(Path("runs").glob("**/digit_detect*/weights/best.pt"))
    model_path = str(candidates[0]) if candidates else "yolov8n.pt"

model = YOLO(model_path)


def detect(img):
    results = model(img, conf=0.5, iou=0.3, verbose=False)[0]
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None

    dets = sorted([(float(b.xyxy[0][0]), int(b.cls[0]), float(b.conf[0]), b.xyxy[0].tolist())
                   for b in boxes], key=lambda d: d[0])

    # 跨类NMS去重
    keep = []
    for x1, cls, conf, (x1_, y1, x2, y2) in dets:
        dup = False
        for kx1_, ky1, kx2, ky2, kcls, kconf in keep:
            ox1, oy1 = max(x1_, kx1_), max(y1, ky1)
            ox2, oy2 = min(x2, kx2), min(y2, ky2)
            if ox2 > ox1 and oy2 > oy1:
                iou = (ox2-ox1)*(oy2-oy1) / ((x2-x1_)*(y2-y1) + (kx2-kx1_)*(ky2-ky1) - (ox2-ox1)*(oy2-oy1))
                if iou > 0.5:
                    dup = True
                    if conf > kconf:
                        keep.remove((kx1_, ky1, kx2, ky2, kcls, kconf))
                        dup = False
        if not dup:
            keep.append((x1_, y1, x2, y2, cls, conf))

    # 按y中心聚类成行，行内按x排序
    if len(keep) > 1:
        avg_h = sum(k[3]-k[1] for k in keep) / len(keep)
        sorted_by_y = sorted(keep, key=lambda k: (k[1]+k[3])/2)
        rows = [[sorted_by_y[0]]]
        for k in sorted_by_y[1:]:
            cur_cy = (k[1]+k[3])/2
            last_cy = sum(r[1]+r[3] for r in rows[-1]) / 2 / len(rows[-1])
            if abs(cur_cy - last_cy) < avg_h * 0.6:
                rows[-1].append(k)
            else:
                rows.append([k])
        sorted_keep = []
        for row in rows:
            sorted_keep.extend(sorted(row, key=lambda k: k[0]))
    else:
        sorted_keep = keep

    annot = img.copy()
    for x1, y1, x2, y2, cls, conf in sorted_keep:
        cv2.rectangle(annot, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(annot, str(cls), (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # 2/5修正：裁切→右半边比较 b(上半) vs c(下半) 哪个更亮
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    h_img, w_img = img.shape[:2]
    for i, (x1, y1, x2, y2, cls, conf) in enumerate(sorted_keep):
        if cls in [2, 5]:
            x1_i, y1_i = max(0, int(x1)), max(0, int(y1))
            x2_i, y2_i = min(w_img, int(x2)), min(h_img, int(y2))
            if x2_i > x1_i and y2_i > y1_i:
                roi = gray_img[y1_i:y2_i, x1_i:x2_i]
                if roi.size == 0: continue
                rh, rw = roi.shape
                right = roi[:, int(rw*0.55):]
                hr, wr = right.shape
                b_region = right[0:int(hr*0.45), :]           # 右上b段
                c_region = right[int(hr*0.55):hr, :]          # 右下c段
                b_m = np.mean(b_region) if b_region.size > 0 else 0
                c_m = np.mean(c_region) if c_region.size > 0 else 0
                if b_m > c_m * 1.15:
                    sorted_keep[i] = (x1, y1, x2, y2, 2, conf)   # b亮=2
                elif c_m > b_m * 1.15:
                    sorted_keep[i] = (x1, y1, x2, y2, 5, conf)   # c亮=5

    reading = "".join(str(k[4]) for k in sorted_keep)
    return annot, f"读数: {reading}"


def process(image):
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = detect(img_bgr)
    if result is None:
        return image, "未检测到数字"
    return cv2.cvtColor(result[0], cv2.COLOR_BGR2RGB), result[1]


with gr.Blocks(title="仪表数字识别") as demo:
    gr.Markdown("# 仪表数字识别")
    with gr.Row():
        inp = gr.Image(label="上传图片", type="numpy")
        with gr.Column():
            out_img = gr.Image(label="检测结果")
            out_text = gr.Textbox(label="读数")
    gr.Button("识别", variant="primary").click(fn=process, inputs=[inp], outputs=[out_img, out_text])

if __name__ == "__main__":
    demo.launch()
