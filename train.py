"""训练数码管数字检测模型 — 真实Roboflow数据集。"""
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')
    model.train(
        data='data/digits.yaml',
        epochs=50,
        imgsz=640,
        batch=16,
        project='runs',
        name='digit_detect',
        exist_ok=True,
    )
