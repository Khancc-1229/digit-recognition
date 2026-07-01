"""工具函数：配置加载、图片读写、通用辅助。"""

import yaml
from pathlib import Path
import cv2
import numpy as np


def load_config(path="config.yaml"):
    """加载 YAML 配置文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    """确保目录存在。"""
    Path(path).mkdir(parents=True, exist_ok=True)


def read_image(path):
    """读取图片，自动处理中文路径。"""
    stream = open(path, "rb")
    data = np.frombuffer(stream.read(), dtype=np.uint8)
    stream.close()
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img):
    """写入图片，自动处理中文路径。"""
    ext = Path(path).suffix
    success, buf = cv2.imencode(ext, img)
    if success:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return True
    return False


def resize_keep_ratio(img, target_w, target_h):
    """等比缩放并居中填充。"""
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas[y:y+new_h, x:x+new_w] = resized
    return canvas


# 七段数码管编码表
# 段顺序: a(顶横) b(右上竖) c(右下竖) d(底横) e(左下竖) f(左上竖) g(中横)
# 1=亮, 0=灭 → 整数编码 → 数字
SEGMENT_TO_DIGIT = {
    0b1111110: 0,
    0b0110000: 1,
    0b1101101: 2,
    0b1111001: 3,
    0b0110011: 4,
    0b1011011: 5,
    0b1011111: 6,
    0b1110000: 7,
    0b1111111: 8,
    0b1111011: 9,
}

# 反向: 数字 → 段编码 (用于合成数据生成)
DIGIT_TO_SEGMENT = {v: k for k, v in SEGMENT_TO_DIGIT.items()}

# 段名称
SEGMENT_NAMES = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
