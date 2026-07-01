"""图像增强层 — 可插拔设计。每种增强独立，通过 config 控制开关和参数。"""

import cv2
import numpy as np


class ImageEnhancer:
    """按 config 中启用的增强依次处理图像。"""

    def __init__(self, config):
        self.cfg = config.get("enhancer", {})

    def enhance(self, image):
        """执行所有启用的增强，返回处理后的图像。"""
        result = image.copy()

        if self._enabled("denoise"):
            result = self.denoise(result)

        if self._enabled("lowlight"):
            result = self.enhance_lowlight(result)

        if self._enabled("deblur"):
            result = self.deblur(result)

        if self._enabled("dehaze"):
            result = self.dehaze(result)

        if self._enabled("motion_deblur"):
            result = self.motion_deblur(result)

        return result

    def _enabled(self, name):
        return self.cfg.get(name, {}).get("enabled", False)

    # ----- 各增强方法 -----

    def denoise(self, img):
        """Non-Local Means 降噪 — 保边效果好，适合数码管。"""
        strength = self.cfg["denoise"].get("strength", 10)
        # h 越大降噪越强，但细节保留越少
        return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)

    def enhance_lowlight(self, img):
        """弱光增强 — CLAHE 或 Gamma 校正。"""
        method = self.cfg["lowlight"].get("method", "clahe")
        if method == "clahe":
            clip = self.cfg["lowlight"].get("clip_limit", 2.0)
            tile = self.cfg["lowlight"].get("tile_grid_size", 8)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
            l = clahe.apply(l)
            return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        elif method == "gamma":
            gamma = self.cfg["lowlight"].get("gamma", 1.5)
            lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                           for i in range(256)], dtype=np.uint8)
            return cv2.LUT(img, lut)
        return img

    def deblur(self, img):
        """去模糊 — 锐化卷积核。"""
        method = self.cfg["deblur"].get("method", "sharpen")
        if method == "sharpen":
            kernel = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])
            return cv2.filter2D(img, -1, kernel)
        return img

    def dehaze(self, img):
        """去雾 — 自适应直方图均衡化提对比度。"""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def motion_deblur(self, img):
        """运动模糊消除 — 简化版（降级为锐化）。"""
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        return cv2.filter2D(img, -1, kernel)


def quick_enhance(img, denoise=False, lowlight=False, deblur=False,
                  dehaze=False, motion_deblur=False):
    """快速增强函数（不依赖配置文件）— 用于测试和调试。"""
    enhancer = ImageEnhancer({
        "enhancer": {
            "denoise": {"enabled": denoise, "strength": 10},
            "lowlight": {"enabled": lowlight, "method": "clahe",
                         "clip_limit": 2.0, "tile_grid_size": 8},
            "deblur": {"enabled": deblur, "method": "sharpen"},
            "dehaze": {"enabled": dehaze},
            "motion_deblur": {"enabled": motion_deblur},
        }
    })
    return enhancer.enhance(img)
