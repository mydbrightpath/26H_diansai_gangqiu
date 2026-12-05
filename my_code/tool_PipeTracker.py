import cv2 as cv
import numpy as np


class PipeTracker:
    def __init__(self, max_jump_px=15.0, smooth_alpha=0.35):
        self.prev_p_left = None
        self.prev_p_right = None
        self.ref_length = None       # 参考长度，用于拦截异常拉伸/截断帧
        self.max_jump_px = max_jump_px
        self.alpha = smooth_alpha    # 平滑系数(越大响应越快，越小越稳)

    def detect_endpoints(self, img_roi, pipe_is_dark=False, fixed_thresh=None):
        """
        返回: (p_left, p_right, unit_vec, valid)
        坐标为 ROI 内部亚像素浮点坐标 (x, y)
        """
        # 1. 灰度 + 高斯滤波
        gray = cv.cvtColor(img_roi, cv.COLOR_BGR2GRAY)
        blur = cv.GaussianBlur(gray, (5, 5), 0)

        # 2. 二值化（强烈建议调试稳定后传入 fixed_thresh 替代每帧 OTSU）
        binary_mode = cv.THRESH_BINARY_INV if pipe_is_dark else cv.THRESH_BINARY
        if fixed_thresh is None:
            _, th = cv.threshold(blur, 0, 255, binary_mode + cv.THRESH_OTSU)
        else:
            _, th = cv.threshold(blur, fixed_thresh, 255, binary_mode)

        # 3. 形态学处理：先“开运算”斩断旁边粘连的白色排线，再“闭运算”补平边缘
        kernel_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
        th = cv.morphologyEx(th, cv.MORPH_OPEN, kernel_open)

        kernel_close = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
        th = cv.morphologyEx(th, cv.MORPH_CLOSE, kernel_close)

        # 4. 查找轮廓：仅外轮廓 + 保留所有像素点（fitLine 稳定的关键！）
        contours, _ = cv.findContours(th, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        if not contours:
            return self.prev_p_left, self.prev_p_right, None, False

        # 5. 结合“面积 + 长宽比”筛选出真正的水管轮廓
        best_cnt = None
        max_score = 0
        for cnt in contours:
            area = cv.contourArea(cnt)
            if area < 3000:  # 根据你的分辨率调整最小面积门槛
                continue
            (_, _), (w, h), _ = cv.minAreaRect(cnt)
            short_side = min(w, h)
            long_side = max(w, h)
            if short_side < 10:
                continue
            aspect_ratio = long_side / short_side
            # 水管是细长条，长宽比通常大于 5
            if aspect_ratio > 5.0 and area > max_score:
                max_score = area
                best_cnt = cnt

        if best_cnt is None:
            return self.prev_p_left, self.prev_p_right, None, False

        # 6. 鲁棒直线拟合（DIST_HUBER 自动抗局部毛刺和钢球凹陷干扰）
        line = cv.fitLine(best_cnt, cv.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = line.flatten()

        # 强制方向向量永远从左指向右，防止 180° 翻转导致左右端点互换
        if vx < 0:
            vx, vy = -vx, -vy

        # 7. 将轮廓上所有点投影到中轴线上，用 1% 和 99% 分位数求两端点（抗孤立毛刺）
        pts = best_cnt.reshape(-1, 2).astype(np.float32)
        proj = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
        t_min = np.percentile(proj, 1.0)
        t_max = np.percentile(proj, 99.0)

        p_left = np.array([x0 + t_min * vx, y0 + t_min * vy], dtype=np.float32)
        p_right = np.array([x0 + t_max * vx, y0 + t_max * vy], dtype=np.float32)
        curr_len = float(t_max - t_min)

        # 8. 异常长度与剧烈跳变拦截（防误识别跳变）
        if self.prev_p_left is not None:
            jump_l = np.linalg.norm(p_left - self.prev_p_left)
            jump_r = np.linalg.norm(p_right - self.prev_p_right)
            len_err = abs(curr_len - self.ref_length)

            # 如果长度突变超过 15 像素，或单帧跳变过大，则丢弃本帧异常测量
            if len_err > 15.0 or jump_l > self.max_jump_px or jump_r > self.max_jump_px:
                unit_vec = (self.prev_p_right - self.prev_p_left)
                unit_vec /= (np.linalg.norm(unit_vec) + 1e-6)
                return self.prev_p_left, self.prev_p_right, unit_vec, False

            # 轻量指数平滑抑制 0.5px 级高频微抖
            p_left = self.alpha * p_left + (1.0 - self.alpha) * self.prev_p_left
            p_right = self.alpha * p_right + (1.0 - self.alpha) * self.prev_p_right
            self.ref_length = 0.05 * curr_len + 0.95 * self.ref_length
        else:
            self.ref_length = curr_len

        self.prev_p_left = p_left
        self.prev_p_right = p_right
        return p_left, p_right, np.array([vx, vy], dtype=np.float32), True