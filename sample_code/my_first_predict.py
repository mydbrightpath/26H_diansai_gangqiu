"""
我的第一个 RDK X5 检测程序。

功能：
1. 加载自己的 BIN 模型。
2. 检测一张图片。
3. 打印每个目标的类别、置信度、检测框和中心坐标。

运行位置：RDK X5 板子。
"""

import sys
from pathlib import Path


# ==================== 一、文件位置 ====================

# 当前 Python 文件所在的文件夹。
# 即 /root/rdk_deploy/26H_diansai_gangqiu
PROJECT_DIR = Path(__file__).resolve().parent

# 官方 Model Zoo 代码的位置。
MODEL_ZOO_DIR = Path("/root/rdk_deploy/rdk_model_zoo")

# 把官方代码目录加入 Python 的查找范围。
# 这样，下面才能导入官方提供的检测器。
sys.path.insert(0, str(MODEL_ZOO_DIR))

from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YoloDetect,
    YoloDetectConfig,
)
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform


# ==================== 二、参数设置 ====================

# 使用你刚才已经在板子上测试成功的模型。
MODEL_PATH = (
    PROJECT_DIR
    / "gangqiu1.0_yolo11n_x5_bayese_640x640_nv12.bin"
)

# 使用之前传到板子的测试图片。
IMAGE_PATH = PROJECT_DIR / "test.jpg"

# 类别编号与名称，必须与训练时的顺序一致。
CLASS_NAMES = {
    0: "shuiguan",
    1: "ball",
}


# ==================== 三、主程序 ====================

def main():
    # 提前检查文件是否存在，路径写错时更容易看懂报错。
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"找不到图片：{IMAGE_PATH}")

    # 配置官方检测器。
    config = YoloDetectConfig(
        model_path=str(MODEL_PATH),
        platform=resolve_platform("x5"),
        classes_num=2,       # 我的模型有两个类别
        score_thres=0.25,    # 过滤低于这个置信度的结果
    )

    # 加载模型，只需要做一次。
    print("正在加载模型……")
    detector = YoloDetect(config)

    # 检测一张图片。
    # 官方检测器内部负责：
    # 图片预处理 → 调用板端运行库推理 → 后处理。
    print("正在检测图片……")
    result = detector.predict(str(IMAGE_PATH))

    # 取出检测结果。
    # boxes：所有检测框的坐标
    # scores：对应的置信度
    # class_ids：对应的类别编号
    boxes, scores, class_ids = result

    print(f"检测完成，共发现 {len(boxes)} 个目标。")

    # zip 会把同一个目标的框、置信度、类别编号配在一起。
    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box

        class_id = int(class_id)
        class_name = CLASS_NAMES.get(class_id, str(class_id))

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        print("--------------------")
        print(f"类别：{class_name}")
        print(f"置信度：{float(score):.3f}")
        print(
            f"检测框：({x1:.1f}, {y1:.1f}, "
            f"{x2:.1f}, {y2:.1f})"
        )
        print(f"中心坐标：({center_x:.1f}, {center_y:.1f})")


# 直接运行当前文件时，执行 main 函数。
if __name__ == "__main__":
    main()