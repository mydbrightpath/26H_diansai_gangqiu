import sys
from pathlib import Path
import cv2 as cv
import os

from my_draw import draw_detections


# ==================== 一、文件位置 ====================

# 当前 Python 文件所在的文件夹。
# 即 /root/rdk_deploy/26H_diansai_gangqiu
PROJECT_DIR = Path(__file__).resolve().parent
print(PROJECT_DIR)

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

# 类别编号与名称，必须与训练时的顺序一致。
CLASS_NAMES = {
    0: "shuiguan",
    1: "ball",
}

#在linux终端上输入这行命令:echo $DISPLAY 输出的所有结果赋值过来,例如:'localhost:11.0'
#这样就可以把图像直接显示出来
os.environ['DISPLAY'] = 'localhost:10.0'

# 打开 USB 摄像头
# /dev/video0 是 Linux 下摄像头设备的路径。
cap = cv.VideoCapture('/dev/video0',cv.CAP_V4L2)  #linux系统上的打开方法
# cap = cv.VideoCapture(1)    #电脑上的打开方法

# 检查是否成功打开。
if not cap.isOpened():
    raise RuntimeError("摄像头打开失败，请检查连接和设备路径")

# 可选：设置摄像头的分辨率（例如设置为 640x480保证处理流畅度，还可设置为1080p:1920x1080）
# 实际是否支持取决于摄像头。
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)


# ==================== 三、主程序 ====================

try:
    # 提前检查文件是否存在，路径写错时更容易看懂报错。
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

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

    while True:
        # ==================== 1、读取视频的一帧 ====================
        # 读取一帧。
        # success：是否读取成功。
        # frame：读取到的图片，后面可以交给检测器。
        success, frame = cap.read()

        if not success:
            print("读取摄像头画面失败")
            break

        print("读取成功，画面尺寸：", frame.shape)

        # ==================== 2、目标检测 ====================
        # 检测一张图片。
        # 官方检测器内部负责：
        # 图片预处理 → 调用板端运行库推理 → 后处理。
        print("正在检测图片……")
        result = detector.predict(frame)

        # ==================== 3、取出检测结果 ====================
        # boxes：所有检测框的坐标
        # scores：对应的置信度
        # class_ids：对应的类别编号
        boxes, scores, class_ids = result

        print(f"检测完成，共发现 {len(boxes)} 个目标。")

        # zip 会把同一个目标的框、置信度、类别编号配在一起。
        for box, score, class_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box

            class_id = int(class_id)
            class_name = CLASS_NAMES.get(class_id, f"unknown_{class_id}")

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2


            # ==================== 4、显示图片 ====================
            plotted = draw_detections(frame,result)
            cv.imshow("yolo inference",plotted)
            i = cv.waitKey(1)
            if i == ord('q'):
                break

            print("--------------------")
            print(f"类别：{class_name}")
            print(f"置信度：{float(score):.3f}")
            print(
                f"检测框：({x1:.1f}, {y1:.1f}, "
                f"{x2:.1f}, {y2:.1f})"
            )
            print(f"中心坐标：({center_x:.1f}, {center_y:.1f})")

finally:
    # 正常退出或出现异常时，都释放摄像头并关闭窗口。
    cap.release()
    cv.destroyAllWindows()