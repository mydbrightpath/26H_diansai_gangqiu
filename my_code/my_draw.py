"""
将目标框、置信度、类别编号这些东西显示在图片上
"""

import cv2 as cv

# 类别编号和名称，必须与训练时一致。
CLASS_NAMES = {
    0: "shuiguan",
    1: "ball",
}

def draw_detections(image, result):
    """根据检测结果画框，返回画好的图片，不修改原图。"""

    # 复制一份图片，在副本上画。
    plotted = image.copy()

    # 官方检测器返回的三组数据。
    boxes, scores, class_ids = result

    # 每次取出同一个目标的框、置信度和类别编号。
    for box, score, class_id in zip(boxes, scores, class_ids):
        # OpenCV 画图时，坐标需要转换成整数。
        # 把检测框的四个坐标分别转换成整数，再赋值给 x1、y1、x2、y2
        x1, y1, x2, y2 = [int(round(float(value))) for value in box]    #列表推导式
        # 左上角 x、左上角 y、右下角 x、右下角 y

        # # 测试：固定左端点后的加速度和速度
        # x1 = 20

        class_id = int(class_id)
        confidence = float(score)
        class_name = CLASS_NAMES.get(class_id, f"unknown_{class_id}")

        # OpenCV 颜色顺序是 BGR。
        # 水管用绿色，钢球用橙色。
        if class_id == 0:
            color = (0, 255, 0) 
        else:
            color = (0, 165, 255)

        # 画目标框。
        # 参数：图片、左上角、右下角、颜色、线宽。
        cv.rectangle(
            plotted,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        # 准备显示的文字，例如：1 ball 0.82。
        text = f"{class_id} {class_name} {confidence:.2f}"

        # 把文字画在框上方。
        # max 保证文字不会因为框靠近顶部而完全跑到图片外面。
        cv.putText(
            plotted,
            text,
            (max(0, x1), max(20, y1 - 8)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,       # 字体大小
            color,
            2,         # 字体线宽
            cv.LINE_AA,
        )

    return plotted