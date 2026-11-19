import sys
from pathlib import Path
import cv2 as cv
import os
import time

from my_draw import draw_detections
from tool_camera import camera_format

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

# 1、使用你刚才已经在板子上测试成功的模型。
MODEL_PATH = (
    PROJECT_DIR
    / "gangqiu1.0_yolo11n_x5_bayese_640x640_nv12.bin"
)

# 2、类别编号与名称，必须与训练时的顺序一致。
CLASS_NAMES = {
    0: "shuiguan",
    1: "ball",
}

# 3、摄像头配置
# (1)打开摄像头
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


# (2)设置摄像头参数
# 1、申请 MJPG 格式。
# 从你的查询结果可知：
# 1920×1080 的 MJPG 支持 30 FPS；
# 1920×1080 的 YUYV 只支持 6 FPS。
# 因此，先明确申请 MJPG，避免使用到低帧率模式。
format_result = cap.set(
    cv.CAP_PROP_FOURCC,
    cv.VideoWriter_fourcc(*"MJPG"),
)

# ==========================================
# 这一轮只测试格式变化，
# 暂时不改变分辨率，因此原来的 ROI 坐标也先保留。
# ==========================================
# 2、可选：设置摄像头的分辨率（例如设置为 640x480保证处理流畅度，还可设置为1080p:1920x1080）
# 实际是否支持取决于摄像头。
width_result = cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
height_result = cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

# 3、申请这一模式明确支持的 30 FPS。
# 不再申请 120 FPS，因为摄像头不支持
# “1920×1080 + MJPG + 120 FPS”这个组合。
fps_result = cap.set(cv.CAP_PROP_FPS, 60)   #FPS 的意思是“每秒多少帧”，一帧就是一张图像

# 4、尝试减少驱动中的缓存帧数。
# 摄像头或驱动可能不支持，不能保证一定生效。
buffer_result = cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
#缓存”可以理解为：摄像头已经拍好了，但程序还没来得及处理的图像暂存区。这一行是尝试减少读取旧画面的情况

# 5、查看各项设置调用是否被接受。
# True 表示这次设置调用返回成功；
# 最终仍要查询实际配置，并用计时结果验证。
print("格式设置返回值：", format_result)
print("宽度设置返回值：", width_result)
print("高度设置返回值：", height_result)
print("帧率设置返回值：", fps_result)
print("缓存设置返回值：", buffer_result)

# 6、查询驱动报告的最终配置。
print('驱动报告的宽、高、FPS:',
      cap.get(cv.CAP_PROP_FRAME_WIDTH), #cap.get(...)  查询：驱动报告它是多少。
      cap.get(cv.CAP_PROP_FRAME_HEIGHT),
      cap.get(cv.CAP_PROP_FPS)) #120.0 是驱动报告的配置值,不是用计时器实测出来的处理速度。

camera_format(cap)


# ==========================================
# 4、集中放置需要你调整的参数
# ==========================================
# ROI
Y_ROI_TOP =   270   # ROI区域在整体图片里面，上面的像素坐标y
Y_ROI_BOTTOM = 450  # ROI区域在整体图片里面，下面的像素坐标y
X_ROI_TOP =   0   # ROI区域在整体图片里面，左面的像素坐标x
X_ROI_BOTTOM = 1280  # ROI区域在整体图片里面，右面的像素坐标x

# 帧率打印
REPORT_INTERVAL = 1.0  # 大约每 1 秒输出一次 FPS 和平均耗时。

# 是否打印详细调试信息。
# False：仍然计算目标位置，只是不逐帧把它打印到终端。
PRINT_DETAILS = True
# 开启详细输出后，每隔多少帧打印一次。
PRINT_EVERY = 30

# 是否实时在图片上显示结果
SHOW_IMAGE = True     # 改成 False，可以测试不显示时的处理速度。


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

    #加载窗口
    # 创建窗口，并指定为 "yolo inference"（允许自由调整大小/放大）
    cv.namedWindow("yolo inference", cv.WINDOW_NORMAL)
    #（可选）直接通过代码设定窗口的初始放大尺寸，比如宽 800、高 600
    cv.resizeWindow("yolo inference", 1920, 1080)
    #调整图片显示位置
    cv.moveWindow("yolo inference", 10, 10)  # 原图窗口放在屏幕左侧 (10, 10) 位置

    # 所有计数器在 while 外面初始化，才能累计一段时间内的帧数。
    frame_count = 0
    total_frames = 0
    capture_sum = predict_sum = draw_sum = display_sum = 0.0
    fps = None
    report_start = time.perf_counter()

    # 每30帧打印一次位置信息
    total_frames_count = 0

    # 模型检测器优化测试：
    # 分别累计预处理、BPU 调用、后处理的时间。
    preprocess_sum = 0.0
    infer_sum = 0.0
    postprocess_sum = 0.0

    while True:
        # ==================== 1、读取视频的一帧 ====================
        # 读取一帧。
        # success：是否读取成功。
        # frame：读取到的图片，后面可以交给检测器。
         # perf_counter 是用来精确测量时间间隔的，单位为秒。
        t0 = time.perf_counter()
        success, img = cap.read()
        t1 = time.perf_counter()

        # % 是取余数。
        # 当累计帧数为 0、30、60……时，余数为 0。
        # 因此只在这些帧打印调试信息。
        if PRINT_DETAILS and total_frames_count % PRINT_EVERY == 0:
            print("--------------------")
            if not success:
                print("读取摄像头画面失败")
                break

            print("读取成功，画面尺寸：", img.shape)

        # 裁剪ROI
        frame = img[Y_ROI_TOP:Y_ROI_BOTTOM, X_ROI_TOP:X_ROI_BOTTOM]

        # ==================== 2、目标检测 ====================
        # % 是取余数。
        # 当累计帧数为 0、30、60……时，余数为 0。
        # 因此只在这些帧打印调试信息。
        if PRINT_DETAILS and total_frames_count % PRINT_EVERY == 0:
            print("正在检测图片……")

        # 检测一张图片。
        # 官方检测器内部负责：
        # 图片预处理 → 调用板端运行库推理 → 后处理。

        # 1、预处理：
        # 包括尺寸处理、颜色格式转换、构造模型输入等。
        preprocess_start = time.perf_counter()
        prepared = detector.preprocess(frame)
        preprocess_end = time.perf_counter()

        # 2、调用板端运行库执行模型。
        # 这里可能还包含运行库和数据搬运开销，
        # 不能完全等同于芯片内部纯计算时间。
        outputs = detector.infer(prepared)
        infer_end = time.perf_counter()

        # 3、后处理：
        # 把模型输出变成检测框、置信度、类别，并还原到 frame 的坐标。
        result = detector.postprocess(
            outputs,
            transform=prepared.transform,
        )
        postprocess_end = time.perf_counter()

        preprocess_sum += preprocess_end - preprocess_start
        infer_sum += infer_end - preprocess_end
        postprocess_sum += postprocess_end - infer_end

        
        # predict 内含：图片预处理 → BPU 推理 → 后处理。
        # 测到的是这三步的总时间，不能把它当作 BPU 单独的耗时
        t2 = time.perf_counter()

        # ==================== 3、取出检测结果 ====================
        # boxes：所有检测框的坐标
        # scores：对应的置信度
        # class_ids：对应的类别编号
        boxes, scores, class_ids = result

        # % 是取余数。
        # 当累计帧数为 0、30、60……时，余数为 0。
        # 因此只在这些帧打印调试信息。
        if PRINT_DETAILS and total_frames_count % PRINT_EVERY == 0:
            print(f"检测完成，共发现 {len(boxes)} 个目标。")

        # zip 会把同一个目标的框、置信度、类别编号配在一起。
        for box, score, class_id in zip(boxes, scores, class_ids):
            # ROI中的坐标——也许不用转换？直接把这个传给主控？
            x1, y1, x2, y2 = box
          
            class_id = int(class_id)
            class_name = CLASS_NAMES.get(class_id, f"unknown_{class_id}")

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # 有目标才打印，防止没有目标时报错：
            # NameError: name 'class_name' is not defined

            # % 是取余数。
            # 当累计帧数为 0、30、60……时，余数为 0。
            # 因此只在这些帧打印调试信息。
            if PRINT_DETAILS and total_frames_count % PRINT_EVERY == 0:
                # 有目标时的处理逻辑
                print(f"类别：{class_name}")
                print(f"置信度：{float(score):.3f}")
                print(
                    f"检测框：({x1:.1f}, {y1:.1f}, "
                    f"{x2:.1f}, {y2:.1f})"
                )
                print(f"中心坐标：({center_x:.1f}, {center_y:.1f})")


        # ==================== 4、显示图片 ====================
        t3 = time.perf_counter()

        if SHOW_IMAGE:
            # 每帧画一次所有检测结果。
            plotted = draw_detections(frame,result)
            
            cv.imshow("yolo inference",plotted)
            i = cv.waitKey(1)
            if i == ord('q'):
                break

        t4 = time.perf_counter()

        # ==================== 5、计算帧率 ====================
        # 走到这里，说明当前图片已经完成读取、检测、画框、显示调用和数据打印。
        # 因此在这里把“完成的图片数量”加 1，符合你现在的测速要求。
        # 一张图片里有几个目标都只算一帧；这两行不要放到 for box 循环里面。
        frame_count += 1   # 本次统计区间完成了多少帧，输出 FPS 后会清零。
        total_frames += 1  # 从程序开始累计完成了多少帧，不随统计区间清零。

        # 保留原来的变量名称，但要按计时点的位置理解它们的含义。
        # 时间单位都是“秒”，这里先累计，输出时再换算为每帧平均毫秒数。
        capture_sum += t1 - t0  # cap.read() 的时间。
        predict_sum += t2 - t1  # 读取后的打印 + ROI 裁剪 + 检测，不是纯检测。
        draw_sum += t3 - t2     # 结果解析、目标信息打印
        display_sum += t4 - t3  # 画框、显示和窗口按键处理。

        # report_start：本次统计区间的起点。
        # t4：当前图片完成显示调用和打印后的时刻。
        # 两者相减，才是本次实际经过的秒数。
        elapsed = t4 - report_start

        # REPORT_INTERVAL = 1.0 表示至少经过约 1 秒后，再输出一次统计。
        # 这里不是暂停 1 秒，也不是要求每秒只能处理一帧。
        if elapsed >= REPORT_INTERVAL:
            # FPS = 本段完成的帧数 / 本段实际经过的秒数。
            # 例如 1.2 秒完成 12 帧，FPS = 12 / 1.2 = 10。
            # 不能固定除以 REPORT_INTERVAL，因为实际耗时可能已经超过 1 秒。
            fps = frame_count / elapsed

            # 后面会多次计算：累计秒数 / 帧数 * 1000。
            # 所以先把公共乘数 1000 / 帧数保存下来。
            to_ms = 1000.0 / frame_count

            # “平均每帧”包含主循环各项工作的时间。
            # 分阶段名称按实际代码范围标注，避免误以为测到了纯推理耗时。
            print(
                f"处理FPS={fps:.1f} | 平均每帧={elapsed * to_ms:.1f} ms | "
                f"取帧={capture_sum * to_ms:.1f} ms | "
                f"读取后的打印/ROI 裁剪/检测={predict_sum * to_ms:.1f} ms | "
                f"结果解析/目标信息打印={draw_sum * to_ms:.1f} ms | "
                f"画框/显示/窗口按键处理={display_sum * to_ms:.1f} ms | "
                f"当前目标数={len(result[0])}",
                flush=True,  # 要求 Python 及时刷新这条统计输出。
            )

            # ==================== 仅计算:预处理/BPU 调用/后处理 的时间 ====================
            # to_ms 已经在你原来的统计代码中计算出来。
            print(
                f"预处理={preprocess_sum * to_ms:.1f} ms | "
                f"BPU调用={infer_sum * to_ms:.1f} ms | "
                f"后处理={postprocess_sum * to_ms:.1f} ms"
            )

            # 输出后，清零本段累计值。
            preprocess_sum = 0.0
            infer_sum = 0.0
            postprocess_sum = 0.0
            # ==================== 仅计算:预处理/BPU 调用/后处理 的时间 ====================

            # 本段统计结束，开始下一段，帧数和各阶段累计时间必须一起清零。
            # 这些清零语句要留在 if 里面，不能每处理一帧就执行。
            frame_count = 0
            capture_sum = predict_sum = draw_sum = display_sum = 0.0

            # 用“打印本条 FPS 之前的 t4”作为下一段的起点。
            # 这样，打印本条统计的时间会计入下一段，避免测速忽略打印开销。
            # 分阶段累计没有记录这部分，所以分阶段耗时之和可能略小于平均每帧。
            report_start = t4





finally:
    # 正常退出或出现异常时，都释放摄像头并关闭窗口。
    cap.release()
    cv.destroyAllWindows()