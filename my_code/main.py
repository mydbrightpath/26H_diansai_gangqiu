import sys
from pathlib import Path
import cv2 as cv
import os
import time
import serial  # 导入串口通信库 (pyserial)
import numpy as np
from concurrent.futures import ThreadPoolExecutor
# Python 标准库提供的线程池。
from concurrent.futures import ThreadPoolExecutor

from my_draw import draw_detections
from tool_camera import camera_format
from tool_pyserial import send_data,receive_data,SerStatus,ser
from tool_ball_motion import calculate_motion
from tool_PipeTracker import PipeTracker

# 运行程序命令：
# PYTHONPATH=/usr/lib/python3/dist-packages /usr/bin/python /root/rdk_deploy/26H_diansai_gangqiu/my_code/main.py

# 查当前连接的摄像头命令：
# v4l2-ctl --list-devices 或 ls /dev/video*

# 目标丢失或初始化期间，这份代码不发送旧运动数据，也不使用三个零代替丢失。 
# 主控应通过接收超时识别数据中断，因为位置 0 本身表示真实的水管中点。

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

# ==================== 3、摄像头配置 ====================
# GStreamer 摄像头配置
# 使用的摄像头模式：
# MJPG、1280×720、60 FPS。
# GStreamer 的内部管线负责采集、解码和格式转换。
camera_pipeline = (
    # 1、从 USB 摄像头读取数据。
    "v4l2src device=/dev/video0 ! "
    # 2、申请摄像头支持的压缩格式、分辨率、帧率
    "image/jpeg,width=1280,height=720,framerate=60/1 ! "

    # 3、在 JPEG 解码之前设置一个小队列。
    # max-size-buffers=1：此队列最多保存一张待处理图片。
    # max-size-bytes=0、max-size-time=0：关闭另外两种容量限制。
    # leaky=downstream：队列满时，丢弃较旧的图片。
    # 解码前的队列最多保存一张待处理图片。
    # 如果处理跟不上，丢弃较旧的图片，避免持续积压。
    "queue max-size-buffers=1 max-size-bytes=0 "
    "max-size-time=0 leaky=downstream ! "

    # 4、JPEG 解码。
    # 这个示例使用 jpegdec，不能直接把它理解成硬件解码。
    "jpegdec ! "
    # 5、转换成 OpenCV 和当前检测器使用的 BGR 图片。
    "videoconvert ! "
    "video/x-raw,format=BGR ! "

    # 6、把图片提供给 OpenCV。
    # max-buffers=1：在这个输出队列中最多保留一张待取图片。
    # drop=true：应用取图跟不上时，丢弃旧图片。
    # sync=false：不额外等待管线时钟来安排交付。
    #
    # 注意：这不是说摄像头、驱动、解码器、Python 加起来
    # 总共只有一张缓存图片。
    # 将图片交给 OpenCV。
    # 应用读取跟不上时，丢弃这个输出队列里的旧图片。
    "appsink max-buffers=1 drop=true sync=false"
)

# ===== 选择取帧方式 =====
# 第一轮设置 True，测试 GStreamer。
# 程序退出后，第二轮改成 False，测试 V4L2。
USE_GSTREAMER = True

if USE_GSTREAMER:
    # camera_pipeline 继续使用你已经测试成功的管线：
    # MJPG、1280×720、60 FPS。
    cap = cv.VideoCapture(
        camera_pipeline,
        cv.CAP_GSTREAMER,
    )
else:
    # 使用同一个摄像头，但换成 V4L2 后端。
    cap = cv.VideoCapture(
        "/dev/video0",
        cv.CAP_V4L2,
    )

    if cap.isOpened():
        # 两种后端使用相同的摄像头格式、尺寸和帧率，
        # 才能更公平地比较。
        cap.set(
            cv.CAP_PROP_FOURCC,
            cv.VideoWriter_fourcc(*"MJPG"),
        )
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv.CAP_PROP_FPS, 60)

        # 驱动是否真正采用该缓存设置，需要实测。
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
# ===== 选择取帧方式 =====

if not cap.isOpened():
    cap.release()
    raise RuntimeError("摄像头打开失败")

# ==================== 测试部分 ====================
print("本次使用 GStreamer:", USE_GSTREAMER)
print("OpenCV 版本：", cv.__version__)
print("OpenCV 位置：", cv.__file__)
# ==================== 测试部分 ====================

# ==================== 3、摄像头配置 ====================



# 4、SSH会话地址配置
#在linux终端上输入这行命令:echo $DISPLAY 输出的所有结果赋值过来,例如:'localhost:11.0'
#这样就可以把图像直接显示出来
os.environ['DISPLAY'] = 'localhost:12.0'

# 5、变量初始化
# (1)多线程：
# 初始设为 None，表示暂时还没有创建线程池、没有安排取帧任务,所以先用 None 表示
# 这样即使后面初始化失败，finally 也能安全判断是否需要清理。
# 多线程工具本身:
capture_pool = None     # 多线程,capture_pool 是线程池对象
# 多线程正在执行的某一次读取任务:
next_frame = None       # next_frame 是后台读取任务,它是一个任务对象,
                        # 创建后表示后台线程正在执行 cap.read()



# # ==========================================
# # 6、初始化串口配置与连接
# # ==========================================
# # Windows 系统下通常是 'COM3', 'COM4' 等
# # Linux/树莓派/Jetson 下通常是 '/dev/ttyUSB0' 或 '/dev/ttyAMA0'
# # 或'/dev/ttyS1'—— 40P排针上的串口
# # 波特率必须和单片机保持一致，常用 115200 或 9600
# ser = serial.Serial(port='/dev/ttyS7', baudrate=115200, timeout=0.5)
# # '/dev/ttyS1'——X5 的 UART1
# # '/dev/ttyS7'——X5 的 UART7


# ==========================================
# 7、集中放置需要你调整的参数
# ==========================================
# ROI
Y_ROI_TOP =   270   # ROI区域在整体图片里面，上面的像素坐标y
Y_ROI_BOTTOM = 450  # ROI区域在整体图片里面，下面的像素坐标y
X_ROI_TOP =   0   # ROI区域在整体图片里面，左面的像素坐标x
X_ROI_BOTTOM = 1280  # ROI区域在整体图片里面，右面的像素坐标x

# 帧率打印
REPORT_INTERVAL = 1.0  # 大约每 1 秒输出一次 FPS 和平均耗时。
# 是否打印帧率
PRINT_FPS = True

# 是否打印详细调试信息(不包括帧率、串口传输数据 的打印)
# False：仍然计算目标位置，只是不逐帧把它打印到终端。
PRINT_DETAILS = False
# 开启详细输出后，每隔多少帧打印一次。
PRINT_EVERY = 30
# 是否打印摄像头相关数据
# (包括在详细调试信息里面,打开PRINT_DETAILS和PRINT_CAM才能显示)
PRINT_CAM = False

# 是否打印串口发送的数据(位置、速度和加速度)
PRINT_SER = True
# 开启打印串口发送的数据后，每隔多少帧打印一次
SER_INTERVAL = 1

# 是否实时在图片上显示结果
SHOW_IMAGE = False     # 改成 False，可以测试不显示时的处理速度。

# 是否开启多线程,让读取下一张图片和当前图片的检测同时进行
# False：不使用 Python 后台线程提前取帧
# True：使用 Python 后台线程提前取帧,后台提前读取下一帧,主线程处理当前图片(多线程)
# 建议先用 False 测试，再改成 True 对比。
USE_PREFETCH = False


# ====================水管传统视觉识别参数======================
# 是否开启水管传统识别
IF_CV = True
PIPE_IS_DARK = False  # 水管比背景亮：False；比背景暗：True。
PIPE_FIXED_THRESH = None  # 调试稳定后可填固定整数（如 160）替代每帧 OTSU

# ====================钢球运动计算参数======================
# 当前模型训练时的类别编号。
#
# 你的模型：
# 0 = 水管
# 1 = 钢球
#
# 如果以后重新训练模型，类别顺序变化，
# 必须根据新模型的类别定义修改。
PIPE_CLASS_ID = 0
BALL_CLASS_ID = 1

# ====================串口发送参数======================
# 是否把计算结果发送给主控。
#
# True：
# 得到完整的位置、速度、加速度后，每帧发送一次。
#
# False：
# 继续计算，但暂时不发送。
# 可以先观察位置单位、方向是否正确。
SEND_MOTION_DATA = True
# SEND_MOTION_DATA 是本地开关，不会自动处理主控命令。
# 若系统要求主控 START 后才允许发送，还需要把发送块放进已有的 START 状态判断中

# ====================串口定点数倍率======================
# 你现有协议的三个数据都是 int16，不能直接发送小数。
# 所以先乘倍率、四舍五入，再转换成整数。
#
# 主控端必须使用相同倍率还原。

# 位置：
# Python 发送前乘 10。
# 主控收到后除以 10.0，得到 mm。
#
# 例如：
# -23.5 mm → -235 → 主控还原为 -23.5 mm。
POSITION_SCALE = 10.0

# 速度：
# Python 发送前乘 10。
# 主控收到后除以 10.0，得到 mm/s。
#
# 例如：
# +12.3 mm/s → 123 → 主控还原为 +12.3 mm/s。
VELOCITY_SCALE = 10.0

# 加速度：
# Python 发送前乘 1。
# 主控收到后直接按 mm/s² 使用。
#
# 例如：
# -46 mm/s² → -46。
#
# 当前保留到整数 mm/s²。
ACCELERATION_SCALE = 1.0


# ====================像素坐标平滑参数======================
# 水管右端和钢球中心共同使用的平滑时间常数。
# 单位：秒。
#
# 0.06 秒 = 60 毫秒。
#
# 调大：
#     短时间抖动更小。
#     但对真实运动的跟随会变慢。
#
# 调小：
#     响应更快。
#     但保留的检测噪声更多。
#
# 设置为0：
#     相当于不进行这层坐标平滑。
#
# 建议先从0.06开始。
# 后面可以对比0.03、0.06、0.10。
# 不要设置成负数。
COORDINATE_TAU = 0.06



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

    # 创建 pipe_tracker 对象
    # 千万不要把 PipeTracker() 写进 while True: 循环里，
    # 否则每一帧都会重置对象，丢失上一帧记录和防跳变功能。
    #
    # 初始化水管跟踪器（必须在 while True 外面，只创建一次）
    pipe_tracker = PipeTracker(max_jump_px=15.0, smooth_alpha=0.35)

    #加载窗口
    # 不需要显示时，完全不执行窗口初始化。
    if SHOW_IMAGE:
        # 创建窗口，并指定为 "yolo inference"（允许自由调整大小/放大）
        cv.namedWindow("yolo inference", cv.WINDOW_NORMAL)
        #（可选）直接通过代码设定窗口的初始放大尺寸，比如宽 800、高 600
        cv.resizeWindow("yolo inference", 1280, 720)
        #调整图片显示位置
        cv.moveWindow("yolo inference", 10, 10)  # 原图窗口放在屏幕左侧 (10, 10) 位置

    # 所有计数器在 while 外面初始化，才能累计一段时间内的帧数。
    frame_count = 0
    total_frames = 0
    capture_sum = predict_sum = draw_sum = display_sum = 0.0
    fps = None
    report_start = time.perf_counter()


    # 模型检测器优化测试：
    # 分别累计预处理、BPU 调用、后处理的时间。
    preprocess_sum = 0.0
    infer_sum = 0.0
    postprocess_sum = 0.0

    # 计画图、提交显示、窗口事件处理优化测试：
    # 分别累计画图、提交显示、窗口事件处理的耗时。
    paint_sum = 0.0
    imshow_sum = 0.0
    waitkey_sum = 0.0

    # 可选：提前读取下一帧 
    # 如果用户选择开启提前取帧，就执行下面的代码
    if USE_PREFETCH:
        # (1)创建一个线程池:
        # max_workers=1表示只使用一个后台线程。
        # 不能让多个线程同时读取同一个 cap。
        capture_pool = ThreadPoolExecutor(max_workers=1)

        # (2)把第一次 cap.read 交给后台线程:
        # 注意这里写 cap.read，不写 cap.read()：
        # cap.read   表示把“这个操作”交给线程池,表示“这个函数本身”。
        # cap.read() 表示现在就执行读取，再把返回结果传进去;表示“现在立刻执行这个函数”。
        next_frame = capture_pool.submit(cap.read)

    # 串口是否实时发送数据标志位初始化
    ser_status = SerStatus.STOP.value

    # ==========================================
    # 保存像素坐标平滑状态
    # ==========================================

    # 平滑后的水管右端坐标。
    pipe_right_filtered = None

    # 平滑后的钢球中心坐标。
    ball_center_filtered = None

    # 上一次更新这些坐标时，对应图片的时间。
    coordinate_previous_time = None

    # 注意：
    # 这三个变量必须放在while外面。
    # 如果放在while里面，每帧都清空，就起不到平滑作用。

    while True:
        # ==================== 1、读取视频的一帧 ====================
        t0 = time.perf_counter()

        # 可选：提前读取下一帧 
        # 如果用户选择开启提前取帧，就执行下面的代码
        if USE_PREFETCH:
            # 获取后台取帧任务的结果:
            # 如果图片已经准备好，就直接返回；
            # 如果还没准备好，就在这里等待。
            success, frame = next_frame.result()
        else:
            # 不使用 Python 提前取帧时，由主线程直接读取。
            # GStreamer 内部仍然可以持续采集和解码。
            success, frame = cap.read()

        t1 = time.perf_counter()

        if not success or frame is None:
            print("读取摄像头画面失败")
            break

        # =====================保存当前图片对应的时间=====================
        # t1 是图片读取操作返回后，立即记录的时间。
        #
        # 使用它计算相邻图片的时间间隔，
        # 而不是使用“1 / FPS”作为固定时间间隔。
        #
        # 这里是应用取得图片的时间，
        # 仍然只是对摄像头实际拍摄时间的近似。
        sample_time = t1

        if USE_PREFETCH:
            # 当前这一帧已经交给主线程。
            # 立即让后台开始读取下一帧。
            #
            # 后面裁剪 ROI、检测、显示当前图片时，
            # 后台可以同时准备下一张图片。
            next_frame = capture_pool.submit(cap.read)

        # 调试信息打印：
        # % 是取余数。
        # 当累计帧数为 0、30、60……时，余数为 0。
        # 因此只在这些帧打印调试信息。调试信息才受打印开关控制。
        if PRINT_DETAILS and PRINT_CAM and total_frames % PRINT_EVERY == 0:
            print("--------------------")
            print("读取成功，画面尺寸：", frame.shape)
            
            # OpenCV 有时可以查询到管线帧率，
            # 但某些 GStreamer 管线会返回 0 或不准确的值。
            if USE_GSTREAMER:
                print("OpenCV 报告的摄像头帧率(GStreamer):", cap.get(cv.CAP_PROP_FPS), "FPS")

        

        # # ==================== 1、传统视觉识别水管 ====================
        
        # # ==================== 1.1、裁剪ROI——经传统cv识别水管时使用 ====================
        # if IF_CV:
        #     img_roi = frame[Y_ROI_TOP:Y_ROI_BOTTOM, X_ROI_TOP:X_ROI_BOTTOM]
        #     # 测试：
        #     # frame = img[Y_ROI_TOP-100:Y_ROI_BOTTOM+100, X_ROI_TOP:X_ROI_BOTTOM]

        #     # ==================== 1.2、图像处理部分 ====================
        #     gray = cv.cvtColor(img_roi, cv.COLOR_BGR2GRAY)
        #     blur = cv.GaussianBlur(gray, (5, 5), 0)  # 抑制细小噪声，保留主体轮廓。

        #     # Otsu 根据当前 ROI 的灰度分布自动选择一个全局阈值。
        #     # threshold 的第一个返回值是阈值数值，第二个返回值才是二值图。
        #     binary_mode = cv.THRESH_BINARY
        #     if PIPE_IS_DARK:    # 水管比背景亮：False；比背景暗：True。
        #         binary_mode = cv.THRESH_BINARY_INV
        #     otsu_value, th = cv.threshold(blur, 0, 255, binary_mode + cv.THRESH_OTSU)

        #     #备一个3×3的小方块，作为修补二值图时使用的工具。
        #     kernel = np.ones(
        #         (3, 3), # 小方块的大小。
        #         dtype=np.uint8)# 数字的存储类型，这里按这个写即可。
        #     # 用这个小方块，对二值图做“闭运算”。先膨胀、再腐蚀，尝试补上细小裂缝。
        #     # 先膨胀：让白色区域向外扩一点。
        #     # 再腐蚀：让白色区域向内缩回来。
        #     th = cv.morphologyEx(
        #         th,     # 要处理的黑白图片。
        #         cv.MORPH_CLOSE, # 选择“闭运算”这种处理方式。
        #         kernel)  # 使用刚才准备的3×3小方块。

        #     #沿着白色区域的边缘，找出轮廓。
        #     # 此时只找到了轮廓，还没有判断哪个是水管。
        #     contours, hierarchy = cv.findContours(
        #         th, #在这张二值图中找轮廓
        #         cv.RETR_LIST, #列出找到的轮廓，包括内部孔洞的边界
        #         cv.CHAIN_APPROX_SIMPLE)#减少直线段上重复保存的点，节省存储



        # ==================== 2、目标检测 ====================
        # % 是取余数。
        # 当累计帧数为 0、30、60……时，余数为 0。
        # 因此只在这些帧打印调试信息。
        if PRINT_DETAILS and PRINT_CAM and total_frames % PRINT_EVERY == 0:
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


        # ==================== 3.1、清空本帧需要的坐标 ====================
        # P1：
        # 摄像头与固定端的相对位置不变。
        # 使用完整画面中的固定横向像素坐标20。
        #
        # 改变分辨率、摄像头位置或图像裁剪后，
        # 需要重新标定这个值。
        pipe_left_x = 20    # 固定为默认值

        # 这些变量必须每帧重新设置。
        #
        # 如果本帧没检测到水管或钢球，
        # 对应变量就保持 None。
        #
        # 不能沿用上一帧坐标，
        # 否则会把旧位置误认为本帧的新测量。
        # pipe_left_x = None
        pipe_right_x = None
        ball_center_x = None

        # P2:
        # 用于选择本帧置信度最高的对应目标。
        #
        # 当前采用简单规则：
        # 多个水管框 → 选置信度最高的。
        # 多个钢球框 → 选置信度最高的。
        #
        # -1 比正常置信度小，所以第一个对应目标可以被选中。
        best_pipe_score = -1.0
        best_ball_score = -1.0

        # P3:
        # 传统视觉识别水管（全图坐标）
        cv_p_left = None
        cv_p_right = None
        cv_pipe_valid = False   # 当前水管坐标是否有效，有效才覆盖pipe_right_x


        # ==================== 3.2、如果开启传统视觉，用 OpenCV 精准提取水管端点 ====================
        if IF_CV:
            img_roi = frame[Y_ROI_TOP:Y_ROI_BOTTOM, X_ROI_TOP:X_ROI_BOTTOM]
            p_left, p_right, unit_vec, cv_pipe_valid = pipe_tracker.detect_endpoints(
                img_roi,
                pipe_is_dark=PIPE_IS_DARK,
                fixed_thresh=PIPE_FIXED_THRESH,
            )

            # 只有 cv_pipe_valid 为 True 时，才更新本帧有效坐标！
            # 若 cv_pipe_valid 为 False，pipe_right_x 保持 None，calculate_motion 会自动清空历史
            if cv_pipe_valid:
                # 将 ROI 局部坐标还原为全图坐标
                cv_p_left = (float(p_left[0]) + X_ROI_TOP, float(p_left[1]) + Y_ROI_TOP)
                cv_p_right = (float(p_right[0]) + X_ROI_TOP, float(p_right[1]) + Y_ROI_TOP)

                # 右端实时更新（左端已固定为 20，如果你想让左端也动态更新就取消下面注释）
                # pipe_left_x = cv_p_left[0]
                pipe_right_x = cv_p_right[0]

        # # ==================== 测试:过滤水管结果 ====================
        # # 当前模型：0 是水管，1 是钢球。
        # # 比较后得到一个布尔数组：
        # # 钢球位置是 True，其他位置是 False。
        # ball_mask = class_ids == 1

        # # 三组数据使用同一个筛选条件，确保仍然一一对应。
        # boxes = boxes[ball_mask]
        # scores = scores[ball_mask]
        # class_ids = class_ids[ball_mask]

        # # 后面的画框函数也只收到钢球结果。
        # result = boxes, scores, class_ids
        # # ==================== 测试:过滤水管结果 ====================

        # % 是取余数。
        # 当累计帧数为 0、30、60……时，余数为 0。
        # 因此只在这些帧打印调试信息。
        # 1、调试时查看yolo检测信息打印逻辑
        #
        if PRINT_DETAILS and total_frames % PRINT_EVERY == 0:
            print(f"检测完成，共发现 {len(boxes)} 个目标。")

        # ==================== 3.2、遍历目标，分别保存水管和钢球坐标 ====================
        # zip 会把同一个目标的框、置信度、类别编号配在一起。
        for box, score, class_id in zip(boxes, scores, class_ids):
            #-------------------------------------------------
            # 传输数据处理部分——各目标统一处理部分
            # 取出其关键参数
            #-------------------------------------------------
            # x1、y1：框的左上角。
            # x2、y2：框的右下角。
            x1, y1, x2, y2 = box

            # 将坐标转换成普通 Python 浮点数。
            # x1, y1, x2, y2 = [float(value) for value in box]
          
            class_id = int(class_id)
            # 通过键获取字典的值
            class_name = CLASS_NAMES.get(class_id, f"unknown_{class_id}")

            # 当前这个目标的中心。
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            #-------------------------------------------------
            # 传输数据处理部分——水管部分
            # 只有在关闭 IF_CV 时，才使用 YOLO 的水管框，避免覆盖 OpenCV 的结果
            #-------------------------------------------------
            if (not IF_CV) and (class_id == PIPE_CLASS_ID):
                if score > best_pipe_score:
                    best_pipe_score = score

                    # 保存水管的左右横向参考坐标。
                    #
                    # 注意：
                    # 这里的 x1、x2 必须近似对应模块里
                    # PIPE_LENGTH_MM 所表示的那段水管两端。
                    #
                    # 如果框包含支架或挡片，位置换算会有误差。

                    # 左端已经在每帧初始化时固定为20，
                    # 不再使用YOLO框的左边缘覆盖它。
                    # pipe_left_x = x1  #固定为默认值

                    # 右端会随水管运动变化，需要保留实时更新。
                    pipe_right_x = x2

                    # 计算水管当前长度
                    shuiguan_length = x2 - x1

            #-------------------------------------------------
            # 传输数据处理部分——钢球部分
            # 
            #-------------------------------------------------
            elif class_id == BALL_CLASS_ID:
                if score > best_ball_score:
                    best_ball_score = score

                    # 钢球位置使用检测框中心。
                    # 不是使用钢球框的左边缘 x1。
                    ball_center_x = center_x

            #------------------------------------------------------
            # 信息打印部分
            #------------------------------------------------------
        
            # 有目标才打印，防止没有目标时报错：
            # NameError: name 'class_name' is not defined

            # 1、调试时查看yolo检测信息打印逻辑
            # % 是取余数。
            # 当累计帧数为 0、30、60……时，余数为 0。
            # 因此只在这些帧打印调试信息。
            if PRINT_DETAILS and total_frames % PRINT_EVERY == 0:
                # 有目标时的处理逻辑
                
                print(f"类别：{class_name}")
                print(f"置信度：{float(score):.3f}")
                print(
                    f"检测框：({x1:.1f}, {y1:.1f}, "
                    f"{x2:.1f}, {y2:.1f})"
                )
                print(f"中心坐标：({center_x:.1f}, {center_y:.1f})")
            
            
        # ==================== 3.4、调用模块，计算运动数据 ====================
        # 这一段必须放在上面的 for 循环外面！
        #
        # 原因：
        # 同一张图片只对应一个时间样本。
        # 不能检测到水管调用一次、检测到钢球又调用一次。
        #
        # 等所有目标遍历完，
        # 水管和钢球坐标分别确定以后，再统一调用一次。
        #
        # 即使某个目标没找到，也要调用：
        # 模块收到 None 后，会清空不再连续的历史。

        # 不加平滑像素坐标的版本
        # position_mm, velocity_mm_s, acceleration_mm_s2 = calculate_motion(
        #     pipe_left_x=pipe_left_x,
        #     pipe_right_x=pipe_right_x,
        #     ball_center_x=ball_center_x,
        #     sample_time=sample_time,
        # )

        # ==========================================
        # 先平滑像素坐标，再计算运动
        # ==========================================

        # 这里已经完成本帧目标遍历，
        # pipe_right_x、ball_center_x 是当前帧的原始检测坐标。
        #
        # 原始变量不覆盖，便于之后打印比较。
        if pipe_right_x is not None and ball_center_x is not None:

            if coordinate_previous_time is None:
                # 第一次取得有效坐标，直接初始化。
                # 不从0慢慢追赶，否则启动时会产生很大的假位移。
                pipe_right_filtered = float(pipe_right_x)
                ball_center_filtered = float(ball_center_x)

            else:
                # 使用图片对应的实际时间间隔。
                coordinate_dt = (
                    sample_time - coordinate_previous_time
                )

                if not (0.001 <= coordinate_dt <= 0.25):
                    # 与运动模块类似：
                    # 时间不连续时，不让旧坐标继续参与平滑。
                    #
                    # 如果你调整了模块中的采样间隔限制，
                    # 这里也对应调整。
                    pipe_right_filtered = float(pipe_right_x)
                    ball_center_filtered = float(ball_center_x)

                else:
                    # 根据时间间隔计算本次更新权重。
                    #
                    # TAU越大，权重越小，本次只改变较少的旧值。
                    # TAU为0时，权重为1，直接使用当前检测值。
                    coordinate_alpha = (
                        coordinate_dt
                        / (COORDINATE_TAU + coordinate_dt)
                    )

                    # 平滑水管右端。
                    pipe_right_filtered += coordinate_alpha * (
                        float(pipe_right_x) - pipe_right_filtered
                    )

                    # 使用相同权重平滑钢球中心。
                    ball_center_filtered += coordinate_alpha * (
                        float(ball_center_x) - ball_center_filtered
                    )

            # 保存本次图片时间。
            coordinate_previous_time = sample_time

        else:
            # 任意一个目标丢失时，清空坐标平滑状态。
            #
            # 下一次重新找到目标，直接从新坐标开始，
            # 不使用丢失之前的旧值。
            pipe_right_filtered = None
            ball_center_filtered = None
            coordinate_previous_time = None


        # ==========================================
        # 调用原来的运动计算模块
        # ==========================================

        # 左端仍使用你已经标定的固定值20。
        #
        # 右端和钢球使用平滑后的坐标。
        #
        # 目标丢失时，传入None，
        # 模块会照常清空自己的运动历史。
        position_mm, velocity_mm_s, acceleration_mm_s2 = calculate_motion(
            pipe_left_x=pipe_left_x,
            pipe_right_x=pipe_right_filtered,
            ball_center_x=ball_center_filtered,
            sample_time=sample_time,
        )

        # 调试：看原始值和平滑值——降低坐标抖动，以免速度和加速度过大
        if (
                PRINT_SER
                and total_frames % SER_INTERVAL == 0
                and pipe_right_filtered is not None
            ):
                print(
                    f"右端：原始={pipe_right_x:.2f}px，"
                    f"平滑={pipe_right_filtered:.2f}px | "
                    f"钢球：原始={ball_center_x:.2f}px，"
                    f"平滑={ball_center_filtered:.2f}px"
                )








        # ==================== 3.5、接收主控传来的命令 ====================
        # 接收反馈（如果有）
        # 不直接赋值给ser_status，而是先接收一个临时变量temp_status，
        # 如果它不是 None，我们再更新状态。
        temp_status = receive_data() 

        # 如果收到了有效状态，才更新 ser_status
        if temp_status is not None:
            ser_status = temp_status
        
        

        # ==================== 3.6、转换为整数，并发送给主控 ====================
        # 模块的返回情况：
        #
        # 目标丢失：
        #     None, None, None
        #
        # 只积累了一个或两个有效样本：
        #     当前位置, None, None
        #
        # 已经积累三个有效样本：
        #     当前位置, 速度, 加速度
        #
        # 因此，速度不是 None 时，
        # 才具备完整的三个运动数据。
        #
        # SEND_MOTION_DATA 只控制发送。
        # 关闭发送时，上面的运动计算仍然继续。

        # 发送信息给主控
        if SEND_MOTION_DATA and ser_status== SerStatus.START.value and velocity_mm_s is not None:
        # if SEND_MOTION_DATA and velocity_mm_s is not None:
            # 位置单位：mm。
            # 放大后保留到整数，适配 int16 协议。
            position_send = np.int16(
                round(position_mm * POSITION_SCALE)
            )

            # 速度单位：mm/s。
            velocity_send = np.int16(
                round(velocity_mm_s * VELOCITY_SCALE)
            )

            # 加速度单位：mm/s²。
            acceleration_send = np.int16(
                round(acceleration_mm_s2 * ACCELERATION_SCALE)
            )

            # 使用原来的发送函数。
            #
            # 三个数据的含义现在依次是：
            # data1：位置
            # data2：速度
            # data3：加速度
            #
            # 主控必须按这个顺序和前面约定的倍率解码。
            send_data(
                data1=position_send,
                data2=velocity_send,
                data3=acceleration_send,
            )

        # 2、调试时查看位置、速度、加速度的值的逻辑
        # (没经过倍率放大、转为int的操作的原生真实数值)
        if PRINT_SER and total_frames % SER_INTERVAL == 0:
            #
            # 每SER_INTERVAL帧显示一次运动计算结果：
            #

            # 这里打印的是本次统计时，最新一帧的运动结果，
            # 不是这SER_INTERVAL帧内所有位置的平均值。
            #
            # 运动计算和发送在每帧执行，
            # 这里只降低终端打印频率。

            # 打印当前是否进行串口持续发送
            print({ser_status})

            # 打印当前小球位置、速度、加速度
            if position_mm is None:
                print("钢球运动数据无效：缺少水管或钢球位置")

            elif velocity_mm_s is None:
                print(
                    f"钢球位置：{position_mm:+.1f} mm | "
                    "正在积累速度、加速度样本"
                )

            else:
                print(
                    f"位置：{position_mm:+.1f} mm | "
                    f"速度：{velocity_mm_s:+.1f} mm/s | "
                    f"加速度：{acceleration_mm_s2:+.1f} mm/s²"
                )
            # 注释：
            # {position_mm:+.1f}表示：
            # 正数显示 + 号；
            # 负数显示 - 号；
            # 保留一位小数。




        # ==================== 4、显示图片 ====================
        t3 = time.perf_counter()


        if SHOW_IMAGE:
            # 1、制作画好检测框的图片。
            paint_start = time.perf_counter()
            plotted = draw_detections(frame, result)
            paint_end = time.perf_counter()

            # 2、把图片提交给窗口。
            cv.imshow("yolo inference", plotted)
            imshow_end = time.perf_counter()

            # 3、处理窗口事件并读取按键。
            i = cv.waitKey(1)
            waitkey_end = time.perf_counter()

            paint_sum += paint_end - paint_start
            imshow_sum += imshow_end - paint_end
            waitkey_sum += waitkey_end - imshow_end

            if i == ord("q"):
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
        capture_sum += t1 - t0  # cap.read() 的时间。/主线程从开始请求结果，到拿到结果花了多久。
        predict_sum += t2 - t1  # 读取后的打印 + ROI 裁剪 + 检测，不是纯检测。
        draw_sum += t3 - t2     # 结果解析、运动计算、串口发送、目标信息打印
        display_sum += t4 - t3  # 画框、显示和窗口按键处理。

        # report_start：本次统计区间的起点。
        # t4：当前图片完成显示调用和打印后的时刻。
        # 两者相减，才是本次实际经过的秒数。
        elapsed = t4 - report_start

        # ==================== 输出 ====================
        # REPORT_INTERVAL = 1.0 表示至少经过约 1 秒后，再输出一次统计。
        # 这里不是暂停 1 秒，也不是要求每秒只能处理一帧。
        if PRINT_FPS and elapsed >= REPORT_INTERVAL:
            # FPS = 本段完成的帧数 / 本段实际经过的秒数。
            # 例如 1.2 秒完成 12 帧，FPS = 12 / 1.2 = 10。
            # 不能固定除以 REPORT_INTERVAL，因为实际耗时可能已经超过 1 秒。
            fps = frame_count / elapsed

            # 后面会多次计算：累计秒数 / 帧数 * 1000。
            # 所以先把公共乘数 1000 / 帧数保存下来。
            to_ms = 1000.0 / frame_count

            # “平均每帧”包含主循环各项工作的时间。
            print(f"处理FPS={fps:.1f} | 平均每帧={elapsed * to_ms:.1f} ms | ")

            # 分阶段名称按实际代码范围标注，避免误以为测到了纯推理耗时。
            #
            if USE_PREFETCH:
                print(f"主线程取图等待/读取={capture_sum * to_ms:.1f} ms | ")
            else:
                print(f"取帧={capture_sum * to_ms:.1f} ms | ")
            print(
                f"读取后的打印/ROI 裁剪/检测={predict_sum * to_ms:.1f} ms | "
                f"结果解析/运动计算/串口发送/目标信息打印={draw_sum * to_ms:.1f} ms | "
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


            # ==================== 仅计算:画图/提交显示/窗口事件处理 的时间 ====================
            print(
                f"制作检测图={paint_sum * to_ms:.1f} ms | "
                f"imshow={imshow_sum * to_ms:.1f} ms | "
                f"waitKey={waitkey_sum * to_ms:.1f} ms"
            )

            # 清零本段累计值，开始下一段统计。
            paint_sum = 0.0
            imshow_sum = 0.0
            waitkey_sum = 0.0
            # ==================== 仅计算:画图/提交显示/窗口事件处理 的时间 ====================

            # 本段统计结束，开始下一段，帧数和各阶段累计时间必须一起清零。
            # 这些清零语句要留在 if 里面，不能每处理一帧就执行。
            frame_count = 0
            capture_sum = predict_sum = draw_sum = display_sum = 0.0

            # 用“打印本条 FPS 之前的 t4”作为下一段的起点。
            # 这样，打印本条统计的时间会计入下一段，避免测速忽略打印开销。
            # 分阶段累计没有记录这部分，所以分阶段耗时之和可能略小于平均每帧。
            report_start = t4


except KeyboardInterrupt:
    # 无图像窗口时，可以在终端按 Ctrl+C 退出。
    print("\n收到 Ctrl+C，准备退出")
finally:
    # 尝试取消还没有开始的后台取帧任务。
    #
    # 注意：cancel() 不能强行中断已经执行中的 cap.read()。
    if next_frame is not None:
        next_frame.cancel()

    # 先等待后台线程结束，再释放摄像头。
    #
    # 不能在线程仍然读摄像头时，直接把 cap 释放掉。
    if capture_pool is not None:
        capture_pool.shutdown(wait=True)

    
    # 正常退出或出现异常时，都释放摄像头并关闭窗口。
    cap.release()
    # 只有创建过显示窗口时，才执行窗口关闭操作。
    if SHOW_IMAGE:
        cv.destroyAllWindows()

    # 关闭打开的串口。
    # 这里只关闭已有对象，不重新创建串口。
    if ser.is_open: # ser:前面配置串口时，建立的串口对象
        ser.close()