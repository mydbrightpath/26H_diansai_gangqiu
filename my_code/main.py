import sys
from pathlib import Path
import cv2 as cv
import os
import time
from concurrent.futures import ThreadPoolExecutor
# Python 标准库提供的线程池。
from concurrent.futures import ThreadPoolExecutor

from my_draw import draw_detections
from tool_camera import camera_format
from tool_pyserial import send_data,receive_data


# 运行程序命令：
# PYTHONPATH=/usr/lib/python3/dist-packages /usr/bin/python /root/rdk_deploy/26H_diansai_gangqiu/my_code/main.py

# 查当前连接的摄像头命令：
# v4l2-ctl --list-devices 或 ls /dev/video*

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
os.environ['DISPLAY'] = 'localhost:10.0'

# 5、变量初始化
# (1)多线程：
# 初始设为 None，表示暂时还没有创建线程池、没有安排取帧任务,所以先用 None 表示
# 这样即使后面初始化失败，finally 也能安全判断是否需要清理。
# 多线程工具本身:
capture_pool = None     # 多线程,capture_pool 是线程池对象
# 多线程正在执行的某一次读取任务:
next_frame = None       # next_frame 是后台读取任务,它是一个任务对象,
                        # 创建后表示后台线程正在执行 cap.read()


# ==========================================
# 6、集中放置需要你调整的参数
# ==========================================
# ROI
Y_ROI_TOP =   270   # ROI区域在整体图片里面，上面的像素坐标y
Y_ROI_BOTTOM = 450  # ROI区域在整体图片里面，下面的像素坐标y
X_ROI_TOP =   0   # ROI区域在整体图片里面，左面的像素坐标x
X_ROI_BOTTOM = 1280  # ROI区域在整体图片里面，右面的像素坐标x

# 帧率打印
REPORT_INTERVAL = 1.0  # 大约每 1 秒输出一次 FPS 和平均耗时。
# 是否打印帧率
PRINT_FPS = False

# 是否打印详细调试信息(不包括帧率、串口传输数据 的打印)
# False：仍然计算目标位置，只是不逐帧把它打印到终端。
PRINT_DETAILS = False
# 开启详细输出后，每隔多少帧打印一次。
PRINT_EVERY = 30
# 是否打印摄像头相关数据
# (包括在详细调试信息里面,打开PRINT_DETAILS和PRINT_CAM才能显示)
PRINT_CAM = False

# 是否打印串口发送的数据
PRINT_SER = True
# 开启打印串口发送的数据后，每隔多少帧打印一次
SER_INTERVAL = 1

# 是否实时在图片上显示结果
SHOW_IMAGE = True     # 改成 False，可以测试不显示时的处理速度。

# 是否开启多线程,让读取下一张图片和当前图片的检测同时进行
# False：不使用 Python 后台线程提前取帧
# True：使用 Python 后台线程提前取帧,后台提前读取下一帧,主线程处理当前图片(多线程)
# 建议先用 False 测试，再改成 True 对比。
USE_PREFETCH = True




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

    #计画图、提交显示、窗口事件处理优化测试：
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

        # ==================== 1、裁剪ROI——不使用ROI ====================
        # frame = img[Y_ROI_TOP:Y_ROI_BOTTOM, X_ROI_TOP:X_ROI_BOTTOM]
        # 测试：
        # frame = img[Y_ROI_TOP-100:Y_ROI_BOTTOM+100, X_ROI_TOP:X_ROI_BOTTOM]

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

        # zip 会把同一个目标的框、置信度、类别编号配在一起。
        for box, score, class_id in zip(boxes, scores, class_ids):
            #-------------------------------------------------
            # 传输数据处理部分——各目标统一处理部分
            # 取出其关键参数
            #-------------------------------------------------
            # ROI中的坐标——也许不用转换？直接把这个传给主控？
            x1, y1, x2, y2 = box
          
            class_id = int(class_id)
            # 通过键获取字典的值
            class_name = CLASS_NAMES.get(class_id, f"unknown_{class_id}")

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            #-------------------------------------------------
            # 传输数据处理部分——水管部分
            # 
            #-------------------------------------------------
            if class_id == 0:
                # 计算水管当前长度
                shuiguan_length = x2 - x1

            #------------------------------------------------------
            # 信息打印部分
            #------------------------------------------------------
            # 有目标才打印，防止没有目标时报错：
            # NameError: name 'class_name' is not defined

            # % 是取余数。
            # 当累计帧数为 0、30、60……时，余数为 0。
            # 因此只在这些帧打印调试信息。
            if PRINT_DETAILS and total_frames % PRINT_EVERY == 0:
                # 有目标时的处理逻辑
                # 1、调试时查看yolo检测信息打印逻辑
                print(f"类别：{class_name}")
                print(f"置信度：{float(score):.3f}")
                print(
                    f"检测框：({x1:.1f}, {y1:.1f}, "
                    f"{x2:.1f}, {y2:.1f})"
                )
                print(f"中心坐标：({center_x:.1f}, {center_y:.1f})")
            
            # 2、调试时查看串口发送数据(位置、速度、加速度)逻辑
            if PRINT_SER and total_frames % SER_INTERVAL == 0:
                print(f"水管长度：{shuiguan_length}")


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
        draw_sum += t3 - t2     # 结果解析、目标信息打印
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