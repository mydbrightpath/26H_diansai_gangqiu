import cv2 as cv
import os
import time

from tool_camera import camera_format

# 这个是之前的摄像头配置代码，现在使用GStreamer
# 用另外一种配置了，故之前的配置不使用了，但是还是暂存在这里备份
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
# 1-申请 MJPG 格式。
# 从你的查询结果可知：
# 1920×1080 的 MJPG 支持 30 FPS；
# 1920×1080 的 YUYV 只支持 6 FPS。
# 因此，先明确申请 MJPG，避免使用到低帧率模式。
format_result = cap.set(
    cv.CAP_PROP_FOURCC,
    cv.VideoWriter_fourcc(*"MJPG"),
)

# 2-可选：设置摄像头的分辨率（例如设置为 640x480保证处理流畅度，还可设置为1080p:1920x1080）
# 实际是否支持取决于摄像头。
width_result = cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
height_result = cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

# 3-申请这一模式明确支持的 30 FPS。
# 不再申请 120 FPS，因为摄像头不支持
# “1920×1080 + MJPG + 120 FPS”这个组合。
fps_result = cap.set(cv.CAP_PROP_FPS, 60)   #FPS 的意思是“每秒多少帧”，一帧就是一张图像

# 4-尝试减少驱动中的缓存帧数。
# 摄像头或驱动可能不支持，不能保证一定生效。
buffer_result = cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
#缓存”可以理解为：摄像头已经拍好了，但程序还没来得及处理的图像暂存区。这一行是尝试减少读取旧画面的情况

# 5-查看各项设置调用是否被接受。
# True 表示这次设置调用返回成功；
# 最终仍要查询实际配置，并用计时结果验证。
print("格式设置返回值：", format_result)
print("宽度设置返回值：", width_result)
print("高度设置返回值：", height_result)
print("帧率设置返回值：", fps_result)
print("缓存设置返回值：", buffer_result)

# 6-查询驱动报告的最终配置。
print('驱动报告的宽、高、FPS:',
      cap.get(cv.CAP_PROP_FRAME_WIDTH), #cap.get(...)  查询：驱动报告它是多少。
      cap.get(cv.CAP_PROP_FRAME_HEIGHT),
      cap.get(cv.CAP_PROP_FPS)) #120.0 是驱动报告的配置值,不是用计时器实测出来的处理速度。

camera_format(cap)





while True:
    # ==================== 1、读取视频的一帧 ====================
    # 读取一帧:
    # success：是否读取成功。
    # frame：读取到的图片，后面可以交给检测器。
    # perf_counter 是用来精确测量时间间隔的，单位为秒。
    t0 = time.perf_counter()
    success, img = cap.read()
    t1 = time.perf_counter()

    # 读取是否成功，必须每帧检查。
    # 它与是否打印调试信息没有关系。
    if not success or img is None:
        print("读取摄像头画面失败")
        break