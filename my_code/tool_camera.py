import cv2 as cv

def camera_format(cap):
    """
    测试时：
    查询 OpenCV 当前使用的摄像头格式。
    FOURCC 是由四个字符组成的格式名称，例如 MJPG、YUYV。
    """
    

    fourcc_value = int(cap.get(cv.CAP_PROP_FOURCC))

    # 从这个整数中，依次取出四个字符。
    fourcc_name = "".join(
        chr((fourcc_value >> (8 * index)) & 0xFF)
        for index in range(4)
    )

    print("摄像头当前格式：", fourcc_name)

def set_camera(cap):
    """
    测试时：
    还未完成，先复制的
    """
    # ==================== 摄像头参数设置 ====================

    # 1、申请 MJPG 格式。
    #
    # 从你的查询结果可知：
    # 1920×1080 的 MJPG 支持 30 FPS；
    # 1920×1080 的 YUYV 只支持 6 FPS。
    #
    # 因此，先明确申请 MJPG，避免使用到低帧率模式。
    format_result = cap.set(
        cv.CAP_PROP_FOURCC,
        cv.VideoWriter_fourcc(*"MJPG"),
    )

    # 2、保持原来的 1920×1080。
    #
    # 这一轮只测试格式变化，
    # 暂时不改变分辨率，因此原来的 ROI 坐标也先保留。
    width_result = cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    height_result = cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

    # 3、申请这一模式明确支持的 30 FPS。
    #
    # 不再申请 120 FPS，因为摄像头不支持
    # “1920×1080 + MJPG + 120 FPS”这个组合。
    fps_result = cap.set(cv.CAP_PROP_FPS, 60)

    # 4、尝试减少驱动中的缓存帧数。
    #
    # 摄像头或驱动可能不支持，不能保证一定生效。
    buffer_result = cap.set(cv.CAP_PROP_BUFFERSIZE, 1)

    # 5、查看各项设置调用是否被接受。
    #
    # True 表示这次设置调用返回成功；
    # 最终仍要查询实际配置，并用计时结果验证。
    print("格式设置返回值：", format_result)
    print("宽度设置返回值：", width_result)
    print("高度设置返回值：", height_result)
    print("帧率设置返回值：", fps_result)
    print("缓存设置返回值：", buffer_result)

    # 6、查询驱动报告的最终配置。
    actual_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv.CAP_PROP_FPS)

    # FOURCC 返回的是整数，需要转换成四个字符才能看懂。
    fourcc_value = int(cap.get(cv.CAP_PROP_FOURCC))
    actual_format = "".join(
        chr((fourcc_value >> (8 * index)) & 0xFF)
        for index in range(4)
    )

    print("当前摄像头格式：", actual_format)
    print("当前摄像头尺寸：", actual_width, "×", actual_height)
    print("驱动报告的帧率：", actual_fps)
