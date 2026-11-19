import time


def ifhave_thisinfo(detector):
    """
    检查当前rdk板端官方检测器是否具有以下属性
    (本函数在加载检测器后调用，用以检查)
    如果具有以下属性(三个都是 True 时)
    可以自己进行:预处理/BPU 调用/后处理
    而不是直接使用官方的完全版接口:predict()

    使用场景：
    分开看预处理/BPU 调用/后处理的时间
    判断后面应该优化图片转换、模型，还是后处理
    """
    print("有 preprocess：", hasattr(detector, "preprocess"))
    print("有 infer：", hasattr(detector, "infer"))
    print("有 postprocess：", hasattr(detector, "postprocess"))


# # 不太能直接用，要封装得进行修改
# def time_predict_3part(detector,frame):
#     # 1、预处理：
#     # 包括尺寸处理、颜色格式转换、构造模型输入等。
#     preprocess_start = time.perf_counter()
#     prepared = detector.preprocess(frame)
#     preprocess_end = time.perf_counter()

#     # 2、调用板端运行库执行模型。
#     # 这里可能还包含运行库和数据搬运开销，
#     # 不能完全等同于芯片内部纯计算时间。
#     outputs = detector.infer(prepared)
#     infer_end = time.perf_counter()

#     # 3、后处理：
#     # 把模型输出变成检测框、置信度、类别，并还原到 frame 的坐标。
#     result = detector.postprocess(
#         outputs,
#         transform=prepared.transform,
#     )
#     postprocess_end = time.perf_counter()

#     preprocess_sum += preprocess_end - preprocess_start
#     infer_sum += infer_end - preprocess_end
#     postprocess_sum += postprocess_end - infer_end
