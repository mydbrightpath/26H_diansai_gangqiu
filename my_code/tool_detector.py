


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
