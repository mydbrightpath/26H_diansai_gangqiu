**八、把“检测”再拆开计时，避免误判模型慢**

我核对了当前 [RDK 官方检测器源码](https://github.com/D-Robotics/rdk_model_zoo/blob/main/samples/vision/ultralytics_yolo/runtime/python/detect.py)，它提供了：

```text
preprocess → infer → postprocess
```

你的板端代码版本可能更旧，加载检测器后可以先检查：

```python
print("有 preprocess：", hasattr(detector, "preprocess"))
print("有 infer：", hasattr(detector, "infer"))
print("有 postprocess：", hasattr(detector, "postprocess"))
```

三个都是 `True` 时，可以进行下面的诊断。

在 `while True` 外面初始化：

```python
# 分别累计预处理、BPU 调用、后处理的时间。
preprocess_sum = 0.0
infer_sum = 0.0
postprocess_sum = 0.0
```

把：

```python
result = detector.predict(frame)
```

替换为：

```python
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
```

原来后面的：

```python
t2 = time.perf_counter()
```

继续保留。

在你现有的：

```python
if elapsed >= REPORT_INTERVAL:
```

里面，**清零 `frame_count` 之前**加入：

```python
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
```

这样才能判断后面应该优化图片转换、模型，还是后处理。

如果你板端版本缺少这些接口，就继续保留原来的 `predict()`，不要直接套用。

---