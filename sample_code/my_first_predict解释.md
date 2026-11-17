# 1
```python
PROJECT_DIR = Path(__file__).resolve().parent
```

这行代码的作用是：**自动找到当前这个 Python 文件所在的文件夹，把路径保存在 `PROJECT_DIR` 中。**

```python
PROJECT_DIR = Path(__file__).resolve().parent
c

假设你正在运行的文件是：

```text
/root/rdk_deploy/26H_diansai_gangqiu/my_first_predict.py
```

我们从左到右拆开看：

| 部分 | 意思 | 在这个例子里的结果 |
|---|---|---|
| `__file__` | 当前 Python 文件的路径 | 指向 `my_first_predict.py` |
| `Path(__file__)` | 把路径交给 `pathlib` 的 `Path` 来处理 | 得到一个路径对象 |
| `.resolve()` | 转成完整的绝对路径，并解析符号链接 | `/root/rdk_deploy/26H_diansai_gangqiu/my_first_predict.py` |
| `.parent` | 取这个路径的上一级，也就是文件所在的文件夹 | `/root/rdk_deploy/26H_diansai_gangqiu` |
| `PROJECT_DIR =` | 把得到的路径保存到这个变量里 | 后面可以反复使用 |

其中，`__file__` 前后各有**两个下划线**，是 Python 在运行脚本时提供的变量。

你也可以把这一行拆成多行理解：

```python
from pathlib import Path

# 当前 Python 文件的路径。
python_file = Path(__file__)

# 取得完整路径。
full_path = python_file.resolve()

# 去掉最后的文件名，取得所在文件夹。
PROJECT_DIR = full_path.parent

print("当前文件：", full_path)
print("项目文件夹：", PROJECT_DIR)
```

输出类似：

```text
当前文件： /root/rdk_deploy/26H_diansai_gangqiu/my_first_predict.py
项目文件夹： /root/rdk_deploy/26H_diansai_gangqiu
```

**为什么要这样写？**

后面可以根据程序的位置找到同文件夹中的图片：

```python
IMAGE_PATH = PROJECT_DIR / "test.jpg"
```

这里的 `/` 是 `Path` 提供的**拼接路径**操作，不是数学除法。得到：

```text
/root/rdk_deploy/26H_diansai_gangqiu/test.jpg
```

这样，无论你从哪个终端目录启动脚本，都能找到脚本旁边的 `test.jpg`。

注意：**如果以后把脚本放进 `AAB_mycode` 子文件夹，`.parent` 得到的就会是 `AAB_mycode`，不会自动识别项目根目录。** 当前写法适用于脚本直接放在项目根目录的情况。


# 2
**这段代码还没有开始检测。它做的是：告诉 Python 去哪里找官方代码，然后把检测所需的功能导入进来。**

我们分成三部分看。

**1．记住官方代码所在的文件夹**

```python
MODEL_ZOO_DIR = Path("/root/rdk_deploy/rdk_model_zoo")
```

意思是：

> 官方 Model Zoo 代码在 `/root/rdk_deploy/rdk_model_zoo`，把这个位置保存在变量 `MODEL_ZOO_DIR` 里。

这里的 `Path` 来自：

```python
from pathlib import Path
```

**这行只是记录路径，不会创建文件夹，也不会加载模型。**

**2．让 Python 能找到这个文件夹里的代码**

```python
sys.path.insert(0, str(MODEL_ZOO_DIR))
```

当你执行 `import` 时，Python 会去一些指定的文件夹里寻找代码。**`sys.path` 就是这些文件夹组成的列表。**

拆开看：

| 部分 | 含义 |
|---|---|
| `sys.path` | Python 查找模块的位置列表 |
| `str(MODEL_ZOO_DIR)` | 把路径对象变成字符串 |
| `.insert(0, ...)` | 把这个位置插到列表最前面，优先查找 |

所以这一行相当于告诉 Python：

> 等下导入代码时，先去 `/root/rdk_deploy/rdk_model_zoo` 里面找。

因为你自己的程序和官方代码分开放着：

```text
/root/rdk_deploy/
├─ 26H_diansai_gangqiu/
│  └─ sample_code/
│     └─ my_first_predict.py      ← 你正在写的程序
│
└─ rdk_model_zoo/                 ← 你想使用的官方代码
   └─ samples/
```

Python 不会自动搜索旁边所有项目，所以需要告诉它位置。

**这个修改只对当前 Python 进程生效，不会移动文件，也不会永久修改系统配置。**

**3．从官方文件中导入检测功能**

```python
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YoloDetect,
    YoloDetectConfig,
)
```

这里的点号表示 Python 包和模块的层级。在这个仓库中，对应下面的文件：

```text
/root/rdk_deploy/rdk_model_zoo/
└─ samples/
   └─ vision/
      └─ ultralytics_yolo/
         └─ runtime/
            └─ python/
               └─ detect.py
```

这条语句的意思是：

> 从官方的 `detect.py` 中，导入 `YoloDetect` 和 `YoloDetectConfig`，供自己的程序使用。

它们都是官方定义的 **类**，你暂时可以把类理解为“用于创建某种对象的模板”：

| 名称 | 作用 |
|---|---|
| `YoloDetectConfig` | 创建配置，记录模型路径、类别数量、置信度阈值等 |
| `YoloDetect` | 根据配置创建检测器，供后面加载模型和检测图片 |

括号只是为了方便换行，下面这样写含义也一样：

```python
from samples.vision.ultralytics_yolo.runtime.python.detect import YoloDetect, YoloDetectConfig
```

最后一行：

```python
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
```

则是：

> 从同目录下的 `cli.py` 中，导入名为 `resolve_platform` 的函数。

后面调用：

```python
resolve_platform("x5")
```

会取得官方程序定义的 **X5 平台配置**，供检测器使用。

把整段代码连起来理解就是：

```text
记住官方代码在哪里
        ↓
把它加入 Python 的查找范围
        ↓
导入“检测配置类”“检测器类”“平台配置函数”
        ↓
后面才开始配置和使用模型
```

这和你以前写的：

```python
from ultralytics import YOLO
```

属于同一种操作：**使用别人已经写好的功能。** 只是 Ultralytics 安装后，Python 通常已经知道去哪里找；这份官方示例代码放在独立文件夹里，所以我们额外指定了查找位置。

# 3、rdk中使用模型官方检测器
**这段代码是在填写检测器的“设置表”，告诉它：用哪个模型、在哪个平台运行、有几个类别、保留哪些检测结果。它还没有开始检测图片。**

你可以把整个使用过程分成三步：

```python
config = YoloDetectConfig(...)       # 第一步：填写设置
detector = YoloDetect(config)        # 第二步：根据设置加载检测器
result = detector.predict(...)      # 第三步：检测图片
```

我核对了你电脑上那份官方 `detect.py` 源码，下面按这份代码的实际功能解释。

**1．逐行理解你截图中的代码**

```python
config = YoloDetectConfig(
    model_path=str(MODEL_PATH),
    platform=resolve_platform("x5"),
    classes_num=2,
    score_thres=0.25,
)
```

`YoloDetectConfig` 是官方定义的一个**配置类**。调用它会创建一个配置对象，保存在变量 `config` 中。

初学时，你可以把 `config` 理解成一张填写好的表格：

| 设置项目 | 你的设置 |
|---|---|
| 模型在哪里 | `MODEL_PATH` 指向的 BIN 文件 |
| 目标平台 | RDK X5 |
| 模型类别数量 | 2 |
| 置信度阈值 | 0.25 |

括号里的 `model_path=...` 等叫作**关键字参数**，通过参数名字指定设置。每个参数之间用逗号隔开，最后一个逗号可以保留。

这里的配置对象也可以这样读取：

```python
print(config.model_path)
print(config.classes_num)
print(config.score_thres)
```

分别会打印模型路径、类别数量和置信度阈值。

**① `model_path=str(MODEL_PATH)`：指定模型文件**

假设前面写了：

```python
MODEL_PATH = Path(
    "/root/rdk_deploy/26H_diansai_gangqiu/"
    "gangqiu1.0_yolo11n_x5_bayese_640x640_nv12.bin"
)
```

那么：

```python
str(MODEL_PATH)
```

就是把 `Path` 路径对象转换成普通字符串，交给检测器使用。

这一项告诉检测器：

> 后面加载这个 BIN 模型。

它不会下载模型，也不会重新训练或量化模型。

**② `platform=resolve_platform("x5")`：指定平台配置**

```python
resolve_platform("x5")
```

是调用官方提供的函数，取得 **X5 的平台配置对象**，里面包含目标平台的相关设置和默认参数。

你可以把它理解为：

> 使用适合 RDK X5 的那套配置。

**它不是“切换到 GPU”的开关，也不会把其他平台的模型变成 X5 模型。** 你提供的 BIN 本身就必须为 X5 编译。

**③ `classes_num=2`：告诉程序模型有两个类别**

你的模型训练时定义的是：

```text
0 → shuiguan
1 → ball
```

所以填：

```python
classes_num=2
```

这个设置帮助程序正确理解模型输出中的类别数据。

**它不是“只检测两个目标”，也不是“让模型学会两个类别”。**

例如，同一张图片里有一根水管、三颗钢球，仍然是：

```text
类别数量：2
检测到的目标数量：可能是4
```

类别数量由训练好的模型决定，不能随便改成 `3` 来增加一种目标。

另外，`classes_num=2` 只说明数量，没有说明名字。你的程序还需要通过：

```python
CLASS_NAMES = {
    0: "shuiguan",
    1: "ball",
}
```

或者读取 `labels.names`，把编号换成名称。

**④ `score_thres=0.25`：设置置信度筛选阈值**

这一项相当于你之前 Ultralytics 中的：

```python
conf=0.25
```

例如，模型产生以下候选结果：

| 候选结果 | 置信度 | 使用 0.25 阈值时 |
|---|---:|---|
| 水管 | 0.95 | 通过置信度筛选 |
| 钢球 | 0.82 | 通过置信度筛选 |
| 另一个疑似钢球 | 0.18 | 被过滤 |

通过置信度筛选的框，还可能因为与其他框重复，在后面的 NMS 中被去掉。

一般来说：

- 阈值调高：保留的结果更少，可能减少误检，也可能增加漏检。
- 阈值调低：保留的结果更多，可能减少漏检，也可能增加误检。

先使用 `0.25`，结合实际测试调整。**置信度 0.95 不表示这个模型的整体准确率是 95%。**

**2．“官方检测器”到底是什么**

你现在使用的是官方 Model Zoo 中的：

```python
YoloDetect
```

它是一个 Python 类，代码位于板子的：

```text
/root/rdk_deploy/rdk_model_zoo/samples/vision/ultralytics_yolo/runtime/python/detect.py
```

它把图片检测涉及的多个步骤封装好了，方便你调用。

下面这行会创建检测器，并通过底层运行库加载模型：

```python
detector = YoloDetect(config)
```

之后：

```python
result = detector.predict(str(IMAGE_PATH))
```

就能检测一张图片。

你要区分这三个名称：

| 名称 | 是什么 | 作用 |
|---|---|---|
| `YoloDetectConfig` | 配置类 | 记录检测参数 |
| `YoloDetect` | 检测器类 | 提供加载和检测功能 |
| `detector` | 你创建的检测器对象 | 后续通过它调用 `.predict()` |

`detector` 是你自己取的变量名，也可以换成其他名字；`YoloDetect` 则是官方代码里的名称。

**模型通常只加载一次，然后反复使用。** 摄像头检测时应这样安排：

```python
detector = YoloDetect(config)  # 放在循环外，只加载一次

while True:
    # 读取一帧……
    # result = detector.predict(frame)
    ...
```

不要每处理一帧，就重新创建一次检测器。

**3．调用一次 `predict()`，它内部做了什么**

流程是：

```text
原始图片
   ↓
预处理：调整尺寸、补边、转换为 NV12
   ↓
推理：通过板端运行库调用 BPU 执行模型
   ↓
后处理：解码输出、筛选置信度、去除重复框、还原坐标
   ↓
返回检测框、置信度、类别编号
```

具体来说：

**预处理**

你的模型输入是 640×640，而测试图片不一定是这个大小。

检测器默认会等比例缩放图片，再补边到模型要求的尺寸，这叫 **letterbox**。然后将 OpenCV 使用的 BGR 图像转换成板端模型需要的 NV12 输入。

所以你可以直接传 JPG 路径或 OpenCV 图像，**不用手动提前制作 NV12 文件**。

**推理**

这一步调用模型进行计算。

模型刚输出的是一组数值张量，还不是最终可直接使用的“水管框”和“钢球框”。

**后处理**

检测器把这些数值解码成候选框和类别分数，再进行筛选。

其中 **NMS（非极大值抑制）**用于去除重复框：同一颗钢球周围可能预测出多个重叠框，程序尽量保留其中较合适的结果。

最后，它把坐标从模型处理的图像尺寸还原到**原始图片坐标**。

因此，你取得的：

```python
x1, y1, x2, y2
```

是原图上的像素坐标，通常不用自己再乘一个缩放比例。

**4．`predict()` 可以接收什么**

你当前这份检测器支持单张图片路径：

```python
result = detector.predict(
    "/root/rdk_deploy/26H_diansai_gangqiu/test.jpg"
)
```

也支持 OpenCV 读取的 BGR 图像数组：

```python
import cv2

image = cv2.imread(
    "/root/rdk_deploy/26H_diansai_gangqiu/test.jpg"
)

if image is None:
    raise RuntimeError("图片读取失败")

result = detector.predict(image)
```

摄像头的：

```python
success, frame = cap.read()
```

得到的 `frame` 也是这种图像数组，所以后面可以写：

```python
result = detector.predict(frame)
```

**这里的 `predict()` 不等同于 Ultralytics 的 `model.predict()`。** 当前接口处理单张图片或一帧图像，不会因为传入 `0` 就自动打开摄像头，也不会因为传入视频路径就自动逐帧处理。摄像头和视频循环需要由你自己的程序负责。

**5．返回的检测结果是什么**

```python
result = detector.predict(image)

boxes, scores, class_ids = result
```

这行把三组结果分别取出来：

| 变量 | 内容 |
|---|---|
| `boxes` | 所有目标的检测框，形状为 `(N, 4)` |
| `scores` | 所有目标的置信度，形状为 `(N,)` |
| `class_ids` | 所有目标的类别编号，形状为 `(N,)` |

`N` 表示检测到的目标数量。

例如，你之前那张图片可能得到类似结果：

```python
boxes = [
    [56.9, 289.2, 1158.4, 383.1],
    [1087.1, 307.3, 1140.3, 360.9],
]

scores = [0.95, 0.82]

class_ids = [0, 1]
```

这里为了说明写成列表，实际返回的是 NumPy 数组。

**相同位置的数据属于同一个目标：**

```text
boxes[0]、scores[0]、class_ids[0] → 第一个目标
boxes[1]、scores[1]、class_ids[1] → 第二个目标
```

所以用 `zip()` 可以把它们配起来：

```python
for box, score, class_id in zip(boxes, scores, class_ids):
    x1, y1, x2, y2 = box

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    print("类别编号：", int(class_id))
    print("置信度：", float(score))
    print("中心：", center_x, center_y)
```

没有检测到目标时，结果数组是空的，循环不会进入，属于正常情况。

**6．还有哪些常用配置**

源码中还有以下设置，现阶段先了解用途即可：

| 参数 | 含义 | 当前建议 |
|---|---|---|
| `resize_type` | `1` 为等比例缩放补边；`0` 为直接拉伸 | 保持默认 `1` |
| `nms_thres` | 根据框的重叠程度去除重复框 | 使用 X5 平台默认值 `0.70` |
| `input_shape` | 模型元数据缺失时使用的输入尺寸后备设置 | 正常从模型读取，不必填写 |
| `reg` | 检测框解码使用的 DFL 参数 | 当前 YOLO11 保持默认 `16` |
| `strides` | 三个检测特征层的步长 | 当前模型保持 `[8, 16, 32]` |

注意，`nms_thres` 和 `score_thres` 是两回事：

```text
score_thres：这个框的分数够不够？
nms_thres：这个框是否与另一个框过于重复？
```

这些解码参数也不是随意调优的全部开关，像 `reg`、`strides` 必须与模型结构匹配。

**7．检测器不负责自动画图、保存或显示**

你当前这份 `YoloDetect.predict()` 负责返回结果，**不会自动画框、保存图片或弹出窗口**。

之前运行官方 `main.py` 时会保存结果，是因为 `main.py` 在检测之后，又调用了画图和保存代码。

因此，自己的程序需要分清：

```python
result = detector.predict(image)  # 得到检测数据

# 后面自己决定：
# 打印中心坐标
# 用 cv2.rectangle 画框
# 用 cv2.imwrite 保存
# 根据钢球位置发送控制指令
```

你现在最需要掌握的就是这三行：

```python
config = YoloDetectConfig(...)       # 设置怎么检测
detector = YoloDetect(config)        # 加载检测器
boxes, scores, class_ids = detector.predict(image)  # 取得结果
```

先用官方检测器取得正确结果，再写你自己的钢球位置判断、摄像头循环和控制逻辑。底层解码等细节可以在这条流程熟悉之后逐步学习。


# 4、解释“文件位置”的配置
**这些路径主要解决两个问题：去哪里找模型、图片，以及去哪里找官方 Python 代码。这不是 RDK 特有的要求，电脑上的 Python 也需要知道这些位置。**

你以前也写过文件位置，只是写得更简短：

```python
model = YOLO("models/gangqiu1.0_yolo11n.pt")
```

这里的 `"models/gangqiu1.0_yolo11n.pt"` 就是模型路径。

我们把截图分成两部分理解。

**1．`PROJECT_DIR`：方便找到自己的模型和图片**

```python
PROJECT_DIR = Path(__file__).resolve().parent
```

意思是：

> 找到当前 Python 文件所在的文件夹，保存在 `PROJECT_DIR` 中。

然后可以写：

```python
MODEL_PATH = PROJECT_DIR / "模型.bin"
IMAGE_PATH = PROJECT_DIR / "test.jpg"
```

假设程序和文件这样放：

```text
/root/rdk_deploy/26H_diansai_gangqiu/
├─ my_first_predict.py
├─ 模型.bin
└─ test.jpg
```

程序就能根据自己的位置，找到旁边的模型和图片。

**为什么不直接写 `"test.jpg"`？**

因为：

```python
IMAGE_PATH = "test.jpg"
```

通常是相对于**启动程序时的工作目录**查找，不一定是相对于 Python 文件所在目录。

例如，你在 `/root` 下运行：

```bash
python3 /root/rdk_deploy/26H_diansai_gangqiu/my_first_predict.py
```

程序里的 `"test.jpg"` 通常就会指向：

```text
/root/test.jpg
```

于是可能找不到图片。根据脚本位置拼接路径，可以减少这种问题。

**注意你现在的实际目录：** 前面截图显示脚本位于 `sample_code` 中。如果确实是：

```text
26H_diansai_gangqiu/
├─ sample_code/
│  └─ my_first_predict.py
├─ 模型.bin
└─ test.jpg
```

那么项目根目录应该取两次上一级：

```python
# 当前文件 → sample_code → 项目根目录
PROJECT_DIR = Path(__file__).resolve().parent.parent
```

变量叫 `PROJECT_DIR` 不代表它会自动识别项目，必须根据实际层级选择。

**2．`MODEL_ZOO_DIR` 和 `sys.path`：让 Python 找到官方代码**

```python
MODEL_ZOO_DIR = Path("/root/rdk_deploy/rdk_model_zoo")

sys.path.insert(0, str(MODEL_ZOO_DIR))
```

这两行告诉 Python：

> 我需要调用的官方代码放在这个目录，请到这里查找。

因为你的程序和官方代码分开存放：

```text
/root/rdk_deploy/
├─ 26H_diansai_gangqiu/       ← 自己的项目
└─ rdk_model_zoo/             ← 官方代码
   └─ samples/
      └─ ……
```

加上查找位置后，下面才能找到官方的 `detect.py`：

```python
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YoloDetect,
    YoloDetectConfig,
)
```

**为什么电脑端不需要这两行？**

你电脑上的 Ultralytics 已经通过 `pip install` 或 `pip install -e .` 安装进 Python 环境，因此 Python 已经知道去哪里找：

```python
from ultralytics import YOLO
```

但我们现在使用的 Model Zoo 是**下载到另一个文件夹中的源码**。下载代码不等于已经把它安装进 Python 的查找环境，所以目前手动添加位置。

这和板子还是电脑无关，区别在于**这份代码是怎样安装、怎样组织的**。

你可以这样记：

| 代码 | 解决的问题 |
|---|---|
| `PROJECT_DIR` | 自己项目的文件在哪里？ |
| `MODEL_PATH`、`IMAGE_PATH` | 要加载哪个模型、哪张图片？ |
| `MODEL_ZOO_DIR`、`sys.path.insert(...)` | 要调用的官方 Python 代码在哪里？ |
| `from ... import ...` | 从找到的官方代码中取用哪些功能？ |

**这些代码只是在指定和查找位置，不会复制文件、上传文件，也不会开始推理。** 真正检测图片的是后面的：

```python
result = detector.predict(str(IMAGE_PATH))
```