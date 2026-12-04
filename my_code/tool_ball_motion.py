"""
功能：
    根据水管左右参考端和钢球中心，
    计算钢球的控制位置、速度和加速度。

单位：
    位置：mm
    速度：mm/s
    加速度：mm/s²

本版本的主要变化：
    1. 先将位置标定到控制坐标，再计算运动。
    2. 使用最近多帧进行短窗口运动拟合。
    3. 继续对速度、加速度做轻量平滑。

注意：
    这里只估计运动，不会让错误的检测框自动变准确。
    水管端点、钢球中心和图片时间仍然需要可靠。

    每张图片调用一次。
    本模块只保存一个钢球的历史。
"""

from collections import deque

import numpy as np


# ==========================================
# 一、位置换算参数
# ==========================================

# 左右参考端之间的实际长度，单位 mm。
PIPE_LENGTH_MM = 250.0

# 线性标定参数。
#
# 输入：
# 从左参考端开始计算的原始距离：
# PIPE_LENGTH_MM * ball_ratio
#
# 输出：
# 最终发送给主控的控制坐标，单位 mm。
#
# 注意：
# 这两个参数必须对应你采集标定表时的原始计算方式。
#
# 你现在把左端从 YOLO 检测值改为固定20后，
# 原始计算方式发生了变化。
# 下面暂时保留原系数，但需要重新检查已知刻度，
# 有明显偏差时，应使用固定左端20的方式重新标定。
POSITION_K = -1.0369901000
POSITION_B = 132.7578516130


# ==========================================
# 二、运动拟合参数
# ==========================================

# 每次使用最近多少个有效样本进行运动拟合。
#
# 建议从7开始：
# 5：响应较快，但更容易受噪声影响。
# 7：起步使用的折中值。
# 9：通常更平滑，但观察的时间范围更长。
#
# 修改后需要重新启动程序。
# 不要小于3。
#
# 只用3个点时，二次曲线会穿过这3个点，
# 对位置噪声的抑制能力有限。
FIT_SAMPLES = 7

# 最小有效采样间隔，单位秒。
MIN_SAMPLE_DT = 0.001

# 最大连续采样间隔，单位秒。
#
# 超过该间隔，认为历史已经不连续，
# 清空后重新积累样本。
MAX_SAMPLE_GAP = 0.25


# ==========================================
# 三、额外平滑参数
# ==========================================

# 速度平滑时间常数，单位秒。
#
# 调大：更平滑，但跟随变化更慢。
# 调小：响应更快，但更容易抖动。
# 设为0：不额外平滑。
#
# 不要设为负数。
VELOCITY_TAU = 0.08

# 加速度平滑时间常数，单位秒。
#
# 加速度对噪声更加敏感，
# 所以起步时比速度使用更大的时间常数。
ACCELERATION_TAU = 0.15


# ==========================================
# 四、保存历史状态
# ==========================================

# 最近 FIT_SAMPLES 个样本。
#
# 每个样本：
# (图片时间, 已经标定好的控制位置)
#
# 新样本加入后，最旧的样本自动移除。
motion_samples = deque(maxlen=FIT_SAMPLES)

# 上一次平滑后的运动估计。
velocity_filtered = None
acceleration_filtered = None


# ==========================================
# 五、计算函数
# ==========================================

def calculate_motion(
    pipe_left_x,
    pipe_right_x,
    ball_center_x,
    sample_time,
):
    """
    输入：
        pipe_left_x：
            左参考端横向像素坐标。
            你当前使用完整画面的固定值20。

        pipe_right_x：
            本帧右参考端横向像素坐标。

        ball_center_x：
            本帧钢球中心横向像素坐标。

        sample_time：
            本帧对应的时间，单位秒。

    返回：
        position_mm,
        velocity_mm_s,
        acceleration_mm_s2

    目标丢失时：
        返回 None, None, None。

    样本尚未积累够时：
        返回当前标定位置, None, None。

    样本足够时：
        返回拟合位置、平滑速度、平滑加速度。
    """

    global velocity_filtered, acceleration_filtered

    # ==========================================
    # 1、目标丢失时清空历史
    # ==========================================

    if (
        pipe_left_x is None
        or pipe_right_x is None
        or ball_center_x is None
        or pipe_right_x <= pipe_left_x
    ):
        motion_samples.clear()

        velocity_filtered = None
        acceleration_filtered = None

        return None, None, None

    # ==========================================
    # 2、像素坐标换算为原始距离
    # ==========================================

    pipe_width_px = pipe_right_x - pipe_left_x

    ball_ratio = (
        (ball_center_x - pipe_left_x)
        / pipe_width_px
    )

    # 这是标定表中使用的原始输入量。
    # 暂时不在这里减125，也不重复移动原点。
    raw_position_mm = PIPE_LENGTH_MM * ball_ratio

    # ==========================================
    # 3、先标定，再保存历史
    # ==========================================

    # 标定后的坐标，才是后面运动计算使用的位置。
    #
    # 这样位置、速度、加速度的比例和正方向一致。
    measured_position_mm = (
        POSITION_K * raw_position_mm
        + POSITION_B
    )

    # ==========================================
    # 4、检查时间连续性
    # ==========================================

    if motion_samples:
        previous_time = motion_samples[-1][0]

        sample_dt = sample_time - previous_time

        if not (MIN_SAMPLE_DT <= sample_dt <= MAX_SAMPLE_GAP):
            motion_samples.clear()

            velocity_filtered = None
            acceleration_filtered = None

    # 保存的是已经标定的位置。
    motion_samples.append(
        (sample_time, measured_position_mm)
    )

    # 刚启动、丢失后重新找到目标时，
    # 先积累足够样本。
    #
    # 不把未知速度、加速度当成0。
    if len(motion_samples) < FIT_SAMPLES:
        return measured_position_mm, None, None

    # ==========================================
    # 5、整理最近几次时间和位置
    # ==========================================

    # 第一列是时间。
    # 第二列是标定位置。
    samples = np.array(
        motion_samples,
        dtype=float,
    )

    times = samples[:, 0]
    positions = samples[:, 1]

    # 将最新图片时间设为0。
    #
    # 例如：
    # [-0.24, -0.20, ..., -0.04, 0.00]
    #
    # 使用相对时间：
    # 既便于理解，也避免直接使用很大的时钟数值拟合。
    relative_times = times - times[-1]

    # ==========================================
    # 6、建立短时间运动公式
    # ==========================================

    # 希望找到：
    #
    # 位置 = p0 + v*t + 0.5*a*t²
    #
    # 对每个样本，建立一行：
    # [1, t, 0.5*t²]
    #
    # 三个待求参数依次是：
    # p0：最新时刻的位置。
    # v ：最新时刻的速度。
    # a ：短时间窗口内的加速度。
    matrix = np.column_stack(
        (
            np.ones_like(relative_times),
            relative_times,
            0.5 * relative_times ** 2,
        )
    )

    # ==========================================
    # 7、使用全部样本求解
    # ==========================================

    # 找到一组参数，使曲线尽量贴近这些位置样本。
    #
    # 不要求曲线穿过每个抖动点，
    # 从而减少相邻帧噪声直接参与求差的影响。
    coefficients, _, _, _ = np.linalg.lstsq(
        matrix,
        positions,
        rcond=None,
    )

    fitted_position_mm = float(coefficients[0])
    raw_velocity = float(coefficients[1])
    raw_acceleration = float(coefficients[2])

    # ==========================================
    # 8、额外平滑速度和加速度
    # ==========================================

    # 使用最近两次图片的真实时间间隔。
    dt = times[-1] - times[-2]

    velocity_alpha = (
        dt / (VELOCITY_TAU + dt)
    )

    acceleration_alpha = (
        dt / (ACCELERATION_TAU + dt)
    )

    if velocity_filtered is None:
        velocity_filtered = raw_velocity
        acceleration_filtered = raw_acceleration

    else:
        velocity_filtered += velocity_alpha * (
            raw_velocity - velocity_filtered
        )

        acceleration_filtered += acceleration_alpha * (
            raw_acceleration - acceleration_filtered
        )

    # ==========================================
    # 9、返回结果
    # ==========================================

    # 拟合位置对应最新时刻。
    # 速度、加速度再经过轻量平滑。
    #
    # 这些仍然是估计值。
    # 钢球静止时，也不保证每个数都严格等于0。
    return (
        fitted_position_mm,
        velocity_filtered,
        acceleration_filtered,
    )