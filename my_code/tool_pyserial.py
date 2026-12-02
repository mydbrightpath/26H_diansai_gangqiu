import time
import serial  # 导入串口通信库 (pyserial)
import struct  # 导入二进制数据打包库
import numpy as np
from enum import Enum

# ==========================================
# 功能函数：计算校验位
# 校验位构成：(八位16进制数作为帧头)
# 帧头的八位 + 传输的数据1的高八位 + 传输的数据1的低八位 + ……
# + 传输的数据n的高八位 + 传输的数据n的低八位
# ==========================================
def check_init(check_packets):
    check = 0
    for check_packet in check_packets:
        num_16bit = check_packet & 0xFFFF   
        # 加上有符号16位整数高八位
        check += (num_16bit >> 8) & 0xFF    #0xFF:1111 1111
        # 加上有符号16位整数低八位
        check += num_16bit & 0xFF
    return np.uint16(check)


# ==========================================
# 用类构建状态机：
# 这个代表的是接收串口数据列表receive_datas的序号，
# 更直观的看出来当前列表对应序号里面储存的值的作用
# ==========================================
class ReceiveDataId(Enum):
    """ 用类构建状态机：
        这个代表的是接收串口数据列表receive_datas的序号,
        更直观的看出来当前列表对应序号里面储存的值的作用

        名字即为其对应含义
    """
    FH = 0    # 帧头
    COMMAND = 1     # 命令字
    BIT = 2     # 长度(载荷的长度,命令帧里面没有载荷,所以为0),一字节就是1
    CHECK = 3   # 校验位
# # 使用
# receive_datas[FH] #等价于receive_datas[0]

class SendDataId(Enum):
    """ 用类构建状态机：
        这个代表的是 发送串口数据列表的序号,
        更直观的看出来当前列表对应序号里面储存的值的作用

        名字即为其对应含义
    """
    POSITION = 0    #位置——小球现在在的刻度换算成整数
    VELOCITY = 1
    ACCELERATION = 2

class SerStatus(Enum):
    """ 用类构建状态机：
        这个代表的是 自定义的命令字,来控制当前是否开启连续的串口数据传输
        更直观的看出来当前自定义的数字所对应的含义

        名字即为其对应含义
    """
    START = 1   # b"\x01"
    STOP = 2    # b"\x02"






# ==========================================
# 第二步：构建数据打包与发送函数
# 要发送什么数据就在这里面加：
# 1、形参个数
# 2、struct.pack()里面的数据类型
# 3、struct.pack()里面的待发送数据格式（data1……）
# ==========================================
def send_data(data1, data2, data3):
    """
    将控制数据打包成二进字节流并发送给单片机
    如果需要更多/更少的数据直接在这里修改就可以了
    """
    
    # 协议格式设计：
    # > : 大端序传输
    # B : uint8 1字节无符号整数 (0~255) -> 用于帧头 (0xAA, 0xAF) 和 帧尾 (0x55)
    # h : int16 2字节有符号整数 (-32768~32767) -> 用于数据 (flag, x, y, angle)
    # x ：只负责跳过包头包尾，不会检查是否正确(2x：跳过 2 字节包头，x：跳过 1 字节包尾)
    # 结构：[0xAA][0xAF] [data1][data2][data3][data4] [0x55]  (共 11 个字节)

    check = check_init([0x52,data1,data2,data3])

    #------------------------------#
    # 发送数据格式：
    # 帧头：uint8 (B) 0x52
    # 数据1 + 数据2 + …… + 数据n
    # 校验位
    #------------------------------#
    data_packet = struct.pack(
        '>B hhh H', 0x52, data1, data2, data3, check,
        #             B     h       h       h    H
    )

    # 将打包好的二进制数据写入串口
    ser.write(data_packet)

# ==========================================
# 第三步：构建数据接收读取函数（可选，根据控制反馈需求）
# 要更改接收的东西需要改的地方：
# 1、struct.unpack()里面对应的变量类型
# 2、receive_data_id类里面序号所对应的名字
# 3、接收数据的顺序 与 struct.unpack()里面的变量类型 和 receive_data_id类里面序号所对应的名字 的顺序一一对应
# 
# 知识点：
# [:2] 完整写出来就是 [0 : 2]，提取从开头（索引 0）开始、到索引 2 之前（不包括 2）的前 2 个元素。
# [-1:] 把最后一个元素单独拿出来,提取包含最后一个元素的新列表
# ==========================================
def receive_data():
    """从单片机读取串口反馈数据"""
    try:
        if ser and ser.isOpen() and ser.in_waiting > 0:
            # 读取等待缓冲区中的所有数据
            rx_data = ser.read(ser.in_waiting)
            #有数据才进行解析操作
            if rx_data is not None:
                #检测包头、包尾
                if (rx_data[:1] == b"\x52") :   
                    # 解析:提取出除了包头包尾外实际需要的数据
                    receive_datas = struct.unpack(">B B B H", rx_data)  #2x：跳过 2 字节包头，x：跳过 1 字节包尾，x 只负责跳过，不会检查包头包尾是否正确
                    print(f'收到单片机回复: {receive_datas}')
                    # 检查校验位
                    if receive_datas[-1:] == check_init(receive_datas[:-1]): # [-1:]列表最后一个元素,[:-1]除了列表最后一个元素
                        # 根据解析内容判断当前命令
                        if receive_datas[ReceiveDataId.COMMAND] == SerStatus.START:
                            ser_status = SerStatus.START
                            return ser_status
    except struct.error:    #如果接收到的字节数错误，会报"struct.error"
        print("需要一个正确字节的缓冲区。当前传入数据总字节数错误")

#-----------------------------------------------------------#
# 接收数据格式：(命令帧：-启动帧)
# 帧头：uint8 (B) 一字节 -0x52
# 命令字：uint8 (B) 一字节 -0x01 (自定义为 START)
# 长度： uint8 (B) 一字节 命令帧通常不需要载荷,设为 0 即可
# 校验位: uint16 (H) 帧头 + 命令字 + 长度 (如果不是8位的则拆成高八位低八位)
#-----------------------------------------------------------#




# ==========================================
# 第四步：串口通信测试 / 运行主循环
# ==========================================
if __name__ == '__main__':
    try:
        # ==========================================
        # 第一步：初始化串口配置与连接
        # ==========================================
        # Windows 系统下通常是 'COM3', 'COM4' 等
        # Linux/树莓派/Jetson 下通常是 '/dev/ttyUSB0' 或 '/dev/ttyAMA0'
        # 或'/dev/ttyS1'—— 40P排针上的串口
        # 波特率必须和单片机保持一致，常用 115200 或 9600
        ser = serial.Serial(port='/dev/ttyS7', baudrate=115200, timeout=0.5)
        # '/dev/ttyS1'——X5 的 UART1
        # '/dev/ttyS7'——X5 的 UART7

        
        print('开始串口通信测试 (按 Ctrl+C 退出)...')

        flag = 0
        ser_status = SerStatus.STOP

        while True:
            # 模拟视觉识别到的特征数据
            test_flag = 1
            test_x = 320
            test_y = 240
            test_angle = 45

            # 1. 发送数据
            send_data(data1=test_flag, data2=test_x, data3=test_y)
            flag += 1
            # print(
            #     f'已发送: Flag={test_flag}, X={test_x}, Y={test_y},'
            #     f' Angle={test_angle}'
            # )

            print(check_init([0x52,test_flag,test_x,test_y]),flag)

            # 2. 接收反馈（如果有）
            # 不直接赋值给ser_status，而是先接收一个临时变量temp_status，
            # 如果它不是 None，我们再更新状态。
            temp_status = receive_data() 

            # 如果收到了有效状态，才更新 ser_status
            if temp_status is not None:
                ser_status = temp_status
            
            print({ser_status})

            # 3. 控制发送频率（避免频繁发送挤爆单片机串口缓冲区）
            time.sleep(0.05)  # 20Hz 发送频率

    except KeyboardInterrupt:
        print('\n中断程序!')

    # ==========================================
    # 第五步：释放与关闭串口资源
    # ==========================================
    finally:
        if ser and ser.isOpen():
            ser.close()
            print('串口已安全关闭。')




# ==========================================
# 不作为函数使用，用来说明大端传输和接收的数据是什么样子处理的
# ==========================================
#大端传输 16位有符号整数
def send_int16_data(num):
    """ 将一个 16位有符号 数据打包成二进制字节流并发送给单片机
        数据: -32768~32767
        将传进来的数据拆成 高八位,低八位分开的两个uint8
    """
    #将Python的有符号整数转换为 16 位补码无符号的 (高字节, 低字节)
    # & 0xFFFF 作用：将负数限制在 16 位补码范围内（如 -120 转换为 0xFF88）
    num_16bit = num & 0xFFFF

    #强制类型转换,将列表转换为bytearray类型,bytearray的元素必须是字节
    data_packet = bytearray(
        [
        #提取出高八位
        (num_16bit >> 8) & 0xFF,    #0xFF:1111 1111
        #提取出低八位
        num_16bit & 0xFF,
        ]
    )
    # 将打包好的二进制数据写入串口
    ser.write(data_packet)