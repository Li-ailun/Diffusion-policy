#九维

### 这个脚本使用系统默认的 Python 3.10 运行与DP环境冲突
  # ROS 2 环境：通常依赖系统自带的 Python (如 3.10) 和大量的 ROS 系统库。
  # Diffusion Policy (AI) 环境：通常需要特定的 Conda 环境，指定版本的 Python (如 3.8)、PyTorch、CUDA 等。
    # ros_agent.py 运行在 ROS 原生环境中，只负责收发 ROS 消息。
    # inference_pose.py 运行在 Conda AI(conda:robodiff) 环境中，只负责推理。
    # 两者通过 ZMQ 进行跨进程通信，完美避开了环境冲突。

### ros_agent.py负责提前准备好图像和相关动作,等inference_pose.py需要就同一时刻打包发送给模型，并将模型预测的动作发送给机器人。
### 启动命令：source /opt/ros/humble/setup.bash && python3 ros_agent.py

## 环境：系统默认 (Python 3.10)
## 作用：连接硬件，收发消息。
### 流程：接收机器人的图像和位姿 -> 发送给 AI 模型 -> 接收 AI 模型预测的位姿 -> 发送给机器人

# 必须订阅当前的相机、位姿和关节话题。
# 当前状态的话题名称和发送动作的目标话题名称不能相同。
### 因此，自定义的二自由度颈部关节需要两个独立的话题（一个用于读取状态，一个用于发送指令）。

#仅收发消息，数据纬度（接口）一致时，任何模型推理节点都可以使用。

import rclpy
from rclpy.node import Node

# ==============================================================================
# 消息类型导入
# ==============================================================================
# 图像消息 (根据您的设置选择 Raw 或 Compressed)
# 这里我们使用下方配置的原始 Image
# from sensor_msgs.msg import Image 
from sensor_msgs.msg import CompressedImage  #压缩compressed

# 位姿消息 (用于机械臂末端执行器)
from geometry_msgs.msg import PoseStamped

# 🔥 新增：关节状态消息 (用于读取当前头部角度)
from sensor_msgs.msg import JointState

# 🔥 新增：浮点数组消息 (用于发送头部控制指令)
# 这种通用数组类型适合发送关节角度向量 [yaw, pitch]
from std_msgs.msg import Float64MultiArray

import zmq        # ZeroMQ 库，用于快速进程间通信
import numpy as np
import time
import pickle     # 用于序列化/反序列化 Python 对象 (如 numpy 数组)

# ==============================================================================
# 配置区域 (CONFIG)
# ==============================================================================
# 1. 输入话题 (订阅 / Subscribe)
TOPIC_IMG = '/zed/zed_node/rgb/color/rect/image/compressed'    # 相机图像话题
TOPIC_POSE = '/motion_control/pose_ee_arm_left'     # 机械臂末端位姿反馈
TOPIC_HEAD = '/head/joint_states'                   # 🔥 新增：头部关节反馈话题

# 2. 输出话题 (发布 / Publish)
TOPIC_ACTION = '/motion_target/target_pose_arm_left' # 机械臂目标位姿指令
TOPIC_HEAD_CMD = '/head/cmd_pos'                     # 🔥 新增：头部目标位置指令

# 3. ZMQ 配置
ZMQ_PORT = 6666 # 通信端口 (必须与推理客户端脚本一致)

# 4. 🔥 关键：头部关节名称配置
# 这些名称必须与数据采集时 JointState 消息中 'name' 字段里的名称完全一致。
# 脚本会使用这些名称来查找对应的角度值。
HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch'] #用于订阅的，发布直接发两个数值，没有关节名称
# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # --- 1. ZMQ 服务端初始化 ---
        # 创建 ZMQ 上下文
        self.zmq_context = zmq.Context()
        # 创建 REP (Reply) 套接字，作为服务端
        self.socket = self.zmq_context.socket(zmq.REP)
        # 绑定到指定端口的所有接口
        self.socket.bind(f"tcp://*:{ZMQ_PORT}")
        
        # 缓冲区：存储最新接收到的 ROS 消息
        self.latest_img_msg = None
        self.latest_pose_msg = None
        self.latest_head_msg = None # 🔥 新增：存储 2D 头部状态 [yaw, pitch]
        
        # --- 2. ROS 订阅者 (Subscribers) ---
        
        # A. 图像订阅
        # 使用导入的 Image 类型。ROS 会在缓冲区保留最新的 10 条消息。
        # self.create_subscription(Image, TOPIC_IMG, self.img_cb, 10)
        self.create_subscription(CompressedImage, TOPIC_IMG, self.img_cb, 10)
        
        # B. 机械臂位姿订阅
        self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)

        # C. 🔥 新增：头部关节订阅
        self.create_subscription(JointState, TOPIC_HEAD, self.head_cb, 10)
        
        # --- 3. ROS 发布者 (Publishers) ---
        # A. 机械臂指令发布者
        self.arm_pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10) 
        
        # B. 🔥 新增：头部指令发布者
        self.head_pub = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10)
        
        # --- 4. ZMQ 轮询定时器 ---
        # 创建一个高频定时器 (100Hz) 来检查 AI 模型客户端发来的请求。
        # 0.01s = 100Hz。这确保了低延迟响应。
        self.timer = self.create_timer(0.01, self.zmq_loop)
        
        self.get_logger().info(f"🌉 ROS 2 Bridge 已在端口 {ZMQ_PORT} 启动! 等待 DP 客户端连接...")

    def img_cb(self, msg):
        """图像回调：存储最新的图像数据字节流"""
        # 存储原始字节数据。如果是 CompressedImage，逻辑也是一样的 (msg.data)。
        self.latest_img_msg = msg.data 

    def pose_cb(self, msg):
        """位姿回调：提取并存储最新的机械臂位姿数据"""
        p = msg.pose.position
        o = msg.pose.orientation
        # 提取 [x, y, z, qx, qy, qz, qw] 7维向量，存为 numpy 数组
        self.latest_pose_msg = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)

    def head_cb(self, msg):
        """🔥 新增：头部回调，提取 2D [yaw, pitch]"""
        # msg.name 是关节名称列表，msg.position 是角度列表。
        # 我们需要找到配置好的关节名称对应的角度。
        current_joints = []
        try:
            for target_name in HEAD_JOINT_NAMES:
                if target_name in msg.name:
                    idx = msg.name.index(target_name)
                    val = msg.position[idx]
                    current_joints.append(val)
                else:
                    # 如果任何一个需要的关节缺失，则此消息对我们无效。返回。
                    return 
            
            # 只有当找到了所有需要的关节时才更新
            if len(current_joints) == len(HEAD_JOINT_NAMES):
                self.latest_head_msg = np.array(current_joints, dtype=np.float32)
                
        except Exception as e:
            # 记录错误，并使用 throttle 防止刷屏
            self.get_logger().warn(f"头部数据解析错误: {e}", throttle_duration_sec=5)

    def zmq_loop(self):
        """
        ZMQ 主循环：处理 DP 客户端请求 (GET_OBS / ACTION)
        使用非阻塞接收，避免冻结 ROS 节点。
        """
        try:
            # 尝试非阻塞接收
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                return # 没有收到请求，立即返回

            # === 处理请求 (REQ-REP 模式) ===
            
            # 情况 1: 模型请求数据 (GET_OBS)
            if message == b"GET_OBS":
                # 检查所有必须的数据流是否已就绪
                if self.latest_img_msg is None:
                    self.get_logger().warn("等待图像数据...", throttle_duration_sec=5)
                    self.socket.send_pyobj(None) # 数据未就绪，发送 None
                elif self.latest_pose_msg is None:
                    self.get_logger().warn("等待机械臂位姿数据...", throttle_duration_sec=5)
                    self.socket.send_pyobj(None)
                elif self.latest_head_msg is None: # 🔥 检查头部数据
                    self.get_logger().warn(f"等待头部数据 ({HEAD_JOINT_NAMES})...", throttle_duration_sec=5)
                    self.socket.send_pyobj(None)
                else:
                    # 🔥 关键步骤：合并状态向量
                    # Arm(7) + Head(2) = State(9)
                    # 顺序必须与训练数据一致：[arm_pos, arm_rot, head]
                    combined_state = np.concatenate([self.latest_pose_msg, self.latest_head_msg], axis=0)
                    
                    # 打包图像字节和 9维位姿向量
                    data = {
                        'img': self.latest_img_msg,
                        'pose': combined_state 
                    }
                    self.socket.send_pyobj(data) # 发送 Python 对象
            
            # 情况 2: 模型发送动作 (ACTION)
            elif message.startswith(b"ACTION"):
                try:
                    # 反序列化动作数据 (action 是一个 numpy 数组)
                    # message[6:] 跳过 "ACTION" 前缀字节
                    action = pickle.loads(message[6:]) 
                    self.publish_action(action)
                    self.socket.send(b"OK") # 发送确认
                except Exception as e:
                    self.get_logger().error(f"动作解码错误: {e}")
                    self.socket.send(b"ERR") # 发送错误

        except Exception as e:
            self.get_logger().error(f"ZMQ 循环错误: {e}")

    def publish_action(self, action):
        """
        将模型预测的动作 (numpy 数组) 封装成 ROS 消息并发布。
        
        预期的 action 是一个 9 维向量：
        action[0:7] -> 机械臂 (7维: xyz + quat)
        action[7:9] -> 头部 (2维: yaw, pitch)
        """
        # 1. 安全检查：确保维度足够
        if len(action) < 7:
            self.get_logger().error(f"动作维度太小: {len(action)}")
            return

        # ---------------------------------------------------
        # A. 发布机械臂指令 (前 7 维)
        # ---------------------------------------------------
        arm_msg = PoseStamped()
        arm_msg.header.stamp = self.get_clock().now().to_msg()
        arm_msg.header.frame_id = "base_link" # 确保坐标系一致
        
        # 填充 XYZ 位置
        arm_msg.pose.position.x = float(action[0])
        arm_msg.pose.position.y = float(action[1])
        arm_msg.pose.position.z = float(action[2])
        # 填充 Quaternion 方向
        arm_msg.pose.orientation.x = float(action[3])
        arm_msg.pose.orientation.y = float(action[4])
        arm_msg.pose.orientation.z = float(action[5])
        arm_msg.pose.orientation.w = float(action[6])
        
        self.arm_pub.publish(arm_msg)

        # ---------------------------------------------------
        # B. 发布头部指令 (后 2 维) - 🔥 新增
        # ---------------------------------------------------
        if len(action) >= 9:
            # 提取头部动作 (假设是弧度)
            head_yaw   = float(action[7])
            head_pitch = float(action[8])
            
            # 构造消息
            head_msg = Float64MultiArray()
            # 按 [yaw, pitch] 顺序打包
            head_msg.data = [head_yaw, head_pitch]
            
            self.head_pub.publish(head_msg)
            
            # 调试日志 (每2秒打印一次，避免刷屏)
            # self.get_logger().info(f"头部指令: Yaw={head_yaw:.2f}, Pitch={head_pitch:.2f}", throttle_duration_sec=2)

def main():
    """ROS 2 节点入口点"""
    rclpy.init()
    node = BridgeNode()
    try:
        # 保持节点运行
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()














# ###这个脚本用 系统 Python 3.10 运行，负责把图片发给模型，并把动作发给机器人。
# ###source /opt/ros/humble/setup.bash && python3 ros_agent.py


# ##环境：系统默认 (Python 3.10)
# ##命令：source /opt/ros/humble/setup.bash && python3 ros_agent.py
# ##作用：负责连接硬件，收发消息。
# ###接受机器人发送的图像和位姿，发送给ai模型，然后收到ai模型发出的位姿，把该位姿发送给机器人

# #必须订阅到当前相机，位姿，关节话题信息，然后下一刻用于发送的位姿，关节话题名称不能相同。
# ###所以自己设计的颈部二关节需要两个话题


# import rclpy
# from rclpy.node import Node



# ##==============================================================================
# ##==============================================================================
# # # 🔥 修改：从 Image 改为 CompressedImage
# # from sensor_msgs.msg import CompressedImage, JointState
# # 🔥 修改：从 CompressedImage 改为 Image
# ##==============================================================================
# ##==============================================================================



# from sensor_msgs.msg import Image

# from geometry_msgs.msg import PoseStamped

# # 🔥 新增：关节状态消息 (用于读取头部数据)
# from sensor_msgs.msg import JointState

# # 🔥 新增：浮点数组消息 (用于发送头部控制指令)
# from std_msgs.msg import Float64MultiArray

# import zmq        # ZeroMQ 库
# import numpy as np
# import time
# import pickle     # 用于序列化 Python 对象和 numpy 数组

# # ==============================================================================
# # 配置区域 (CONFIG)
# # ==============================================================================
# # 订阅的输入话题
# TOPIC_IMG = '/zed/zed_node/rgb/color/rect/image' # 图像话题
# TOPIC_POSE = '/motion_control/pose_ee_arm_left' # 末端位姿反馈话题
# TOPIC_HEAD = '/head/joint_states'                   # 🔥 新增：头部关节话题

# # 发布的输出话题
# TOPIC_ACTION = '/motion_target/target_pose_arm_left' # 目标位姿指令话题
# TOPIC_HEAD_CMD = '/head/cmd_pos'                      # 🔥 新增：头部控制指令

# # 3. ZMQ 配置
# ZMQ_PORT = 6666 # ZMQ 通信端口 (必须与推理客户端一致)

# # 4. 🔥 关键（订阅时）：头部关节名称配置 (必须与录制数据时的名字完全一致!)
# # 脚本会去 JointState.name 列表里找这两个名字
# HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']
# # ==============================================================================

# class BridgeNode(Node):
#     def __init__(self):
#         super().__init__('bridge_node')
        
#         # --- 1. ZMQ Server 初始化 ---
#         # 创建 ZMQ 上下文 (已修复命名冲突)
#         self.zmq_context = zmq.Context()
#         # 创建 REP (Reply) 套接字，作为服务器端
#         self.socket = self.zmq_context.socket(zmq.REP)
#         self.socket.bind(f"tcp://*:{ZMQ_PORT}")
        
#         # 缓冲区：存储最新的 ROS 消息
#         self.latest_img_msg = None
#         self.latest_pose_msg = None
#         self.latest_head_msg = None # 🔥 新增：2维 [yaw, pitch]

#         # --- 2. ROS 订阅者 (Subscribers) ---

# ##==============================================================================
# ##==============================================================================
#         # 🔥 修改：订阅类型改为 CompressedImage (Compressed)
#         # self.create_subscription(CompressedImage, TOPIC_IMG, self.img_cb, 10)

#         # 🔥 修改：订阅类型改为 Image (Raw)  #ROS 会在内存里为你保留最新的 10 条消息
#         self.create_subscription(Image, TOPIC_IMG, self.img_cb, 10)
# ##==============================================================================
# ##==============================================================================


#         # 订阅当前位姿 (PoseStamped)  #ROS 会在内存里为你保留最新的 10 条消息
#         self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)

#         # C. 🔥 新增：头部关节订阅
#         self.create_subscription(JointState, TOPIC_HEAD, self.head_cb, 10)
        
#         # --- 3. ROS 发布者 (Publisher) ---
#         # a.发布目标位姿指令
#         self.pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10)

#         # B. 🔥 新增：头部控制发布者
#         self.head_pub = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10)
        
#         # --- 4. ZMQ 轮询定时器 ---
#         # 创建一个高频定时器 (100Hz)，用于检查是否有模型客户端发来的请求
#         # 0.01s = 100Hz，通常足够应付 30Hz 的请求。
#         # 如果你把inference_node.py里的 CONTROL_RATE 加到了 50Hz+，这里最好改成 0.005 (200Hz)
#         self.timer = self.create_timer(0.01, self.zmq_loop)
        
#         self.get_logger().info(f"🌉 ROS 2 Bridge Started on port {ZMQ_PORT}! Waiting for DP Client...")

#     def img_cb(self, msg):
#         """图像回调函数：存储最新的图像数据字节流"""
#         # 存储原始 bytes 数据 (CompressedImage.data)
#         # Raw Image 的数据也是 bytes，可以直接转发，订阅RAW时此处不需要修改
#         self.latest_img_msg = msg.data 

#     def pose_cb(self, msg):
#         """位姿回调函数：提取并存储最新的 Pose 数据"""
#         p = msg.pose.position
#         o = msg.pose.orientation
#         # 提取 [x, y, z, qx, qy, qz, qw] 7维数据，存为 numpy array
#         self.latest_pose_msg = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)

#     def head_cb(self, msg):
#         """头部回调，提取 2维 [yaw, pitch]"""
#         current_joints = []
#         try:
#             for target_name in HEAD_JOINT_NAMES:
#                 if target_name in msg.name:
#                     idx = msg.name.index(target_name)
#                     val = msg.position[idx]
#                     current_joints.append(val)
#                 else:
#                     return # 数据不全，跳过
            
#             if len(current_joints) == len(HEAD_JOINT_NAMES):
#                 self.latest_head_msg = np.array(current_joints, dtype=np.float32)
                
#         except Exception as e:
#             self.get_logger().warn(f"Head parsing error: {e}", throttle_duration_sec=5)

#     def zmq_loop(self):
#         """
#         ZMQ 主循环：检查 DP 客户端的请求 (GET/ACTION)
#         """
#         #ROS 2 的 get_logger() 自带防刷屏参数 throttle_duration_sec=x.0的意思：每 2 秒只打印一次，期间的重复信息会被丢弃。
#         try:
#             # 尝试非阻塞接收请求 (确保不卡死 ROS 主线程)
#             try:
#                 message = self.socket.recv(flags=zmq.NOBLOCK)
#             except zmq.Again:
#                 return # 没有请求，立即返回

#             # === 处理请求 (REQ-REP 模式) ===
            
#             # case 1: 模型请求数据 (GET_OBS)
#             if message == b"GET_OBS":
#                 if self.latest_img_msg is None:
#                     # 调试用：如果没有收到图像，打印警告 (频率限制防刷屏)
#                     self.get_logger().warn("等待图像数据...", throttle_duration_sec=5)
#                     # 数据未就绪，发送 None
#                     self.socket.send_pyobj(None) 
#                 elif self.latest_pose_msg is None:
#                     self.get_logger().warn("等待位姿数据...", throttle_duration_sec=5)
#                     self.socket.send_pyobj(None)
#                 elif self.latest_head_msg is None: # 🔥 检查头部数据
#                     self.get_logger().warn(f"等待头部数据 ({HEAD_JOINT_NAMES})...", throttle_duration_sec=5)
#                     self.socket.send_pyobj(None)
                        
#                 else:
#                     # 🔥 关键步骤：合并状态向量
#                     # Arm(7) + Head(2) = State(9)
#                     # 必须与训练数据的顺序 [arm_pos, arm_rot, head] 一致
#                     combined_state = np.concatenate([self.latest_pose_msg, self.latest_head_msg], axis=0)
                    
#                     data = {
#                         'img': self.latest_img_msg,
#                         'pose': combined_state # 这里发过去的是 9维向量
#                     }
#                     self.socket.send_pyobj(data) # send_pyobj 用于发送 Python 对象
            
#             # case 2: 模型发送动作 (ACTION)
#             elif message.startswith(b"ACTION"):
#                 try:
#                     # 使用 pickle 反序列化动作数据 (action 是一个 7维 numpy array)
#                     action = pickle.loads(message[6:]) 
#                     self.publish_action(action)
#                     self.socket.send(b"OK") # 回复确认
#                 except Exception as e:
#                     self.get_logger().error(f"Action Decode Error: {e}")
#                     self.socket.send(b"ERR") # 发送错误信息

#         except Exception as e:
#             self.get_logger().error(f"ZMQ Loop Error: {e}")

#     def publish_action(self, action):
#         """
#         将模型预测的动作 (numpy array) 封装为 PoseStamped 消息并发布
#         """
#         """
#         发布动作。
#         期望 action 是 9 维向量：
#         action[0:7] -> 手臂 (7维: xyz + quat)
#         action[7:9] -> 头部 (2维: yaw, pitch)
#         """
#         # 1. 检查维度是否足够
#         if len(action) < 7:
#             self.get_logger().error(f"Action dim too small: {len(action)}")
#             return

#         # ---------------------------------------------------
#         # A. 发布机械臂指令 (前7维)
#         # ---------------------------------------------------
#         arm_msg = PoseStamped()
#         arm_msg.header.stamp = self.get_clock().now().to_msg()
#         arm_msg.header.frame_id = "base_link"
        
#         arm_msg.pose.position.x = float(action[0])
#         arm_msg.pose.position.y = float(action[1])
#         arm_msg.pose.position.z = float(action[2])
#         arm_msg.pose.orientation.x = float(action[3])
#         arm_msg.pose.orientation.y = float(action[4])
#         arm_msg.pose.orientation.z = float(action[5])
#         arm_msg.pose.orientation.w = float(action[6])
        
#         self.arm_pub.publish(arm_msg)

#         # ---------------------------------------------------
#         # B. 发布头部指令 (后2维) - 🔥 新增逻辑
#         # ---------------------------------------------------
#         if len(action) >= 9:
#             # 提取头部动作 (假设是弧度)
#             head_yaw   = float(action[7])
#             head_pitch = float(action[8])
            
#             # 构造消息
#             head_msg = Float64MultiArray()
#             # 按照 [yaw, pitch] 的顺序打包
#             head_msg.data = [head_yaw, head_pitch]
            
#             self.head_pub.publish(head_msg)
            
#             # 调试日志 (防止刷屏，每2秒打印一次)
#             # self.get_logger().info(f"Head Cmd: Yaw={head_yaw:.2f}, Pitch={head_pitch:.2f}", throttle_duration_sec=2)

# def main():
#     """ROS 2 节点主入口"""
#     rclpy.init()
#     node = BridgeNode()
#     try:
#         # 保持节点运行
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         node.destroy_node()
#         rclpy.shutdown()

# if __name__ == '__main__':
#     main()