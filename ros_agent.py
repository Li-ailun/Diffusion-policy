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

#十维 + 第二个相机
#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)

import rclpy
from rclpy.node import Node

# ==============================================================================
# 消息类型导入
# ==============================================================================
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import zmq        
import numpy as np
import time
import pickle     

# ==============================================================================
# 配置区域 (CONFIG)
# ==============================================================================
# 1. 输入话题 (订阅 / Subscribe - 👂 Ears)
# 🔥 修改：主相机
TOPIC_IMG_MAIN   = '/zed/zed_node/rgb/color/rect/image/compressed'
# 🔥🔥🔥 新增：副相机话题
TOPIC_IMG_SEC    = '/camera/camera/color/image_rect_raw/compressed'

TOPIC_POSE       = '/motion_control/pose_ee_arm_left'
TOPIC_HEAD_FB    = '/head/joint_states'             
TOPIC_GRIPPER_FB = '/hdas/feedback_gripper_left'    

# 2. 输出话题 (发布 / Publish - 👄 Mouth)
TOPIC_ACTION      = '/motion_target/target_pose_arm_left'
TOPIC_HEAD_CMD    = '/head/cmd_pos'
TOPIC_GRIPPER_CMD = '/motion_target/target_position_gripper_left' 

# 4. 关节名称配置
HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']
GRIPPER_JOINT_NAME_FB = 'gripper_left_joint' 
GRIPPER_JOINT_NAME_CMD = 'R1PRO_left_gripper_joint' 

# Alpha = 1.0: 完全不插值。新指令一来，机器人立马跳过去（就是你现在的样子）。
# Alpha = 0.1: 非常平滑，有点“肉”。机器人会像在水里运动一样，慢悠悠地跟上目标。
# Alpha = 0.2 ~ 0.3: 推荐值。对于 10Hz -> 100Hz 的转换，这个区间通常能在“平滑”和“跟手”之间找到平衡。

# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # --- 1. ZMQ 服务端初始化 ---
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind("ipc:///tmp/ros_dp_socket")
        
        # 缓冲区：存储最新接收到的 ROS 消息
        self.latest_img_main_msg = None # 主图
        self.latest_img_sec_msg = None  # 🔥 副图
        
        self.latest_pose_msg = None  # 7维
        self.latest_head_msg = None  # 2维
        self.latest_gripper_msg = None # 1维

        # 🔥🔥🔥 [新增] 插值专用变量
        self.target_action = None  # 远期目标 (从 DP 模型收到的)
        self.current_action = None # 当前指令 (发送给机器人的)
        self.alpha = 0.2           # 平滑系数 (0.1~0.3 越小越平滑，但也越有延迟)
        
        # --- 2. ROS 订阅者 (Subscribers) ---
        
        # A. 🔥 主相机
        self.create_subscription(CompressedImage, TOPIC_IMG_MAIN, self.img_main_cb, 10)

        # A2. 🔥🔥🔥 副相机 (新增)
        self.create_subscription(CompressedImage, TOPIC_IMG_SEC, self.img_sec_cb, 10)
        
        # B. 机械臂位姿
        self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)

        # C. 头部关节
        self.create_subscription(JointState, TOPIC_HEAD_FB, self.head_cb, 10)

        # D. 夹爪反馈
        self.create_subscription(JointState, TOPIC_GRIPPER_FB, self.gripper_cb, 10)
        
        # --- 3. ROS 发布者 (Publishers) ---
        self.arm_pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10) 
        self.head_pub = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10)
        self.gripper_pub = self.create_publisher(JointState, TOPIC_GRIPPER_CMD, 10)
        
        # --- 4. 定时器 ---
        self.timer = self.create_timer(0.01, self.zmq_loop) # 100Hz
        
        self.get_logger().info(f"🌉 Bridge Node 启动 (双目视觉 + 10自由度)...")

    # ==================================================================
    #    👂 回调函数 (接收数据)
    # ==================================================================
    def img_main_cb(self, msg):
        self.latest_img_main_msg = msg.data 

    def img_sec_cb(self, msg):
        """🔥 新增：副相机回调"""
        self.latest_img_sec_msg = msg.data

    def pose_cb(self, msg):
        p = msg.pose.position
        o = msg.pose.orientation
        self.latest_pose_msg = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)

    def head_cb(self, msg):
        current_joints = []
        try:
            for target_name in HEAD_JOINT_NAMES:
                if target_name in msg.name:
                    idx = msg.name.index(target_name)
                    current_joints.append(msg.position[idx])
            
            if len(current_joints) == 2:
                self.latest_head_msg = np.array(current_joints, dtype=np.float32)
        except:
            pass

    def gripper_cb(self, msg):
        try:
            val = 0.0
            if GRIPPER_JOINT_NAME_FB in msg.name:
                idx = msg.name.index(GRIPPER_JOINT_NAME_FB)
                val = msg.position[idx]
            elif len(msg.position) > 0:
                val = msg.position[0]
            
            # 归一化 (0-100 -> 0-1) 用于发给模型
            # 注意：这里我们只负责转发，具体的归一化如果模型需要，通常在 ZMQ 对面做
            # 但为了保持逻辑统一，如果录制时做了 /100，这里发给模型最好也 /100
            # 不过 inference_node.py 里并没有反归一化观测值的逻辑，
            # 所以这里传原始值，让 inference_node 决定怎么处理？
            # ❌ 不，通常 Bridge 负责透传。
            # 这里我们把原始值转成 numpy 数组发过去，inference 里的 get_observation 拿到的是 raw pose。
            # 因为我们在 convert_mcap 里做了 /100，所以模型训练的是 0-1。
            # 这里的反馈是 0-100。
            # 为了让模型“看到”它熟悉的 0-1，这里最好做归一化！
            norm_val = float(val) / 100.0
            self.latest_gripper_msg = np.array([norm_val], dtype=np.float32)
            
        except Exception as e:
            self.get_logger().warn(f"夹爪数据异常: {e}", throttle_duration_sec=5)

    # ==================================================================
    #    🧠 ZMQ 主循环 (处理请求)
    # ==================================================================
    def zmq_loop(self):
        try:
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                return 

            # --- 请求数据 (GET_OBS) ---
            if message == b"GET_OBS":
                # 🔥 检查 5 路数据是否齐全 (主图, 副图, 臂, 头, 爪)
                if (self.latest_img_main_msg is None or 
                    self.latest_img_sec_msg is None or  # 🔥 检查副图
                    self.latest_pose_msg is None or 
                    self.latest_head_msg is None or 
                    self.latest_gripper_msg is None):
                    
                    self.get_logger().warn("等待完整数据流 (Cam1/Cam2/Arm/Head/Gripper)...", throttle_duration_sec=2)
                    self.socket.send_pyobj(None)
                else:
                    # 拼接 10维向量
                    combined_state = np.concatenate([
                        self.latest_pose_msg, 
                        self.latest_head_msg,
                        self.latest_gripper_msg
                    ], axis=0)
                    
                    # 🔥 打包双图数据
                    data = {
                        'img': self.latest_img_main_msg, 
                        'img_second': self.latest_img_sec_msg, # 🔥 新增 key
                        'pose': combined_state
                    }
                    self.socket.send_pyobj(data)
            
           # [处理 ACTION 请求] -> 🔥 这里只更新目标，不直接发布！
            elif message.startswith(b"ACTION"):
                try:
                    new_action = pickle.loads(message[6:])
                    
                    # 更新目标
                    self.target_action = new_action
                    
                    # 如果是第一次收到指令，直接对齐，防止机器人猛跳
                    if self.current_action is None:
                        self.current_action = new_action
                        
                    self.socket.send(b"OK")
                except:
                    self.socket.send(b"ERR")
                    
        except zmq.Again:
            # 没有收到 ZMQ 消息时，什么都不做，继续往下执行插值逻辑
            pass
        except Exception as e:
            self.get_logger().error(f"ZMQ Error: {e}")

        # --- 2. 🔥 动作平滑插值 & 发布 (每一帧都运行) ---
        if self.target_action is not None and self.current_action is not None:
            # 计算差值：(目标 - 当前)
            diff = self.target_action - self.current_action
            
            # 核心公式：当前 = 当前 + 差值 * 平滑系数
            # 这就是“切碎”的过程。比如 alpha=0.1，每次只走差距的 10%。
            self.current_action = self.current_action + diff * self.alpha
            
            # 🔥 特殊处理：四元数 (3,4,5,6位) 需要归一化！
            # 否则插值后模长不为1，机器人会报错或姿态乱飘
            quat = self.current_action[3:7]
            norm = np.linalg.norm(quat)
            if norm > 1e-6:
                self.current_action[3:7] = quat / norm

            # 发布平滑后的指令
            self.publish_action(self.current_action)
    # ==================================================================
    #    👄 动作分发 (发布指令)
    # ==================================================================
    def publish_action(self, action):
        """
        action: 10维向量
        """
        if len(action) < 10:
            return

        # 1. 机械臂 (前7维)
        arm_msg = PoseStamped()
        arm_msg.header.stamp = self.get_clock().now().to_msg()
        arm_msg.header.frame_id = "base_link"
        arm_msg.pose.position.x = float(action[0])
        arm_msg.pose.position.y = float(action[1])
        arm_msg.pose.position.z = float(action[2])
        arm_msg.pose.orientation.x = float(action[3])
        arm_msg.pose.orientation.y = float(action[4])
        arm_msg.pose.orientation.z = float(action[5])
        arm_msg.pose.orientation.w = float(action[6])
        self.arm_pub.publish(arm_msg)

        # 2. 头部 (中间2维)
        head_msg = Float64MultiArray()
        head_msg.data = [float(action[7]), float(action[8])]
        self.head_pub.publish(head_msg)

        # 3. 夹爪 (第10维) - 包含 0-100 映射逻辑
        model_val = float(action[9])
        
        # 安全截断 0.0 ~ 1.0
        safe_val = max(0.0, min(1.0, model_val))
        
        # 还原量纲 0 ~ 100
        robot_cmd = safe_val * 100.0
        
        grip_msg = JointState()
        grip_msg.header.stamp = self.get_clock().now().to_msg()
        grip_msg.name = [GRIPPER_JOINT_NAME_CMD] 
        grip_msg.position = [robot_cmd]
        
        self.gripper_pub.publish(grip_msg)

def main():
    rclpy.init()
    node = BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()