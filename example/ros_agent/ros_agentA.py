#十维
#4路输入 (一维头部图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)
import rclpy
from rclpy.node import Node

# ==============================================================================
# 消息类型导入
# ==============================================================================
# 图像消息
from sensor_msgs.msg import CompressedImage

# 位姿消息 (用于机械臂末端执行器)
from geometry_msgs.msg import PoseStamped

# 关节状态消息 (用于头部反馈 + 🔥夹爪反馈/指令)
from sensor_msgs.msg import JointState

# 浮点数组消息 (用于头部指令)
from std_msgs.msg import Float64MultiArray

import zmq        # ZeroMQ 库
import numpy as np
import time
import pickle     # 序列化工具

# ==============================================================================
# 配置区域 (CONFIG)
# ==============================================================================
# 1. 输入话题 (订阅 / Subscribe - 👂 Ears)
TOPIC_IMG        = '/zed/zed_node/rgb/color/rect/image/compressed'
TOPIC_POSE       = '/motion_control/pose_ee_arm_left'
TOPIC_HEAD_FB    = '/head/joint_states'             # 头部反馈
TOPIC_GRIPPER_FB = '/hdas/feedback_gripper_left'    # 🔥 新增：夹爪反馈 (来自驱动)

# 2. 输出话题 (发布 / Publish - 👄 Mouth)
TOPIC_ACTION      = '/motion_target/target_pose_arm_left'
TOPIC_HEAD_CMD    = '/head/cmd_pos'
TOPIC_GRIPPER_CMD = '/motion_target/target_position_gripper_left' # 🔥 新增：夹爪指令

# 3. ZMQ 配置
ZMQ_PORT = 6666

# 4. 关节名称配置
HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']
# ⚠️ 注意：这是反馈话题里夹爪的名字，务必确认 topic echo 的结果
GRIPPER_JOINT_NAME_FB = 'gripper_left_joint' # 反馈话题里的名字 (通常来自驱动)
# ⚠️ 注意：这是控制话题里夹爪的名字，必须与机器人定义一致
GRIPPER_JOINT_NAME_CMD = 'R1PRO_left_gripper_joint' # 控制指令里的名字

# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # --- 1. ZMQ 服务端初始化 ---
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind(f"tcp://*:{ZMQ_PORT}")
        
        # 缓冲区：存储最新接收到的 ROS 消息
        self.latest_img_msg = None
        self.latest_pose_msg = None  # 7维
        self.latest_head_msg = None  # 2维
        self.latest_gripper_msg = None # 🔥 1维 (标量)
        
        # --- 2. ROS 订阅者 (Subscribers) ---
        
        # A. 图像
        self.create_subscription(CompressedImage, TOPIC_IMG, self.img_cb, 10)
        
        # B. 机械臂位姿
        self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)

        # C. 头部关节
        self.create_subscription(JointState, TOPIC_HEAD_FB, self.head_cb, 10)

        # D. 🔥 新增：夹爪反馈
        self.create_subscription(JointState, TOPIC_GRIPPER_FB, self.gripper_cb, 10)
        
        # --- 3. ROS 发布者 (Publishers) ---
        
        # A. 机械臂指令
        self.arm_pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10) 
        
        # B. 头部指令
        self.head_pub = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10)

        # C. 🔥 新增：夹爪指令
        self.gripper_pub = self.create_publisher(JointState, TOPIC_GRIPPER_CMD, 10)
        
        # --- 4. 定时器 ---
        self.timer = self.create_timer(0.01, self.zmq_loop) # 100Hz
        
        self.get_logger().info(f"🌉 Bridge Node 启动 (10自由度全功能版)...")

    # ==================================================================
    #    👂 回调函数 (接收数据)
    # ==================================================================
    def img_cb(self, msg):
        self.latest_img_msg = msg.data 

    def pose_cb(self, msg):
        p = msg.pose.position
        o = msg.pose.orientation
        self.latest_pose_msg = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)

    def head_cb(self, msg):
        # 提取头部 2D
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
        """🔥 新增：处理夹爪反馈"""
        # 在 JointState 中查找夹爪名称
        # 如果驱动比较简单，可能 position 只有一个值，直接取 msg.position[0] 也可以
        try:
            val = 0.0
            # 方式 1: 按名字找 (更稳妥)
            if GRIPPER_JOINT_NAME_FB in msg.name:
                idx = msg.name.index(GRIPPER_JOINT_NAME_FB)
                val = msg.position[idx]
            # 方式 2: 盲取 (如果你确定这个话题只发夹爪)
            elif len(msg.position) > 0:
                val = msg.position[0]
            
            # 存为 1维数组 (方便后续拼接)
            self.latest_gripper_msg = np.array([val], dtype=np.float32)
            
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
                # 检查 4 路数据是否齐全
                if (self.latest_img_msg is None or 
                    self.latest_pose_msg is None or 
                    self.latest_head_msg is None or 
                    self.latest_gripper_msg is None): # 🔥 检查夹爪
                    
                    self.get_logger().warn("等待完整数据流 (Img/Arm/Head/Gripper)...", throttle_duration_sec=2)
                    self.socket.send_pyobj(None)
                else:
                    # 🔥 核心拼接：7 (臂) + 2 (头) + 1 (爪) = 10维向量
                    combined_state = np.concatenate([
                        self.latest_pose_msg, 
                        self.latest_head_msg,
                        self.latest_gripper_msg
                    ], axis=0)
                    
                    data = {'img': self.latest_img_msg, 'pose': combined_state}
                    self.socket.send_pyobj(data)
            
            # --- 执行动作 (ACTION) ---
            elif message.startswith(b"ACTION"):
                try:
                    action = pickle.loads(message[6:]) 
                    self.publish_action(action)
                    self.socket.send(b"OK")
                except:
                    self.socket.send(b"ERR")

        except Exception as e:
            self.get_logger().error(f"ZMQ Error: {e}")

    # ==================================================================
    #    👄 动作分发 (发布指令)
    # ==================================================================
    def publish_action(self, action):
        """
        action: 10维向量 [x, y, z, qx, qy, qz, qw, yaw, pitch, gripper]
        """
        if len(action) < 10:
            self.get_logger().warn(f"动作维度不足: {len(action)} (需要10)", throttle_duration_sec=1)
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

        # --- 3. 处理夹爪 (第10维) ---
        # 模型输出范围：0.0 (闭) ~ 1.0 (开)
        model_val = float(action[9])
        
        # 🔥 步骤 A: 安全截断 (Clamping)
        # 这一步至关重要！模型可能会偶尔输出 -0.05 或 1.1，必须修剪掉。
        # 0.0 代表完全闭合，1.0 代表完全张开
        safe_val = max(0.0, min(1.0, model_val))
        
        # 🔥 步骤 B: 还原量纲 (Denormalization)
        # 将 0.0~1.0 还原回驱动需要的 0~100
        robot_cmd = safe_val * 100.0
        
        # 构造消息
        grip_msg = JointState()
        grip_msg.header.stamp = self.get_clock().now().to_msg()
        # 名字必须写对，虽然有些驱动不查，但写对是好习惯
        grip_msg.name = ["R1PRO_left_gripper_joint"] 
        grip_msg.position = [robot_cmd]
        
        self.gripper_pub.publish(grip_msg)
        
        # (可选) 调试打印：查看发给机器人的真实数值
        print(f"夹爪指令: {robot_cmd:.1f}")
        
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













