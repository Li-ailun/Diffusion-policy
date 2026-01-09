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

# 以上所有话题，都是忽略某个话题后，既不接受也不发送，但是会在zmq补位是吧

#完整18维顺序: [L(7), R(7), H(2), GL(1), GR(1)]
#“动作 (Action)”方向上取消了补全，但在“观测 (Observation)”方向上必须保留补全（占位）来保证[L(7), R(7), H(2), GL(1), GR(1)]顺序始终不变，但是rosagent可以不收发想要忽视的话题。


import rclpy
from rclpy.node import Node

# ==============================================================================
# 1. 库导入
# ==============================================================================
from sensor_msgs.msg import CompressedImage  # 用于接收压缩图像 (RGB/深度)
from geometry_msgs.msg import PoseStamped    # 用于接收/发送机械臂位姿 (XYZ + 四元数)
from sensor_msgs.msg import JointState       # 用于接收/发送夹爪和头部状态
from std_msgs.msg import Float64MultiArray   # 用于发送头部指令
import zmq        # ZeroMQ: 用于与推理脚本进行极低延迟的通信
import numpy as np
import time
import pickle     # 用于序列化/反序列化 Python 对象 (数组)

# ==============================================================================
# ⚙️ 用户配置区域 (USER CONFIG)
# ==============================================================================

# 🔥 [核心配置] 控制模式路由
# 决定了单臂数据流向谁，以及双臂模式的开启
# 'dual'  : 双臂模式 (期待模型输出 16维或18维 数据)
# 'left'  : 单左臂模式 (期待模型输出 8维或10维 数据 -> 发给左侧硬件)
# 'right' : 单右臂模式 (期待模型输出 8维或10维 数据 -> 发给右侧硬件)
CONTROL_MODE = 'left'  

# 2. 硬件功能开关 
# True: 启用该硬件的 ROS 话题订阅/发布
# False: 彻底断开连接 (不订阅也不发布)，节省带宽和资源
ENABLE_IMG_MAIN = True   
ENABLE_IMG_SEC  = False    
# 🔥 [新增] 深度相机开关
ENABLE_DEPTH_MAIN = True
ENABLE_DEPTH_SEC  = False # 如果不需要副摄深度，可设为 False

ENABLE_ARM_LEFT = True   
ENABLE_ARM_RIGHT= False   
ENABLE_HEAD     = False   # <--- 设为 False 时，ROS层彻底忽略头部，但 ZMQ 层仍会补零占位
ENABLE_GRIP_L   = True   
ENABLE_GRIP_R   = False   

# 3. ROS 话题配置 (根据实际机器人修改)
# 输入话题 (Subscribers)
# TOPIC_IMG_MAIN      = '/zed/zed_node/rgb/color/rect/image/compressed'
TOPIC_IMG_MAIN      = '/camera/camera/color/image_rect_raw/compressed'
# TOPIC_IMG_SEC       = '/camera/camera/color/image_rect_raw/compressed'
TOPIC_IMG_SEC       = '/zed/zed_node/rgb/color/rect/image/compressed'

# 🔥 [新增] 深度话题配置
# 注意：通常深度图也建议使用 compressedDepth 格式以节省带宽
# TOPIC_DEPTH_MAIN    = '/zed/zed_node/depth/depth_registered/compressedDepth'
TOPIC_DEPTH_MAIN    = '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth'
# TOPIC_DEPTH_SEC     = '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth'
TOPIC_DEPTH_SEC     = '/zed/zed_node/depth/depth_registered/compressedDepth'

TOPIC_POSE_LEFT     = '/motion_control/pose_ee_arm_left'
TOPIC_POSE_RIGHT    = '/motion_control/pose_ee_arm_right'
TOPIC_HEAD_FB       = '/head/joint_states'             
TOPIC_GRIP_L_FB     = '/hdas/feedback_gripper_left'
TOPIC_GRIP_R_FB     = '/hdas/feedback_gripper_right'

# 输出话题 (Publishers)
TOPIC_ACT_LEFT      = '/motion_target/target_pose_arm_left'
TOPIC_ACT_RIGHT     = '/motion_target/target_pose_arm_right'
TOPIC_HEAD_CMD      = '/head/cmd_pos'
TOPIC_GRIP_L_CMD    = '/motion_target/target_position_gripper_left'
TOPIC_GRIP_R_CMD    = '/motion_target/target_position_gripper_right'

# 关节名称过滤 (用于从 JointState 消息中提取正确的值)
HEAD_JOINT_NAMES    = ['joint_yaw', 'joint_pitch']
GRIP_L_NAME_FB      = 'gripper_left_joint' 
GRIP_L_NAME_CMD     = 'R1PRO_left_gripper_joint' 
GRIP_R_NAME_FB      = 'gripper_right_joint'   
GRIP_R_NAME_CMD     = 'R1PRO_right_gripper_joint' 

# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node_dual')
        
        # --- ZMQ 通信初始化 ---
        # 建立一个 REP (Reply) 服务端，等待 Inference Node (Req) 的请求
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind("ipc:///tmp/ros_dp_socket") # 使用 IPC 进程间通信，速度最快
        
        # --- 数据缓冲区初始化 ---
        # 用于存储最新的传感器数据，如果没有收到数据则为 None
        self.latest_img_main = None 
        self.latest_img_sec  = None  
        
        # 🔥 [新增] 深度数据缓冲区
        self.latest_depth_main = None
        self.latest_depth_sec  = None

        self.latest_pose_l   = None
        self.latest_pose_r   = None
        self.latest_head     = None
        self.latest_grip_l   = None 
        self.latest_grip_r   = None
        
        # --- 动作插值变量 ---
        # 用于平滑模型的输出，避免机器人动作抖动
        self.target_action = None   # 模型输出的最新目标
        self.current_action = None  # 当前发送给机器人的指令
        self.alpha = 0.2            # 平滑系数 (越小越平滑，延迟越高)

        self.is_system_ready = False # 系统就绪标志位
        
        # --- 订阅者创建 (根据开关动态创建) ---
        if ENABLE_IMG_MAIN: self.create_subscription(CompressedImage, TOPIC_IMG_MAIN, self.img_main_cb, 10)
        if ENABLE_IMG_SEC:  self.create_subscription(CompressedImage, TOPIC_IMG_SEC,  self.img_sec_cb, 10)
        
        # 🔥 [新增] 深度订阅者
        if ENABLE_DEPTH_MAIN: self.create_subscription(CompressedImage, TOPIC_DEPTH_MAIN, self.depth_main_cb, 10)
        if ENABLE_DEPTH_SEC:  self.create_subscription(CompressedImage, TOPIC_DEPTH_SEC,  self.depth_sec_cb, 10)

        # 机械臂 Pose
        if ENABLE_ARM_LEFT: self.create_subscription(PoseStamped, TOPIC_POSE_LEFT, self.pose_l_cb, 10)
        if ENABLE_ARM_RIGHT:self.create_subscription(PoseStamped, TOPIC_POSE_RIGHT, self.pose_r_cb, 10)
        
        # 🔥 如果头部禁用 (False)，则不创建订阅者，节省资源
        if ENABLE_HEAD:     self.create_subscription(JointState, TOPIC_HEAD_FB, self.head_cb, 10)
        
        # 夹爪
        if ENABLE_GRIP_L:   self.create_subscription(JointState, TOPIC_GRIP_L_FB, self.grip_l_cb, 10)
        if ENABLE_GRIP_R:   self.create_subscription(JointState, TOPIC_GRIP_R_FB, self.grip_r_cb, 10)
        
        # --- 发布者创建 ---
        self.pub_arm_l = self.create_publisher(PoseStamped, TOPIC_ACT_LEFT, 10) if ENABLE_ARM_LEFT else None
        self.pub_arm_r = self.create_publisher(PoseStamped, TOPIC_ACT_RIGHT, 10) if ENABLE_ARM_RIGHT else None
        
        # 🔥 如果头部禁用，不创建发布者
        self.pub_head  = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10) if ENABLE_HEAD else None
        
        self.pub_grip_l = self.create_publisher(JointState, TOPIC_GRIP_L_CMD, 10) if ENABLE_GRIP_L else None
        self.pub_grip_r = self.create_publisher(JointState, TOPIC_GRIP_R_CMD, 10) if ENABLE_GRIP_R else None
        
        # --- 定时器 ---
        # 以 100Hz 的频率运行主循环 (处理 ZMQ 和动作发布)
        self.timer = self.create_timer(0.01, self.zmq_loop) 
        
        # --- 打印启动时的任务清单 ---
        # 让你清楚知道脚本在等待哪些设备上线
        required_list = []
        if ENABLE_IMG_MAIN: required_list.append("📷RGB主")
        if ENABLE_IMG_SEC:  required_list.append("📷RGB副")
        
        # 🔥 [新增] 打印深度状态
        if ENABLE_DEPTH_MAIN: required_list.append("🌊深度主")
        if ENABLE_DEPTH_SEC:  required_list.append("🌊深度副")

        if ENABLE_HEAD: required_list.append("😐头部")
        
        if CONTROL_MODE == 'left':
            required_list.append("🦾左臂/左爪")
        elif CONTROL_MODE == 'right':
            required_list.append("🦾右臂/右爪")
        elif CONTROL_MODE == 'dual':
            required_list.append("🦾双臂/双爪")

        self.get_logger().info(f"🌉 Bridge 启动 | 模式: {CONTROL_MODE.upper()}")
        self.get_logger().info(f"📋 任务清单 (只等待这些设备上线): {required_list}")

    # ==================================================================
    #    👂 ROS 回调函数区 (负责更新 buffer)
    # ==================================================================
    def img_main_cb(self, msg): self.latest_img_main = msg.data 
    def img_sec_cb(self, msg):  self.latest_img_sec = msg.data
    
    # 🔥 [新增] 深度回调：直接保存原始字节数据
    # Inference 端会负责解码 (CompressedDepth 或 Raw)
    def depth_main_cb(self, msg): self.latest_depth_main = msg.data
    def depth_sec_cb(self, msg):  self.latest_depth_sec = msg.data

    # 提取位姿 (x,y,z, qx,qy,qz,qw)
    def pose_l_cb(self, msg): self.latest_pose_l = self._extract_pose(msg)
    def pose_r_cb(self, msg): self.latest_pose_r = self._extract_pose(msg)
    
    def _extract_pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        return np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)

    def head_cb(self, msg):
        # 遍历关节名，提取 yaw 和 pitch
        joints = []
        try:
            for name in HEAD_JOINT_NAMES:
                if name in msg.name:
                    idx = msg.name.index(name)
                    joints.append(msg.position[idx])
            if len(joints) == 2: self.latest_head = np.array(joints, dtype=np.float32)
        except: pass

    def grip_l_cb(self, msg): self.latest_grip_l = self._extract_grip(msg, GRIP_L_NAME_FB)
    def grip_r_cb(self, msg): self.latest_grip_r = self._extract_grip(msg, GRIP_R_NAME_FB)
    
    def _extract_grip(self, msg, name):
        # 提取夹爪开度并归一化 (0-100 -> 0.0-1.0)
        try:
            val = 0.0
            if name in msg.name:
                idx = msg.name.index(name)
                val = msg.position[idx]
            elif len(msg.position) > 0:
                val = msg.position[0]
            return np.array([float(val)/100.0], dtype=np.float32)
        except: return None

    # ==================================================================
    #    🔍 智能自检函数 (按需等待)
    # ==================================================================
    def check_system_readiness(self):
        """
        根据 CONTROL_MODE 决定需要检查哪些传感器。
        避免在单右臂模式下因为左臂没上线而卡住。
        """
        missing = []
        
        # 1. 检查 RGB 相机
        if ENABLE_IMG_MAIN and self.latest_img_main is None: missing.append("RGB主")
        if ENABLE_IMG_SEC  and self.latest_img_sec is None:  missing.append("RGB副")

        # 🔥 [新增] 检查 深度 相机
        if ENABLE_DEPTH_MAIN and self.latest_depth_main is None: missing.append("深度主")
        if ENABLE_DEPTH_SEC  and self.latest_depth_sec  is None: missing.append("深度副")
        
        # 2. 检查头部 (如果启用了的话)
        if ENABLE_HEAD and self.latest_head is None: missing.append("头部")
        
        # 3. 检查手臂 (动态逻辑)
        check_left = (CONTROL_MODE == 'left' or CONTROL_MODE == 'dual')
        check_right = (CONTROL_MODE == 'right' or CONTROL_MODE == 'dual')

        # 左侧检查
        if check_left:
            if ENABLE_ARM_LEFT and self.latest_pose_l is None: missing.append("左臂")
            if ENABLE_GRIP_L   and self.latest_grip_l is None: missing.append("左爪")

        # 右侧检查
        if check_right:
            if ENABLE_ARM_RIGHT and self.latest_pose_r is None: missing.append("右臂")
            if ENABLE_GRIP_R    and self.latest_grip_r is None: missing.append("右爪")
        
        # 4. 判定结果
        if len(missing) == 0: 
            return True
        else:
            # 1.5秒打印一次，避免刷屏
            self.get_logger().info(f"⏳ 等待接入: {missing}", throttle_duration_sec=1.5)
            return False

    # ==================================================================
    #    🧠 ZMQ 主循环 (核心逻辑)
    # ==================================================================
    def zmq_loop(self):
        # 1. 等待硬件就绪
        if not self.is_system_ready:
            if self.check_system_readiness():
                self.is_system_ready = True
                self.get_logger().info("✅ 系统就绪！ROS Bridge 开始工作")
            else: return 

        try:
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again: pass
            else:
                if message == b"GET_OBS":
                    # --- 1. 获取基础数据 (存在则取值，不存在则补零用于临时计算) ---
                    p_l = self.latest_pose_l if self.latest_pose_l is not None else np.zeros(7, dtype=np.float32)
                    p_r = self.latest_pose_r if self.latest_pose_r is not None else np.zeros(7, dtype=np.float32)
                    hd  = self.latest_head if self.latest_head is not None else np.zeros(2, dtype=np.float32)
                    g_l = self.latest_grip_l if self.latest_grip_l is not None else np.zeros(1, dtype=np.float32)
                    g_r = self.latest_grip_r if self.latest_grip_r is not None else np.zeros(1, dtype=np.float32)

                    # --- 2. 🔥[核心修改] 根据模式组装向量 (必须与训练数据 Zarr 严格一致) ---
                    state_list = []
                    
                    if CONTROL_MODE == 'dual':
                        # 双臂模式: [左臂, 右臂, 头(可选), 左爪, 右爪]
                        state_list.append(p_l)
                        state_list.append(p_r)
                        if ENABLE_HEAD: state_list.append(hd) # 如果训练有头，这里必须有
                        state_list.append(g_l)
                        state_list.append(g_r)
                        
                    elif CONTROL_MODE == 'left':
                        # 单左臂模式: [左臂, 头(可选), 左爪]
                        state_list.append(p_l)
                        if ENABLE_HEAD: state_list.append(hd)
                        state_list.append(g_l)
                        
                    elif CONTROL_MODE == 'right':
                        # 单右臂模式: [右臂, 头(可选), 右爪]
                        state_list.append(p_r)
                        if ENABLE_HEAD: state_list.append(hd)
                        state_list.append(g_r)

                    # 拼接最终向量
                    final_state = np.concatenate(state_list, axis=0)
                    
                    # 打印一下维度，方便你调试 (确认是否为 8, 10, 16, 18)
                    # print(f"Sending State Dim: {final_state.shape}")

                    data = {
                        'img': self.latest_img_main, 
                        'img_second': self.latest_img_sec,
                        'depth': self.latest_depth_main,        # 🔥 别忘了深度
                        'depth_second': self.latest_depth_sec,  # 🔥 别忘了深度
                        'pose': final_state
                    }
                    self.socket.send_pyobj(data)
            
                elif message.startswith(b"ACTION"):
                    # ... (处理动作部分保持不变) ...
                    try:
                        new_action = pickle.loads(message[6:])
                        self.target_action = new_action
                        if self.current_action is None: self.current_action = new_action
                        if len(self.current_action) != len(new_action): self.current_action = new_action
                        self.socket.send(b"OK")
                    except: self.socket.send(b"ERR")
                    
        except Exception as e:
            self.get_logger().error(f"ZMQ Error: {e}")

        # 3. 动作插值与发布 (Execute)
        if self.target_action is not None and self.current_action is not None:
            # 简单的线性插值 (P控制)
            diff = self.target_action - self.current_action
            self.current_action = self.current_action + diff * self.alpha
            
            # 调用分发函数
            self.publish_action(self.current_action)

    # ==================================================================
    #    👄 动作分发 (智能处理无头模式与左右路由)
    # ==================================================================
    def publish_action(self, action):
        n = len(action) # 获取动作向量的维度 (8, 10, 16, 18)
        
        # --- Case 1: 双臂模式 ---
        # 支持 18维(带头) 和 16维(无头)
        if n >= 16: 
            # 0-7: 左臂 Pose
            if ENABLE_ARM_LEFT: self._pub_pose(self.pub_arm_l, action[0:7])
            # 7-14: 右臂 Pose
            if ENABLE_ARM_RIGHT: self._pub_pose(self.pub_arm_r, action[7:14])
            
            # 头部: 仅当是 18维 且 头部启用 时发布
            if n == 18 and ENABLE_HEAD:
                self._pub_head(action[14:16])
            
            # 夹爪索引计算
            offset = 2 if n == 18 else 0
            
            if ENABLE_GRIP_L: self._pub_grip(self.pub_grip_l, GRIP_L_NAME_CMD, action[14 + offset])
            if ENABLE_GRIP_R: self._pub_grip(self.pub_grip_r, GRIP_R_NAME_CMD, action[15 + offset])
            return

        # --- Case 2: 单臂模式 ---
        # 支持 10维(带头) 和 8维(无头)
        pose_data = action[0:7] # 前7位永远是 Pose
        
        # 寻找夹爪位置
        grip_val = 0.0
        if n == 10: grip_val = action[9] # 10维时爪在最后
        elif n == 8: grip_val = action[7] # 8维时爪在第7位 (紧跟手臂)

        # 头部处理
        if n == 10 and ENABLE_HEAD:
             self._pub_head(action[7:9])

        # 🔥 路由分发 (Routing)
        # 根据配置决定发给左边还是右边
        if CONTROL_MODE == 'left':
            if ENABLE_ARM_LEFT: self._pub_pose(self.pub_arm_l, pose_data)
            if ENABLE_GRIP_L:   self._pub_grip(self.pub_grip_l, GRIP_L_NAME_CMD, grip_val)

        elif CONTROL_MODE == 'right':
            if ENABLE_ARM_RIGHT: self._pub_pose(self.pub_arm_r, pose_data)
            if ENABLE_GRIP_R:    self._pub_grip(self.pub_grip_r, GRIP_R_NAME_CMD, grip_val)

    # --- 辅助发布函数 ---
    def _pub_pose(self, pub, vec):
        if pub is None: return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = float(vec[0])
        msg.pose.position.y = float(vec[1])
        msg.pose.position.z = float(vec[2])
        msg.pose.orientation.x = float(vec[3])
        msg.pose.orientation.y = float(vec[4])
        msg.pose.orientation.z = float(vec[5])
        msg.pose.orientation.w = float(vec[6])
        pub.publish(msg)

    def _pub_head(self, vec):
        if self.pub_head is None: return
        msg = Float64MultiArray()
        msg.data = [float(vec[0]), float(vec[1])]
        self.pub_head.publish(msg)

    def _pub_grip(self, pub, name, val):
        if pub is None: return
        cmd = max(0.0, min(1.0, float(val))) * 100.0 # 还原为 0-100
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [name]
        msg.position = [cmd]
        pub.publish(msg)

def main():
    rclpy.init()
    node = BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()