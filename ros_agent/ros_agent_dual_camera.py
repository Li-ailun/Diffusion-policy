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
# 1. 输入话题
TOPIC_IMG_MAIN   = '/zed/zed_node/rgb/color/rect/image/compressed'
TOPIC_IMG_SEC    = '/camera/camera/color/image_rect_raw/compressed'

TOPIC_POSE       = '/motion_control/pose_ee_arm_left'
TOPIC_HEAD_FB    = '/head/joint_states'             
TOPIC_GRIPPER_FB = '/hdas/feedback_gripper_left'    

# 2. 输出话题
TOPIC_ACTION      = '/motion_target/target_pose_arm_left'
TOPIC_HEAD_CMD    = '/head/cmd_pos'
TOPIC_GRIPPER_CMD = '/motion_target/target_position_gripper_left' 

# 4. 关节配置
HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']
GRIPPER_JOINT_NAME_FB = 'gripper_left_joint' 
GRIPPER_JOINT_NAME_CMD = 'R1PRO_left_gripper_joint' 

# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # --- 1. ZMQ 服务端初始化 ---
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind("ipc:///tmp/ros_dp_socket")
        
        # 缓冲区
        self.latest_img_main_msg = None 
        self.latest_img_sec_msg = None  
        self.latest_pose_msg = None  
        self.latest_head_msg = None  
        self.latest_gripper_msg = None 
        
        # 插值变量
        self.target_action = None  
        self.current_action = None 
        self.alpha = 0.2           

        # 🔥 [新增] 系统就绪标志位
        self.is_system_ready = False
        
        # --- 2. ROS 订阅者 ---
        self.create_subscription(CompressedImage, TOPIC_IMG_MAIN, self.img_main_cb, 10)
        self.create_subscription(CompressedImage, TOPIC_IMG_SEC, self.img_sec_cb, 10)
        self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)
        self.create_subscription(JointState, TOPIC_HEAD_FB, self.head_cb, 10)
        self.create_subscription(JointState, TOPIC_GRIPPER_FB, self.gripper_cb, 10)
        
        # --- 3. ROS 发布者 ---
        self.arm_pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10) 
        self.head_pub = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10)
        self.gripper_pub = self.create_publisher(JointState, TOPIC_GRIPPER_CMD, 10)
        
        # --- 4. 定时器 ---
        self.timer = self.create_timer(0.01, self.zmq_loop) # 100Hz
        
        self.get_logger().info(f"🌉 Bridge Node 启动... ⏳ 正在等待所有传感器上线")

    # ==================================================================
    #    👂 回调函数 (保持不变)
    # ==================================================================
    def img_main_cb(self, msg): self.latest_img_main_msg = msg.data 
    def img_sec_cb(self, msg): self.latest_img_sec_msg = msg.data
    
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
        except: pass

    def gripper_cb(self, msg):
        try:
            val = 0.0
            if GRIPPER_JOINT_NAME_FB in msg.name:
                idx = msg.name.index(GRIPPER_JOINT_NAME_FB)
                val = msg.position[idx]
            elif len(msg.position) > 0:
                val = msg.position[0]
            norm_val = float(val) / 100.0
            self.latest_gripper_msg = np.array([norm_val], dtype=np.float32)
        except: pass

    # ==================================================================
    #    🛠️ [新增] 自检辅助函数
    # ==================================================================
    def check_system_readiness(self):
        """检查所有话题是否都收到过至少一帧数据"""
        missing_list = []
        
        if self.latest_img_main_msg is None: missing_list.append("主相机")
        if self.latest_img_sec_msg is None:  missing_list.append("副相机")
        if self.latest_pose_msg is None:     missing_list.append("机械臂Pose")
        if self.latest_head_msg is None:     missing_list.append("头部关节")
        if self.latest_gripper_msg is None:  missing_list.append("夹爪反馈")
        
        if len(missing_list) == 0:
            return True
        else:
            # 1.5秒打印一次，避免刷屏
            self.get_logger().info(f"⏳ 等待话题接入中... 缺: {missing_list}", throttle_duration_sec=1.5)
            return False

    # ==================================================================
    #    🧠 ZMQ 主循环
    # ==================================================================
    def zmq_loop(self):
        # 🔥 [新增] 第一步：检查系统是否就绪
        # 如果还没就绪，就去检查；如果检查不通过，直接 return，不处理 ZMQ 也不发指令
        if not self.is_system_ready:
            if self.check_system_readiness():
                self.is_system_ready = True
                self.get_logger().info("✅ 所有话题已就绪！ROS Bridge 正式开始工作 (开始响应推理请求) 🚀")
            else:
                return 

        # --- 以下是正常的业务逻辑 (只有就绪后才会执行) ---
        try:
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                # 即使没有 ZMQ 消息，也要继续往下走，去执行插值动作发布
                pass 
            else:
                # 收到消息了，处理请求
                if message == b"GET_OBS":
                    # 因为前面已经 check_system_readiness 了，这里肯定不为 None
                    combined_state = np.concatenate([
                        self.latest_pose_msg, 
                        self.latest_head_msg,
                        self.latest_gripper_msg
                    ], axis=0)
                    
                    data = {
                        'img': self.latest_img_main_msg, 
                        'img_second': self.latest_img_sec_msg,
                        'pose': combined_state
                    }
                    self.socket.send_pyobj(data)
            
                elif message.startswith(b"ACTION"):
                    try:
                        new_action = pickle.loads(message[6:])
                        self.target_action = new_action
                        
                        if self.current_action is None:
                            self.current_action = new_action
                            
                        self.socket.send(b"OK")
                    except:
                        self.socket.send(b"ERR")
                    
        except Exception as e:
            self.get_logger().error(f"ZMQ Error: {e}")

        # --- 动作平滑插值 & 发布 ---
        if self.target_action is not None and self.current_action is not None:
            diff = self.target_action - self.current_action
            self.current_action = self.current_action + diff * self.alpha
            
            quat = self.current_action[3:7]
            norm = np.linalg.norm(quat)
            if norm > 1e-6:
                self.current_action[3:7] = quat / norm

            self.publish_action(self.current_action)

    # ==================================================================
    #    👄 动作分发
    # ==================================================================
    def publish_action(self, action):
        if len(action) < 10: return

        # 1. 机械臂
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

        # 2. 头部
        head_msg = Float64MultiArray()
        head_msg.data = [float(action[7]), float(action[8])]
        self.head_pub.publish(head_msg)

        # 3. 夹爪
        model_val = float(action[9])
        safe_val = max(0.0, min(1.0, model_val))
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