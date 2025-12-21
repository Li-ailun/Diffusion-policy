#十维
#4路输入 (一维头部图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)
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
# 1. 输入话题 (订阅 / Subscribe)
# 🔥 [单目模式] 只保留这一个相机话题
TOPIC_IMG        = '/zed/zed_node/rgb/color/rect/image/compressed'

TOPIC_POSE       = '/motion_control/pose_ee_arm_left'
TOPIC_HEAD_FB    = '/head/joint_states'             
TOPIC_GRIPPER_FB = '/hdas/feedback_gripper_left'    

# 2. 输出话题 (发布 / Publish)
TOPIC_ACTION      = '/motion_target/target_pose_arm_left'
TOPIC_HEAD_CMD    = '/head/cmd_pos'
TOPIC_GRIPPER_CMD = '/motion_target/target_position_gripper_left' 

# 3. 关节名称配置
HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']
GRIPPER_JOINT_NAME_FB = 'gripper_left_joint' 
GRIPPER_JOINT_NAME_CMD = 'R1PRO_left_gripper_joint' 

# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # --- 1. ZMQ 服务端初始化 (使用极速 IPC 协议) ---
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind("ipc:///tmp/ros_dp_socket")
        
        # 缓冲区：存储最新接收到的 ROS 消息
        self.latest_img_msg = None     # 单目图像
        self.latest_pose_msg = None    # 7维
        self.latest_head_msg = None    # 2维
        self.latest_gripper_msg = None # 1维

        # 🔥 [新增] 插值专用变量
        self.target_action = None  # 远期目标 (从 DP 模型收到的)
        self.current_action = None # 当前指令 (平滑后发送给机器人的)
        self.alpha = 0.2           # 平滑系数 (0.1~0.3)

        # 🔥 [新增] 系统就绪标志位
        self.is_system_ready = False
        
        # --- 2. ROS 订阅者 (Subscribers) ---
        self.create_subscription(CompressedImage, TOPIC_IMG, self.img_cb, 10)
        self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)
        self.create_subscription(JointState, TOPIC_HEAD_FB, self.head_cb, 10)
        self.create_subscription(JointState, TOPIC_GRIPPER_FB, self.gripper_cb, 10)
        
        # --- 3. ROS 发布者 (Publishers) ---
        self.arm_pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10) 
        self.head_pub = self.create_publisher(Float64MultiArray, TOPIC_HEAD_CMD, 10)
        self.gripper_pub = self.create_publisher(JointState, TOPIC_GRIPPER_CMD, 10)
        
        # --- 4. 定时器 (100Hz) ---
        self.timer = self.create_timer(0.01, self.zmq_loop) 
        
        self.get_logger().info(f"🌉 Bridge Node 启动 (单目极速版 + 平滑插值)... ⏳ 等待传感器上线")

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
            
            # 存为 1维数组
            self.latest_gripper_msg = np.array([val], dtype=np.float32)
        except Exception as e:
            pass

    # ==================================================================
    #    🛠️ [新增] 自检辅助函数
    # ==================================================================
    def check_system_readiness(self):
        """检查所有话题是否都收到过至少一帧数据"""
        missing_list = []
        
        if self.latest_img_msg is None:      missing_list.append("单目相机")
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
    #    🧠 ZMQ 主循环 (处理请求 + 平滑插值)
    # ==================================================================
    def zmq_loop(self):
        # 🔥 [阶段1] 启动自检
        if not self.is_system_ready:
            if self.check_system_readiness():
                self.is_system_ready = True
                self.get_logger().info("✅ 所有话题已就绪！ROS Bridge 正式开始工作 🚀")
            else:
                return 

        # 🔥 [阶段2] ZMQ 通信
        try:
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                pass # 没有消息就跳过，直接去跑下面的插值逻辑
            else:
                # --- 请求数据 (GET_OBS) ---
                if message == b"GET_OBS":
                    # 拼接 10维向量 (7+2+1)
                    combined_state = np.concatenate([
                        self.latest_pose_msg, 
                        self.latest_head_msg,
                        self.latest_gripper_msg
                    ], axis=0)
                    
                    # 🔥 单目数据包
                    data = {
                        'img': self.latest_img_msg, 
                        'pose': combined_state
                    }
                    self.socket.send_pyobj(data)
            
                # --- 接收动作 (ACTION) ---
                elif message.startswith(b"ACTION"):
                    try:
                        new_action = pickle.loads(message[6:])
                        
                        # 🔥 只更新目标，不直接发布
                        self.target_action = new_action
                        
                        # 第一次启动时的对齐
                        if self.current_action is None:
                            self.current_action = new_action
                            
                        self.socket.send(b"OK")
                    except:
                        self.socket.send(b"ERR")

        except Exception as e:
            self.get_logger().error(f"ZMQ Error: {e}")

        # 🔥 [阶段3] 动作平滑插值 & 发布 (每一帧都运行)
        if self.target_action is not None and self.current_action is not None:
            # 计算差值：(目标 - 当前)
            diff = self.target_action - self.current_action
            
            # 核心公式：当前 = 当前 + 差值 * 平滑系数
            self.current_action = self.current_action + diff * self.alpha
            
            # 🔥 四元数归一化 (3,4,5,6位)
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
        if len(action) < 10: return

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

        # 3. 夹爪 (第10维) - 0.0~1.0 -> 0~100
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