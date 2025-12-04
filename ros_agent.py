###这个脚本用 系统 Python 3.10 运行，负责把图片发给模型，并把动作发给机器人。
###source /opt/ros/humble/setup.bash && python3 ros_agent.py


##环境：系统默认 (Python 3.10)
##命令：source /opt/ros/humble/setup.bash && python3 ros_agent.py
##作用：负责连接硬件，收发消息。
###接受机器人发送的图像和位姿，发送给ai模型，然后收到ai模型发出的位姿，把该位姿发送给机器人


import rclpy
from rclpy.node import Node



##==============================================================================
##==============================================================================
# # 🔥 修改：从 Image 改为 CompressedImage
# from sensor_msgs.msg import CompressedImage, JointState
# 🔥 修改：从 CompressedImage 改为 Image
##==============================================================================
##==============================================================================



from sensor_msgs.msg import Image

from geometry_msgs.msg import PoseStamped
import zmq        # ZeroMQ 库
import numpy as np
import time
import pickle     # 用于序列化 Python 对象和 numpy 数组

# ==============================================================================
# 配置区域 (CONFIG)
# ==============================================================================
# 订阅的输入话题
TOPIC_IMG = '/camera/camera/color/image_rect_raw' # 图像话题
TOPIC_POSE = '/motion_control/pose_ee_arm_left' # 末端位姿反馈话题
# 发布的输出话题
TOPIC_ACTION = '/motion_target/target_pose_arm_left' # 目标位姿指令话题
ZMQ_PORT = 6666 # ZMQ 通信端口 (必须与推理客户端一致)
# ==============================================================================

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # --- 1. ZMQ Server 初始化 ---
        # 创建 ZMQ 上下文 (已修复命名冲突)
        self.zmq_context = zmq.Context()
        # 创建 REP (Reply) 套接字，作为服务器端
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind(f"tcp://*:{ZMQ_PORT}")
        
        # 缓冲区：存储最新的 ROS 消息
        self.latest_img_msg = None
        self.latest_pose_msg = None
        
        # --- 2. ROS 订阅者 (Subscribers) ---

##==============================================================================
##==============================================================================
        # 🔥 修改：订阅类型改为 CompressedImage (Compressed)
        # self.create_subscription(CompressedImage, TOPIC_IMG, self.img_cb, 10)

        # 🔥 修改：订阅类型改为 Image (Raw)  #ROS 会在内存里为你保留最新的 10 条消息
        self.create_subscription(Image, TOPIC_IMG, self.img_cb, 10)
##==============================================================================
##==============================================================================


        # 订阅当前位姿 (PoseStamped)  #ROS 会在内存里为你保留最新的 10 条消息
        self.create_subscription(PoseStamped, TOPIC_POSE, self.pose_cb, 10)
        
        # --- 3. ROS 发布者 (Publisher) ---
        # 发布目标位姿指令
        self.pub = self.create_publisher(PoseStamped, TOPIC_ACTION, 10)
        
        # --- 4. ZMQ 轮询定时器 ---
        # 创建一个高频定时器 (100Hz)，用于检查是否有模型客户端发来的请求
        # 0.01s = 100Hz，通常足够应付 30Hz 的请求。
        # 如果你把inference_node.py里的 CONTROL_RATE 加到了 50Hz+，这里最好改成 0.005 (200Hz)
        self.timer = self.create_timer(0.01, self.zmq_loop)
        
        self.get_logger().info(f"🌉 ROS 2 Bridge Started on port {ZMQ_PORT}! Waiting for DP Client...")

    def img_cb(self, msg):
        """图像回调函数：存储最新的图像数据字节流"""
        # 存储原始 bytes 数据 (CompressedImage.data)
        # Raw Image 的数据也是 bytes，可以直接转发，订阅RAW时此处不需要修改
        self.latest_img_msg = msg.data 

    def pose_cb(self, msg):
        """位姿回调函数：提取并存储最新的 Pose 数据"""
        p = msg.pose.position
        o = msg.pose.orientation
        # 提取 [x, y, z, qx, qy, qz, qw] 7维数据，存为 numpy array
        self.latest_pose_msg = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w], dtype=np.float32)

    def zmq_loop(self):
        """
        ZMQ 主循环：检查 DP 客户端的请求 (GET/ACTION)
        """
        #ROS 2 的 get_logger() 自带防刷屏参数 throttle_duration_sec=x.0的意思：每 2 秒只打印一次，期间的重复信息会被丢弃。
        try:
            # 尝试非阻塞接收请求 (确保不卡死 ROS 主线程)
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                return # 没有请求，立即返回

            # === 处理请求 (REQ-REP 模式) ===
            
            # case 1: 模型请求数据 (GET_OBS)
            if message == b"GET_OBS":
                if self.latest_img_msg is None:
                    # 调试用：如果没有收到图像，打印警告 (频率限制防刷屏)
                    self.get_logger().warn("等待图像数据...", throttle_duration_sec=5)
                    # 数据未就绪，发送 None
                    self.socket.send_pyobj(None) 
                elif self.latest_pose_msg is None:
                    self.get_logger().warn("等待位姿数据...", throttle_duration_sec=5)
                    self.socket.send_pyobj(None)
                else:
                    # 打包发送图像字节流和位姿 numpy 数组
                    data = {
                        'img': self.latest_img_msg,
                        'pose': self.latest_pose_msg
                    }
                    self.socket.send_pyobj(data) # send_pyobj 用于发送 Python 对象
            
            # case 2: 模型发送动作 (ACTION)
            elif message.startswith(b"ACTION"):
                try:
                    # 使用 pickle 反序列化动作数据 (action 是一个 7维 numpy array)
                    action = pickle.loads(message[6:]) 
                    self.publish_action(action)
                    self.socket.send(b"OK") # 回复确认
                except Exception as e:
                    self.get_logger().error(f"Action Decode Error: {e}")
                    self.socket.send(b"ERR") # 发送错误信息

        except Exception as e:
            self.get_logger().error(f"ZMQ Loop Error: {e}")

    def publish_action(self, action):
        """
        将模型预测的动作 (numpy array) 封装为 PoseStamped 消息并发布
        """
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link" # 确保坐标系一致
        
        # 填充 XYZ 位置
        msg.pose.position.x = float(action[0])
        msg.pose.position.y = float(action[1])
        msg.pose.position.z = float(action[2])
        # 填充 Quaternion 方向
        msg.pose.orientation.x = float(action[3])
        msg.pose.orientation.y = float(action[4])
        msg.pose.orientation.z = float(action[5])
        msg.pose.orientation.w = float(action[6])
        
        self.pub.publish(msg)

def main():
    """ROS 2 节点主入口"""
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