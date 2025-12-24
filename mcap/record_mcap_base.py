# 这下你拥有了一个非常健壮且高效的数据采集工具了：
# 双向监听：不用担心鼠标焦点在哪，看着画面直接按键就行。
# 流程闭环：不满意的直接 D 掉重来，满意的 S 保存，不用手动改文件名，效率极大提升。
# 安全退出：再也不会因为手快按了 Ctrl+C 而看到满屏红色的 Traceback。

##基于此代码，编写硬编码任务，任务执行过程中和此代码结合进行录制。


#!/usr/bin/env python3
import sys
import os
import subprocess
import signal
import shutil
import time
import termios
import tty
import select
import threading
import numpy as np
import cv2
import collections

# ROS2 依赖
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import ExternalShutdownException

# 消息类型
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState

# ================= 配置区域 =================
SAVE_PATH = "/home/eren/MCAP"
BASE_NAME = "my_recording"

# 1. 录制的话题列表 (双臂全开)
TOPICS = [
    # 视觉
    "/zed/zed_node/rgb/color/rect/image/compressed",
    "/camera/camera/color/image_rect_raw/compressed",
    # 左臂系
    "/motion_control/pose_ee_arm_left",
    "/hdas/feedback_gripper_left",
    # 右臂系
    "/motion_control/pose_ee_arm_right",
    "/hdas/feedback_gripper_right",
    # 头部
    "/head/joint_states"
]

# 2. 可视化图像话题
VIZ_TOPIC_LEFT = "/zed/zed_node/rgb/color/rect/image/compressed"
VIZ_TOPIC_RIGHT = "/camera/camera/color/image_rect_raw/compressed"

# 3. 话题健康检查配置 (显示名称, 类型, 话题名)
CHECK_LIST = [
    ("ZED (Main)",  CompressedImage, "/zed/zed_node/rgb/color/rect/image/compressed"),
    ("RS (Sec)",    CompressedImage, "/camera/camera/color/image_rect_raw/compressed"),
    
    ("L-Arm Pose",  PoseStamped,     "/motion_control/pose_ee_arm_left"),
    ("L-Gripper",   JointState,      "/hdas/feedback_gripper_left"),
    
    ("R-Arm Pose",  PoseStamped,     "/motion_control/pose_ee_arm_right"),
    ("R-Gripper",   JointState,      "/hdas/feedback_gripper_right"),
    
    ("Head Joint",  JointState,      "/head/joint_states")
]
# ===========================================

class SystemMonitor(Node):
    """ROS2 节点：同时接收图像和检查所有话题状态"""
    def __init__(self):
        super().__init__('recorder_monitor')
        
        # QoS
        qos_best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        qos_reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # 图像 Buffer
        self.img_left = None
        self.img_right = None
        
        # 话题最后接收时间记录
        self.last_msg_time = {name: 0.0 for name, _, _ in CHECK_LIST}
        
        # 批量创建订阅
        for name, msg_type, topic in CHECK_LIST:
            # 动态绑定回调函数 (闭包)
            qos = qos_best_effort if msg_type == CompressedImage else qos_reliable
            self.create_subscription(
                msg_type, 
                topic, 
                lambda msg, n=name: self.generic_cb(msg, n), 
                qos
            )

    def decode_img(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    def generic_cb(self, msg, name):
        """通用回调：更新接收时间，如果是图像则解码"""
        self.last_msg_time[name] = time.time()
        
        # 特殊处理图像数据
        if name == "ZED (Main)":
            try: self.img_left = self.decode_img(msg)
            except: pass
        elif name == "RS (Sec)":
            try: self.img_right = self.decode_img(msg)
            except: pass

def spin_ros_safely(node):
    try: rclpy.spin(node)
    except (ExternalShutdownException, KeyboardInterrupt): pass 

def is_data():
    return select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], [])

def kill_process_safely(proc):
    if proc is None: return
    if proc.poll() is not None: return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=3) 
    except:
        try: proc.kill(); proc.wait(timeout=1)
        except: pass

def draw_status_panel(img, status_dict):
    """在图像左上角绘制透明半黑的健康面板"""
    h, w = img.shape[:2]
    
    # 面板背景参数
    panel_w = 260
    panel_h = 40 + len(status_dict) * 25
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 80), (10 + panel_w, 80 + panel_h), (0, 0, 0), -1)
    
    # 混合背景 (透明度 0.6)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    # 绘制标题
    cv2.putText(img, "TOPIC HEALTH (1.0s):", (20, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # 绘制每一项状态
    y_offset = 145
    now = time.time()
    
    for name, last_t in status_dict.items():
        # 判断是否超时 (超过 1.0 秒没数据视为断连)
        is_ok = (now - last_t) < 1.0
        
        color = (0, 255, 0) if is_ok else (0, 0, 255) # Green / Red
        icon  = "[OK]" if is_ok else "[NO]"
        
        text = f"{icon} {name}"
        cv2.putText(img, text, (20, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        y_offset += 25

def update_display(node, status_text, status_color=(0, 255, 0)):
    img_l = node.img_left
    img_r = node.img_right

    # 占位图
    if img_l is None: 
        img_l = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(img_l, "WAITING ZED...", (180, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    
    if img_r is None: 
        img_r = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(img_r, "WAITING RS...", (180, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # 统一高度
    h, w = img_l.shape[:2]
    if img_r.shape[0] != h:
        if img_r.shape[0] > 0:
            aspect = img_r.shape[1] / img_r.shape[0]
            new_w = int(h * aspect)
            img_r = cv2.resize(img_r, (new_w, h))
        else:
             img_r = np.zeros((h, w, 3), dtype=np.uint8)

    combined = np.hstack((img_l, img_r))
    scale = 1.0 
    
    # 屏幕适配
    if combined.shape[1] > 1600:
        scale = 1600 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=scale, fy=scale)

    # --- 绘制 UI ---
    # 1. 顶部状态大字
    cv2.putText(combined, f"STATUS: {status_text}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
    
    # 2. 话题健康检查面板
    draw_status_panel(combined, node.last_msg_time)

    # 3. 底部相机名称
    right_text_x = int(w * scale) + 30
    cv2.putText(combined, "ZED (Left)", (30, combined.shape[0]-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    cv2.putText(combined, "RealSense (Right)", (right_text_x, combined.shape[0]-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

    cv2.imshow("Recorder Monitor", combined)
    return cv2.waitKey(1) & 0xFF

def main():
    rclpy.init()
    monitor_node = SystemMonitor()
    
    spin_thread = threading.Thread(target=spin_ros_safely, args=(monitor_node,), daemon=True)
    spin_thread.start()

    if not os.path.exists(SAVE_PATH):
        print(f"❌ 路径 {SAVE_PATH} 不存在")
        return
    os.chdir(SAVE_PATH)

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(sys.stdin.fileno())

    recording_process = None

    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        os.system('tput cnorm') 
        start_input = input(f"📂 {SAVE_PATH}\n🔢 起始数字 (Enter=1): ")
        current_index = int(start_input) if start_input.strip() else 1
        tty.setcbreak(sys.stdin.fileno()) 
        
        print("\n" + "="*50)
        print("🎮 [A]开始 | [S]保存 | [D]丢弃 | [Ctrl+C]退出")
        print("👀 请在弹出的窗口中查看 [Topic Health] 列表")
        print("="*50 + "\n")

        while True:
            bag_name = f"{BASE_NAME}{current_index}"
            print(f"\r⏳ 准备就绪: \033[1;32m{bag_name}\033[0m  (按 'A' 开始)", end="")

            # --- 等待阶段 ---
            while True:
                # 获取按键 (支持窗口和终端)
                key_cv = update_display(monitor_node, "READY - Wait for 'A'", (0, 255, 255))
                key_term = sys.stdin.read(1).lower() if is_data() else None
                key = chr(key_cv).lower() if key_cv != 255 else key_term

                if key == 'a': break
                if key == '\x03': raise KeyboardInterrupt 

            # --- 开始录制 ---
            if os.path.exists(bag_name): shutil.rmtree(bag_name, ignore_errors=True)
            print(f"\n🚀 正在录制: {bag_name}")
            
            cmd = ["ros2", "bag", "record", "-s", "mcap", "-o", bag_name] + TOPICS
            recording_process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # --- 录制循环 ---
            valid_stop = False
            while not valid_stop:
                key_cv = update_display(monitor_node, f"RECORDING {bag_name}...", (0, 0, 255))
                key_term = sys.stdin.read(1).lower() if is_data() else None
                key = chr(key_cv).lower() if key_cv != 255 else key_term

                if key:
                    if key == 's':
                        print(f"\n💾 保存中...")
                        kill_process_safely(recording_process)
                        print(f"✅ 保存完成: {bag_name}")
                        current_index += 1
                        valid_stop = True
                        
                    elif key == 'd':
                        print(f"\n🗑️ 丢弃中...")
                        kill_process_safely(recording_process)
                        time.sleep(0.2)
                        if os.path.exists(bag_name): shutil.rmtree(bag_name)
                        print(f"❌ 已删除")
                        valid_stop = True
                    
                    elif key == '\x03': raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n👋 用户终止程序")
    
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            os.system('stty sane'); os.system('tput cnorm') 
        except: pass
        
        if recording_process: kill_process_safely(recording_process)
        try: cv2.destroyAllWindows(); cv2.waitKey(1)
        except: pass
        if rclpy.ok(): rclpy.shutdown()
        if spin_thread.is_alive(): spin_thread.join(0.2)

if __name__ == "__main__":
    main()