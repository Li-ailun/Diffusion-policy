# 这下你拥有了一个非常健壮且高效的数据采集工具了：
# 双向监听：不用担心鼠标焦点在哪，看着画面直接按键就行。
# 流程闭环：不满意的直接 D 掉重来，满意的 S 保存，不用手动改文件名，效率极大提升。
# 安全退出：再也不会因为手快按了 Ctrl+C 而看到满屏红色的 Traceback。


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

# ROS2 依赖
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import ExternalShutdownException

# ================= 配置区域 =================
SAVE_PATH = "/home/eren/MCAP"
BASE_NAME = "my_recording"

# 录制的话题列表
TOPICS = [
    "/zed/zed_node/rgb/color/rect/image/compressed",
    "/camera/camera/color/image_rect_raw/compressed",
    "/motion_control/pose_ee_arm_left",
    "/head/joint_states",
    "/hdas/feedback_gripper_left"
]

# 可视化的话题 (必须是 CompressedImage)
VIZ_TOPIC_LEFT = "/zed/zed_node/rgb/color/rect/image/compressed"
VIZ_TOPIC_RIGHT = "/camera/camera/color/image_rect_raw/compressed"
# ===========================================

class ImageMonitor(Node):
    """ROS2 节点：后台接收图像数据"""
    def __init__(self):
        super().__init__('recorder_visualizer')
        
        # 使用 Best Effort QoS 以防网络延迟导致卡顿
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.img_left = None
        self.img_right = None

        self.create_subscription(CompressedImage, VIZ_TOPIC_LEFT, self.cb_left, qos)
        self.create_subscription(CompressedImage, VIZ_TOPIC_RIGHT, self.cb_right, qos)

    def decode_img(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    def cb_left(self, msg):
        try:
            self.img_left = self.decode_img(msg)
        except Exception:
            pass

    def cb_right(self, msg):
        try:
            self.img_right = self.decode_img(msg)
        except Exception:
            pass

def spin_ros_safely(node):
    """安全运行 ROS 循环"""
    try:
        rclpy.spin(node)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass 

def is_data():
    """非阻塞检查终端键盘输入"""
    return select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], [])

def kill_process_safely(proc):
    """强制且健壮的进程查杀"""
    if proc is None: return
    if proc.poll() is not None: return

    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=3) 
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            proc.kill()
            proc.wait(timeout=1)
        except Exception:
            pass

def update_display(node, status_text, status_color=(0, 255, 0)):
    """
    合成并显示双目图像
    🔥 修改：现在会返回 OpenCV 窗口捕获到的按键
    """
    img_l = node.img_left
    img_r = node.img_right

    # 创建黑色占位图
    if img_l is None: img_l = np.zeros((360, 640, 3), dtype=np.uint8)
    if img_r is None: img_r = np.zeros((360, 640, 3), dtype=np.uint8)

    # 统一高度 (以左图为准)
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
    
    if combined.shape[1] > 1600:
        scale = 1600 / combined.shape[1]
        combined = cv2.resize(combined, None, fx=scale, fy=scale)

    # 绘制文字
    cv2.putText(combined, f"STATUS: {status_text}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
    
    right_text_x = int(w * scale) + 30
    cv2.putText(combined, "ZED (Left)", (30, combined.shape[0]-30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    cv2.putText(combined, "RealSense (Right)", (right_text_x, combined.shape[0]-30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Recorder Monitor", combined)
    
    # 🔥 核心修改：返回按键值 (与 0xFF 进行位运算获取 ASCII)
    return cv2.waitKey(1) & 0xFF

def main():
    rclpy.init()
    viz_node = ImageMonitor()
    
    spin_thread = threading.Thread(target=spin_ros_safely, args=(viz_node,), daemon=True)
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
        print("💡 提示：不管焦点在终端还是图像窗口，按键都有效")
        print("="*50 + "\n")

        while True:
            bag_name = f"{BASE_NAME}{current_index}"
            print(f"\r⏳ 准备就绪: \033[1;32m{bag_name}\033[0m  (按 'A' 开始)", end="")

            # --- 等待阶段 ---
            while True:
                # 1. 获取 OpenCV 窗口按键
                key_cv = update_display(viz_node, "READY - Wait for 'A'", (0, 255, 255))
                
                # 2. 获取 终端 按键
                key_term = None
                if is_data():
                    key_term = sys.stdin.read(1)

                # 3. 合并判断
                key = None
                if key_cv != 255: # OpenCV 有按键 (255代表无按键)
                    key = chr(key_cv).lower()
                elif key_term:    # 终端 有按键
                    key = key_term.lower()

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
                key_cv = update_display(viz_node, f"RECORDING {bag_name}...", (0, 0, 255))
                
                key_term = None
                if is_data():
                    key_term = sys.stdin.read(1)

                key = None
                if key_cv != 255: 
                    key = chr(key_cv).lower()
                elif key_term:
                    key = key_term.lower()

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
                    
                    elif key == '\x03': # Ctrl+C
                        raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\n👋 用户终止程序")
    
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            os.system('stty sane')
            os.system('tput cnorm') 
        except:
            pass
        
        if 'recording_process' in locals() and recording_process:
            kill_process_safely(recording_process)

        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except:
            pass
        
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass
        
        if 'spin_thread' in locals() and spin_thread.is_alive():
            spin_thread.join(timeout=0.2)

if __name__ == "__main__":
    main()



