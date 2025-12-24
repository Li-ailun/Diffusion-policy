# 你的目标区域,你应该输入的指令关键词,"示例 (任务1, 第1次循环)"
# 左区 (Left),left,left 1/1
# 中区 (Middle),middle (注意不是 mid),middle 1/1
# 右区 (Right),right,right 1/1

#left 2/24 ： 左任务的 左2任务 的 第24次循环执行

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
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.executors import SingleThreadedExecutor 
from sensor_msgs.msg import CompressedImage, JointState, CameraInfo
from geometry_msgs.msg import PoseStamped

# ==============================================================================
# ⚙️ 用户配置区域 (USER CONFIG)
# ==============================================================================

# 1. 基础路径与循环
SAVE_PATH = "/home/eren/MCAP"
MAX_EPISODES = 50

# ==============================================================================
# 2. 🖥️ 显示设置
# ==============================================================================
DISPLAY_WIDTH  = 1600   # 窗口宽度
DISPLAY_HEIGHT = 1000   # 窗口高度 (设大一点以容纳所有文字，代码会自动适配)

# 3. 🟢 录制开关配置 (决定录制什么，以及在屏幕上检查什么)
RECORD_CONFIG = {
    # --- ZED 相机 ---
    "ZED_RGB":      True,   # 彩色图
    "ZED_DEPTH":    True,   # 深度图
    "ZED_INFO":     True,   # 相机内参

    # --- RealSense 相机 ---
    "RS_RGB":       True,   # 彩色图
    "RS_DEPTH":     False,  # 深度图
    "RS_INFO":      False,   # 相机内参

    # --- 机器人本体 (🔥 已拆分夹爪) ---
    "LEFT_ARM":     True,   # 左臂位姿 (Pose)
    "LEFT_GRIPPER": True,   # 左夹爪 (Gripper)
    
    "RIGHT_ARM":    False,  # 右臂位姿 (Pose)
    "RIGHT_GRIPPER":False,  # 右夹爪 (Gripper)
    
    "HEAD":         False,  # 头部
}

# ==============================================================================
# 🛠️ 话题构建逻辑 (自动生成)
# ==============================================================================
TOPICS = []
CHECK_LIST = []

# 1. ZED
if RECORD_CONFIG["ZED_RGB"]:
    t = "/zed/zed_node/rgb/color/rect/image/compressed"
    TOPICS.append(t)
    CHECK_LIST.append(("ZED RGB", CompressedImage, t))

if RECORD_CONFIG["ZED_DEPTH"]:
    t = "/zed/zed_node/depth/depth_registered/compressedDepth"
    TOPICS.append(t)
    CHECK_LIST.append(("ZED Depth", CompressedImage, t))

if RECORD_CONFIG["ZED_INFO"]:
    t = "/zed/zed_node/depth/camera_info"
    TOPICS.append(t)
    CHECK_LIST.append(("ZED Info", CameraInfo, t))

# 2. RealSense
if RECORD_CONFIG["RS_RGB"]:
    t = "/camera/camera/color/image_rect_raw/compressed"
    TOPICS.append(t)
    CHECK_LIST.append(("RS RGB", CompressedImage, t))

if RECORD_CONFIG["RS_DEPTH"]:
    t = "/camera/camera/aligned_depth_to_color/image_raw/compressedDepth"
    TOPICS.append(t)
    CHECK_LIST.append(("RS Depth", CompressedImage, t))

if RECORD_CONFIG["RS_INFO"]:
    t = "/camera/camera/aligned_depth_to_color/camera_info"
    TOPICS.append(t)
    CHECK_LIST.append(("RS Info", CameraInfo, t))

# 3. Robot (🔥 逻辑已更新：夹爪独立)
# --- 左侧 ---
if RECORD_CONFIG["LEFT_ARM"]:
    t = "/motion_control/pose_ee_arm_left"
    TOPICS.append(t)
    CHECK_LIST.append(("L-Arm Pose", PoseStamped, t))

if RECORD_CONFIG["LEFT_GRIPPER"]:
    t = "/hdas/feedback_gripper_left"
    TOPICS.append(t)
    CHECK_LIST.append(("L-Gripper", JointState, t))

# --- 右侧 ---
if RECORD_CONFIG["RIGHT_ARM"]:
    t = "/motion_control/pose_ee_arm_right"
    TOPICS.append(t)
    CHECK_LIST.append(("R-Arm Pose", PoseStamped, t))

if RECORD_CONFIG["RIGHT_GRIPPER"]:
    t = "/hdas/feedback_gripper_right"
    TOPICS.append(t)
    CHECK_LIST.append(("R-Gripper", JointState, t))

# --- 头部 ---
if RECORD_CONFIG["HEAD"]:
    t = "/head/joint_states"
    TOPICS.append(t)
    CHECK_LIST.append(("Head Joint", JointState, t))

# ==============================================================================
# 🤖 机器人坐标配置
# ==============================================================================
ARM_JOINT_NAMES = ['left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3', 
                   'left_arm_joint4', 'left_arm_joint5', 'left_arm_joint6', 'left_arm_joint7']
GRIPPER_JOINT_NAME = ['R1PRO_left_gripper_joint']

POS_GLOBAL_HOME = [-0.043829, 0.128936, -1.075957, -1.338723, 1.343617, 0.484893, 1.055106]
POS_GLOBAL_LIFT = [-0.174468, 0.000425, -0.907872, -1.383191, 0.747446, 0.304255, 1.008510]
POS_GLOBAL_DROP = [-0.510425, -0.114468, -1.334042, -0.959787, 0.639574, 0.161276, 0.379361]

GRIPPER_OPEN = [100.0]
GRIPPER_CLOSE = [0.0]

TASK_DATABASE = {
    'Left': {
        'Home': [0.092127, 0.281276, -1.066170, -1.334042, 0.760212, -0.022553, 0.773191],
        'Tasks': {
            1: [-0.028085, 0.157872, -0.934894, -1.143404, 0.716809, 0.033830, 0.719362],
            2: [-0.121915, 0.071064, -0.794255, -0.986383, 0.630851, 0.062979, 0.571702],
            3: [-0.266596, 0.021489, -0.769787, -0.827872, 0.662979, 0.070213, 0.511064],
            4: [-0.538936, -0.061064, -0.952766, -0.473191, 0.913191, 0.028511, 0.442553],
        }
    },
    'Middle': {
        'Home': [-0.023191, 0.096383, -1.119149, -1.186596, 0.833617, 0.121064, 0.887447],
        'Tasks': {
            1: [-0.092128, 0.045319, -1.066596, -1.076596, 0.805745, 0.068085, 0.832553],
            2: [-0.251277, -0.008511, -1.077660, -0.899787, 0.883404, 0.017660, 0.743830],
            3: [-0.445319, -0.052553, -1.171489, -0.721915, 1.059787, 0.047660, 0.699787],
            4: [-0.602340, -0.138085, -1.380426, -0.443404, 1.275532, -0.114255, 0.555532],
        }
    },
    'Right': {
        'Home': [-0.185745, -0.001064, -1.378723, -1.176170, 1.115106, 0.076383, 1.114681],
        'Tasks': {
            1: [-0.266809, -0.055106, -1.387021, -1.030213, 1.064255, 0.032979, 1.065106],
            2: [-0.361702, -0.149149, -1.476170, -0.748298, 1.124894, -0.244894, 0.953404],
            3: [-0.460000, -0.170426, -1.356809, -0.594468, 1.126596, -0.192553, 0.677872],
            4: [-0.594043, -0.174255, -1.498723, -0.548085, 1.321064, -0.187660, 0.641915],
        }
    }
}

# ==============================================================================
# 🛠️ 系统逻辑区域
# ==============================================================================

GLOBAL_STATE = {
    'status_text': "INIT",
    'status_color': (255, 255, 255),
    'current_bag': "",
    'user_cmd': None,
    'start_config': None,
    'ctx_cat': 'Init',
    'ctx_task': 0,
    'ctx_ep': 0
}

def signal_handler(sig, frame):
    GLOBAL_STATE['user_cmd'] = 'QUIT'
    print("\n👋 检测到 Ctrl+C, 正在安全退出...")

def kill_process_safely(proc):
    if proc is None: return
    if proc.poll() is not None: return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=3)
    except:
        try: proc.kill(); proc.wait(timeout=1)
        except: pass

class SystemMonitor(Node):
    def __init__(self):
        super().__init__('recorder_monitor')
        qos_best = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)

        self.img_left = None
        self.img_right = None
        self.lock = threading.Lock()
        
        self.last_msg_time = {name: 0.0 for name, _, _ in CHECK_LIST}

        for name, msg_type, topic in CHECK_LIST:
            qos = qos_best if msg_type == CompressedImage else qos_reliable
            self.create_subscription(msg_type, topic, lambda msg, n=name: self.cb(msg, n), qos)

    def cb(self, msg, name):
        self.last_msg_time[name] = time.time()
        try:
            # 仅解码需要在屏幕上显示的 RGB 图像
            if name == "ZED RGB":
                np_arr = np.frombuffer(msg.data, np.uint8)
                decoded = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if decoded is not None and decoded.size > 0:
                    with self.lock:
                        self.img_left = decoded
            elif name == "RS RGB":
                np_arr = np.frombuffer(msg.data, np.uint8)
                decoded = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if decoded is not None and decoded.size > 0:
                    with self.lock:
                        self.img_right = decoded
        except Exception:
            pass

class RobotController(Node):
    def __init__(self):
        super().__init__('robot_controller')
        self.arm_pub = self.create_publisher(JointState, '/motion_target/target_joint_state_arm_left', 10)
        self.grip_pub = self.create_publisher(JointState, '/motion_target/target_position_gripper_left', 10)
        
        self.recording_proc = None
        self.last_bag_name = ""

    def pub_arm(self, pos):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.name = ARM_JOINT_NAMES
        msg.position = list(map(float, pos))
        self.arm_pub.publish(msg)

    def pub_grip(self, pos):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = GRIPPER_JOINT_NAME
        msg.position = pos
        self.grip_pub.publish(msg)

    def wait_interruptible(self, seconds):
        start = time.time()
        while (time.time() - start) < seconds:
            if GLOBAL_STATE['user_cmd'] == 'QUIT': return False
            time.sleep(0.05)
        return True

    def wait_for_user_input(self, target_keys):
        GLOBAL_STATE['user_cmd'] = None 
        while True:
            cmd = GLOBAL_STATE['user_cmd']
            if cmd == 'QUIT': return 'QUIT'
            if cmd in target_keys:
                GLOBAL_STATE['user_cmd'] = None 
                return cmd
            time.sleep(0.05)

    def start_recording(self):
        cat = GLOBAL_STATE['ctx_cat']
        task = GLOBAL_STATE['ctx_task']
        ep = GLOBAL_STATE['ctx_ep']
        bag_name = f"{cat}_Task{task}_Ep{ep:02d}"
        
        GLOBAL_STATE['current_bag'] = bag_name
        self.last_bag_name = bag_name
        
        full_path = os.path.join(SAVE_PATH, bag_name)
        if os.path.exists(full_path): shutil.rmtree(full_path, ignore_errors=True)

        if not TOPICS:
            print("⚠️ 警告：没有选择任何录制话题！请检查配置。")
            return

        cmd = ["ros2", "bag", "record", "-s", "mcap", "-o", bag_name] + TOPICS
        self.recording_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        GLOBAL_STATE['status_text'] = f"REC: {bag_name}"
        GLOBAL_STATE['status_color'] = (0, 0, 255) 
        print(f"\n🔴 [REC START] 正在录制: {bag_name} ...")

    def stop_recording(self):
        if self.recording_proc:
            kill_process_safely(self.recording_proc)
            self.recording_proc = None
            GLOBAL_STATE['status_text'] = "SAVED"
            GLOBAL_STATE['status_color'] = (0, 255, 0)
            print("⏹️ [REC STOP] 录制结束.")
    
    def discard_recording(self):
        if not self.last_bag_name: return
        full_path = os.path.join(SAVE_PATH, self.last_bag_name)
        print(f"🗑️ 正在删除: {self.last_bag_name}")
        if os.path.exists(full_path):
            shutil.rmtree(full_path, ignore_errors=True)
        GLOBAL_STATE['status_text'] = "DISCARDED"

    def run_full_schedule(self):
        if not os.path.exists(SAVE_PATH): os.makedirs(SAVE_PATH)
        os.chdir(SAVE_PATH)

        categories = ['Left', 'Middle', 'Right']
        task_ids = [1, 2, 3, 4]
        
        TOTAL_EPISODES = MAX_EPISODES

        start_cat_idx = 0
        start_task_idx = 0
        start_ep = 1

        if GLOBAL_STATE['start_config']:
            sc, st, se = GLOBAL_STATE['start_config']
            sc = sc.capitalize() 
            if sc in categories: start_cat_idx = categories.index(sc)
            if st in task_ids: start_task_idx = task_ids.index(st)
            start_ep = se
        
        print(f"\n📍 任务起点: {categories[start_cat_idx]} - Task {task_ids[start_task_idx]} - Ep {start_ep}")
        print(f"📋 话题配置: {len(TOPICS)} 个话题已启用")

        for c_idx in range(start_cat_idx, len(categories)):
            cat = categories[c_idx]
            t_start = start_task_idx if c_idx == start_cat_idx else 0
            
            for t_idx in range(t_start, len(task_ids)):
                tid = task_ids[t_idx]
                ep_start = start_ep if (c_idx == start_cat_idx and t_idx == start_task_idx) else 1
                
                GLOBAL_STATE['ctx_cat'] = cat
                GLOBAL_STATE['ctx_task'] = tid
                
                print(f"\n{'='*40}")
                print(f"🌟 进入任务组: 【 {cat} - Task {tid} 】")
                print(f"{'='*40}")
                
                self.pub_arm(POS_GLOBAL_HOME)
                self.pub_grip(GRIPPER_OPEN)
                self.wait_interruptible(2.0)

                current_ep = ep_start
                while current_ep <= TOTAL_EPISODES:
                    GLOBAL_STATE['ctx_ep'] = current_ep
                    
                    info_str = f"{cat}-{tid} Ep:{current_ep}/{TOTAL_EPISODES}"
                    GLOBAL_STATE['status_text'] = f"READY: {info_str} (Press A)"
                    GLOBAL_STATE['status_color'] = (255, 255, 0) 
                    
                    print(f"\rWaiting... [ 当前: {info_str} ] 按 A 开始录制", end="", flush=True)
                    
                    cmd = self.wait_for_user_input(['A'])
                    if cmd == 'QUIT': return

                    self.start_recording()

                    # 动作流程
                    self.pub_arm(TASK_DATABASE[cat]['Home'])
                    self.wait_interruptible(2.0)
                    pick_pos = TASK_DATABASE[cat]['Tasks'][tid]
                    self.pub_arm(pick_pos)
                    self.wait_interruptible(2.5)
                    self.pub_grip(GRIPPER_CLOSE)
                    self.wait_interruptible(1.0)
                    self.pub_arm(POS_GLOBAL_LIFT)
                    self.wait_interruptible(2.5)
                    self.pub_arm(POS_GLOBAL_DROP)
                    self.wait_interruptible(2.5)
                    self.pub_grip(GRIPPER_OPEN)
                    self.wait_interruptible(1.0)
                    self.pub_arm(POS_GLOBAL_HOME)
                    self.wait_interruptible(2.0)

                    self.stop_recording()

                    GLOBAL_STATE['status_text'] = "REVIEW: Save(S) / Drop(D)"
                    GLOBAL_STATE['status_color'] = (255, 0, 255)
                    print(f"\rReview...   [ 当前: {info_str} ] 按 S 保存, 按 D 重录", end="", flush=True)

                    cmd = self.wait_for_user_input(['S', 'D'])
                    if cmd == 'QUIT': return
                    
                    if cmd == 'S':
                        print(f"\n✅ 保存成功: {self.last_bag_name}")
                        if current_ep < TOTAL_EPISODES:
                            next_str = f"{cat}-{tid} Ep:{current_ep + 1}"
                        else:
                            next_str = "本组完成，准备进入下一组"
                        print(f"🔜 下一条任务: {next_str}")
                        current_ep += 1 
                        
                    elif cmd == 'D':
                        self.discard_recording()
                        print(f"\n❌ 已丢弃. 准备重录 Ep:{current_ep}")
                        time.sleep(0.5)

# ==============================================================================
# 🖥️ GUI 绘制函数 (V14: 固定分辨率画布)
# ==============================================================================
def draw_gui(monitor):
    with monitor.lock:
        if monitor.img_left is None:
            img_l = np.zeros((360, 640, 3), dtype=np.uint8)
        else:
            img_l = monitor.img_left.copy()
        
        if monitor.img_right is None:
            img_r = np.zeros((360, 640, 3), dtype=np.uint8)
        else:
            img_r = monitor.img_right.copy()

    # 1. 拼接左右图
    if img_l.size == 0 or img_r.size == 0: return 255

    h, w = img_l.shape[:2]
    if img_r.shape[0] != h:
        if img_r.shape[0] > 0:
            scale = h / img_r.shape[0]
            img_r = cv2.resize(img_r, (int(img_r.shape[1]*scale), h))
        else: img_r = np.zeros((h, w, 3), dtype=np.uint8)

    camera_combined = np.hstack((img_l, img_r))
    
    # 2. 计算缩放比例 (保持长宽比，适应目标窗口)
    cam_h, cam_w = camera_combined.shape[:2]
    scale_w = DISPLAY_WIDTH / cam_w
    scale_h = DISPLAY_HEIGHT / cam_h
    scale = min(scale_w, scale_h) # 取较小值，确保完全放入窗口
    
    new_w = int(cam_w * scale)
    new_h = int(cam_h * scale)
    camera_resized = cv2.resize(camera_combined, (new_w, new_h))

    # 3. 创建画布 (Canvas)
    # 计算文字列表需要的最小高度，防止窗口设太小导致文字切断
    text_list_height = 80 + (len(CHECK_LIST) * 30) + 40
    final_h = max(DISPLAY_HEIGHT, text_list_height) # 如果设置的高度不够放文字，自动拉长
    
    canvas = np.zeros((final_h, DISPLAY_WIDTH, 3), dtype=np.uint8)

    # 4. 把相机画面贴到画布上
    canvas[0:new_h, 0:new_w] = camera_resized

    # 5. 绘制 UI (文字和半透明背景)
    cv2.rectangle(canvas, (0, 0), (DISPLAY_WIDTH, 60), (50, 50, 50), -1)
    disp_text = GLOBAL_STATE['status_text']
    cv2.putText(canvas, f"SYS: {disp_text}", (20, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, GLOBAL_STATE['status_color'], 2)

    # 左侧健康检查面板
    panel_y = 80
    panel_w = 320
    panel_h = (len(CHECK_LIST) * 30) + 20
    
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, panel_y), (10 + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    alpha = 0.7 # 透明度
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    
    now = time.time()
    for i, (name, _, _) in enumerate(CHECK_LIST):
        last_t = monitor.last_msg_time[name]
        is_ok = (now - last_t) < 1.0
        
        color = (0, 255, 0) if is_ok else (0, 0, 255) # 绿 / 红
        status_str = "[OK]" if is_ok else "[NO]"
        
        y_pos = panel_y + 35 + (i * 30)
        
        cv2.putText(canvas, f"{status_str} {name}", (20, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Task Collector", canvas)
    return cv2.waitKey(1) & 0xFF

# ==============================================================================
# 🚀 主程序
# ==============================================================================

def parse_input():
    print("\n" + "="*50)
    print("🎯 请输入开始位置 (例如: left 1/50)")
    print("   默认回车 -> left 1/1")
    print("==================================================")
    try:
        user_in = input("Input > ").strip().lower()
        if not user_in:
            return ('left', 1, 1)
        
        parts = user_in.split()
        cat = parts[0]
        
        if '/' in parts[1]:
            task_str, ep_str = parts[1].split('/')
        else:
            task_str = parts[1]
            ep_str = "1"
            
        return (cat, int(task_str), int(ep_str))
    except Exception as e:
        print(f"⚠️ 输入格式错误 ({e})，使用默认值: left 1/1")
        time.sleep(2)
        return ('left', 1, 1)

def main():
    start_conf = parse_input()
    GLOBAL_STATE['start_config'] = start_conf
    
    signal.signal(signal.SIGINT, signal_handler)

    rclpy.init()
    
    executor = SingleThreadedExecutor()
    monitor = SystemMonitor()
    controller = RobotController()
    
    executor.add_node(monitor)
    executor.add_node(controller)
    
    t_spin = threading.Thread(target=executor.spin, daemon=True)
    t_spin.start()

    t_task = threading.Thread(target=controller.run_full_schedule, daemon=True)
    t_task.start()

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)

    print("\n✅ 系统就绪！")
    print("[A] 开始录制 | [S] 保存 | [D] 丢弃重录 | [Q] 退出")

    try:
        while True:
            if GLOBAL_STATE['user_cmd'] == 'QUIT': break
            
            key_cv = draw_gui(monitor)
            key_term = None
            if select.select([sys.stdin], [], [], 0)[0]:
                key_term = sys.stdin.read(1)

            key = chr(key_cv).upper() if key_cv != 255 else (key_term.upper() if key_term else None)

            if key:
                if key == 'Q':
                    GLOBAL_STATE['user_cmd'] = 'QUIT'
                    break
                else:
                    GLOBAL_STATE['user_cmd'] = key
            
            time.sleep(0.03)

    except Exception as e:
        print(f"Error: {e}")
    finally:
        if controller.recording_proc: kill_process_safely(controller.recording_proc)
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        os.system('stty sane')
        cv2.destroyAllWindows()
        try: executor.shutdown()
        except: pass
        if rclpy.ok(): rclpy.shutdown()
        print("👋 再见！")

if __name__ == "__main__":
    main()