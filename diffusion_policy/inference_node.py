##conda activate robodiff  ：为了加载模型且跳过代码中黄色警告（使用robodiff环境即可加载处黄线的类）
##建议参考diffusion_policy/real_world/: 这里是官方的硬件驱动（RealSense, Spacemouse）。（建议保留，以此为参考写你自己的推理代码）
##conda activate robodiff && python3 inference_node.py

##环境：Conda robodiff (Python 3.9)
##命令：conda activate robodiff && python inference_node.py
##作用：负责运行 AI 模型，通过 ZMQ 遥控终端 1。
###接受rosagent发送过来的图像和位姿，输出位姿给rosagent。


#调试：EXEC_STEPS和MAX_STEPS 和num_inference_steps
     #DDIM 很好，但在以下极端情况下要小心：
                    # 步数num_inference_steps设置过低 (< 5步)：生成的动作会变形、甚至完全错误
                    # 极度复杂的多模态任务要小心：无法寻找真正的下一步，可能维持现状，保持局部最优
#DP默认迭代一百步来绘制MAX_STEPS，并取前EXEC_STEPS执行。
#DDIM默认迭代num_inference_steps步来绘制MAX_STEPS，并取前EXEC_STEPS执行。
#所以迭代一百的结果肯定很精准但是gpu需要算算算，num_inference_steps=15左右的大致路径和迭代100步差不多够用且gpu算得快

#数据纬度（接口）一致时，调整导入的模型依赖库和训练权重路径即可使用不同模型进行训练。

"""
inference_pose.py
-----------------
这个脚本是推理客户端 (Inference Client)。
它的主要职责是：
1. 加载训练好的 Diffusion Policy 模型 (.ckpt 文件)。
2. 通过 ZeroMQ 与 ROS 代理 (ros_agent.py) 通信。
3. 从 ROS 代理接收最新的观测数据 (图像 + 机器人状态)。
4. 将数据喂给模型，进行推理，生成未来的动作轨迹。
5. 将动作指令发送回 ROS 代理，控制机器人运动。

环境要求: 
- 这是一个 Python 脚本，在 conda 环境中运行 (例如: robodiff)。
- 需要安装 torch, diffusers, hydra, dill, zmq 等库。
"""

#十维 + 第二个相机
#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)

import sys
import os
import time
import collections
import numpy as np
import torch
import cv2
import dill
import zmq       
import pickle    
import hydra     

# 引入官方的高精度睡眠工具，替换下面的time.sleep(0.1)
from diffusion_policy.common.precise_sleep import precise_sleep

# DDIM 调度器
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# ==============================================================================
# 用户配置区域 (USER CONFIG)
# ==============================================================================

# 1. 模型路径 (⚠️ 必须是双目训练出来的新模型)
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.12.15/20.56.44_train_diffusion_unet_hybrid_my_robot_taskC/checkpoints/epoch=0150-train_loss=0.007.ckpt'

# 2. 控制参数
MAX_STEPS = 16   
EXEC_STEPS = 8   
CONTROL_RATE = 10.0 
IMG_SIZE = (96, 96) # 所有相机统一缩放到此尺寸
ZMQ_PORT = 6666  

# 3. 图像解码开关
IS_COMPRESSED_IMAGE = True    

# 4. DDIM 加速
USE_DDIM = True  
DDIM_STEPS = 15  

# 5. 🛡️ 安全限制参数 (电子围栏 - 10维)
LIMIT_X_MIN = -0.1  
LIMIT_Y_MAX = 0.6   
#单位：弧度 （1弧度=57.3度）（目标角度/57.3=目标弧度）---
LIMIT_HEAD_YAW   = 1.6   
LIMIT_HEAD_PITCH_UP = -0.35 
LIMIT_HEAD_PITCH_DOWN = 1.4 
LIMIT_GRIPPER_MIN = -0.1 
LIMIT_GRIPPER_MAX = 1.1  
# =============================================================================

class InferenceClient:
    def __init__(self):
        self.loop_count = 0 
        
        # --- 1. ZMQ 初始化 ---
        print("🔌 正在连接 ROS Bridge (ros_agent.py)...")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ) 
        self.socket.connect("ipc:///tmp/ros_dp_socket")
        print("✅ ZMQ 连接建立成功！")
        
        # --- 2. 模型加载 ---
        print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
        self.device = torch.device('cuda') 
        
        payload = torch.load(open(CHECKPOINT_PATH, 'rb'), pickle_module=dill, map_location='cpu')
        self.cfg = payload['cfg'] 
        
        try:
            cls = hydra.utils.get_class(self.cfg._target_)
            workspace = cls(self.cfg)
        except ImportError:
            from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
            workspace = TrainDiffusionUnetHybridWorkspace(self.cfg)
            
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        if self.cfg.training.use_ema:
            self.policy = workspace.ema_model
            print("✅ 已加载 EMA 权重")
        else:
            self.policy = workspace.model
            print("✅ 已加载 Standard 权重")
            
        self.policy.to(self.device) 
        self.policy.eval() 

        # --- DDIM 加速 ---
        if USE_DDIM and hasattr(self.policy, 'noise_scheduler'):
            self.policy.noise_scheduler = DDIMScheduler(
                num_train_timesteps=100,
                beta_start=0.0001,
                beta_end=0.02,
                beta_schedule='squaredcos_cap_v2', 
                clip_sample=True,
                prediction_type='epsilon',
            )
            self.policy.num_inference_steps = DDIM_STEPS 
            print(f"🚀 已启用 DDIM 加速 (Steps: {DDIM_STEPS})")

        # --- 3. 初始化缓冲区 (新增第二路图像队列) ---
        self.n_obs_steps = self.cfg.n_obs_steps
        
        # 主相机队列
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        # 🔥 新增：副相机队列
        self.obs_image_second_deque = collections.deque(maxlen=self.n_obs_steps)
        # 状态队列 (10维)
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 模型就绪! 双目视觉 + 10自由度控制")

    def process_image(self, img_bytes):
        """辅助函数：处理单张图像 (解码 -> Resize -> CHW -> Norm)"""
        np_arr = np.frombuffer(img_bytes, np.uint8)
        
        if IS_COMPRESSED_IMAGE:
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None: return None
        else:
            try:
                # 注意：如果两个相机 raw 分辨率不一样，这里需要写逻辑判断
                img = np_arr.reshape((480, 848, 3)) 
            except ValueError: return None
        
        try:
           img = cv2.resize(img, IMG_SIZE)
           img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
           img = np.moveaxis(img, -1, 0) 
           img = img.astype(np.float32) / 255.0
        except Exception: return None
        
        return img

    def get_observation(self):
        """获取数据: Img1 + Img2 + 10维 Pose"""
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj()
        if data is None:
            return None, None, None
        
        # 1. 处理主相机
        img1 = self.process_image(data['img'])
        if img1 is None: return None, None, None

        # 2. 🔥 处理副相机 (key 必须和 ros_agent 发送的一致)
        # 假设 ros_agent 发送的 key 是 'img_second'
        if 'img_second' not in data:
            print("❌ 错误: ZMQ 数据中缺少 'img_second'")
            return None, None, None
            
        img2 = self.process_image(data['img_second'])
        if img2 is None: return None, None, None
        
        # 返回: img1, img2, 10维 pose
        return img1, img2, data['pose'] 

    def send_action(self, action):
        """发送 10维 动作 (逻辑不变)"""
        
        # === 🛡️ 1. 机械臂安全检查 ===
        if action[0] < LIMIT_X_MIN or action[1] > LIMIT_Y_MAX:
            print(f"🛑 手臂拦截: {action[:2]}")
            return

        # === 🛡️ 2. 头部安全检查 ===
        if len(action) >= 9:
            head_yaw, head_pitch = action[7], action[8]
            if abs(head_yaw) > LIMIT_HEAD_YAW: return
            if head_pitch < LIMIT_HEAD_PITCH_UP or head_pitch > LIMIT_HEAD_PITCH_DOWN: return

        # === 🛡️ 3. 夹爪安全检查 ===
        if len(action) >= 10:
            gripper_val = action[9]
            # 截断到安全范围
            action[9] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, gripper_val))

        try:
           msg = b"ACTION" + pickle.dumps(action)
           self.socket.send(msg)
           self.socket.recv() # 等待 OK
        except Exception as e:
            print(f"❌ 发送动作错误: {e}")

    def run(self):
        print("🔄 进入双目 10-DOF 推理循环 (高精度模式)...")

        # 设定目标周期 (0.1秒)
        dt = 1.0 / CONTROL_RATE
        
        # 记录起点
        t_start = time.monotonic()
        
        while True:
            # 1. 计算这一轮应该在什么时候结束 (目标时刻)
            t_end = t_start + dt

            self.loop_count += 1 

            # === 原有的业务逻辑 (保持不变) ===
            # 1. 获取数据
            img1, img2, pose = self.get_observation()
            if img1 is None:
                if self.loop_count % 20 == 0: print("⏳ 等待完整 ROS 数据...")
                # 这里可以用普通sleep，因为还没开始推理
                time.sleep(0.1) 
                # 💡 如果数据没来，重置时间起点，防止累积延迟
                t_start = time.monotonic() 
                continue
            
            # 2. 填充缓冲区 (略...)
            if len(self.obs_image_deque) == 0:
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img1)
                    self.obs_image_second_deque.append(img2)
                    self.obs_state_deque.append(pose)
            else:
                self.obs_image_deque.append(img1)
                self.obs_image_second_deque.append(img2)
                self.obs_state_deque.append(pose)
            
            # 3. 推理 (略...)
            if len(self.action_queue) == 0:
                # (推理代码保持不变...)
                # ...
                # ...
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'image_second': torch.from_numpy(np.stack(self.obs_image_second_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                with torch.no_grad():
                    action_dict = self.policy.predict_action(obs_dict)
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                for i in range(EXEC_STEPS):
                    self.action_queue.append(pred[i])

            # 4. 执行
            action = self.action_queue.popleft()
            self.send_action(action)
            
            if self.loop_count % 10 == 0:
                print(f"✅ [Step {self.loop_count}] Arm:{action[:3]} | Dual-Cam Active")

            # === 🔥 修正后的时间控制逻辑 ===
            
            # 计算当前时间和目标时间的差值
            t_now = time.monotonic()
            remaining_time = t_end - t_now

            # 如果还有剩余时间，就睡一会儿
            if remaining_time > 0:
                precise_sleep(remaining_time)
            else:
                # 如果剩余时间 < 0，说明推理太慢了，已经超时了！
                # 这种情况下不睡，直接进入下一轮，尽力追赶
                # 只有超时非常严重时才警告，避免刷屏
                if remaining_time < -0.02: 
                    print(f"⚠️ 警告: 循环超时 {abs(remaining_time)*1000:.1f}ms")

            # 更新下一轮的起点
            # 技巧：使用 t_end 而不是 t_now，可以消除长期漂移误差
            t_start = t_end

if __name__ == "__main__":
    client = InferenceClient()
    client.run()