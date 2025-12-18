#十维
#4路输入 (一维头部图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)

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

# DDIM 调度器
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# ==============================================================================
# 用户配置区域 (USER CONFIG)
# ==============================================================================

# 1. 模型路径 
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/YOUR_NEW_TRAINING_FOLDER/checkpoints/best.ckpt'

# 2. 控制参数
MAX_STEPS = 16   
EXEC_STEPS = 8   
CONTROL_RATE = 10.0 
IMG_SIZE = (96, 96) 
ZMQ_PORT = 6666  

# 3. 图像解码开关
IS_COMPRESSED_IMAGE = True    

# 4. DDIM 加速
USE_DDIM = True  
DDIM_STEPS = 15  

# 5. 🛡️ 安全限制参数 (电子围栏)
# -----------------------------------------------------
# [0-6] 机械臂限制
LIMIT_X_MIN = -0.1  
LIMIT_Y_MAX = 0.6   

# [7-8] 头部限制 (弧度)
LIMIT_HEAD_YAW   = 1.6   # +/- 90度
LIMIT_HEAD_PITCH_UP = -0.35 
LIMIT_HEAD_PITCH_DOWN = 1.4 

# [9] 🔥 夹爪限制 (根据您的训练数据范围设置)
# 如果您训练时归一化到了 0~1，这里就填 0~1
# 如果是物理距离 (米)，可能是 0.0 ~ 0.08
LIMIT_GRIPPER_MIN = -0.1 # 稍微放宽一点，允许模型输出微小的负数 (闭合)
LIMIT_GRIPPER_MAX = 1.1  # 稍微放宽一点 (张开)
# =============================================================================

class InferenceClient:
    def __init__(self):
        self.loop_count = 0 
        
        # --- 1. ZMQ 初始化 ---
        print("🔌 正在连接 ROS Bridge (ros_agent.py)...")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ) 
        self.socket.connect(f"tcp://localhost:{ZMQ_PORT}")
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
        else:
            print(f"🐢 使用默认调度器 (DDPM).")

        # --- 3. 初始化缓冲区 ---
        self.n_obs_steps = self.cfg.n_obs_steps
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 模型就绪! 10自由度全功能版")

    def get_observation(self):
        """获取数据: Img + 10维 Pose"""
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj()
        if data is None:
            return None, None
        
        # --- 图像处理 ---
        np_arr = np.frombuffer(data['img'], np.uint8)
        
        if IS_COMPRESSED_IMAGE:
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None: return None, None
        else:
            try:
                img = np_arr.reshape((480, 848, 3)) 
            except ValueError: return None, None
        
        try:
           img = cv2.resize(img, IMG_SIZE)
           img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
           img = np.moveaxis(img, -1, 0) 
           img = img.astype(np.float32) / 255.0
        except Exception: return None, None
        
        # 返回: img, 10维 pose
        return img, data['pose'] 

    def send_action(self, action):
        """发送 10维 动作"""
        
        # === 🛡️ 1. 机械臂安全检查 [0-6] ===
        if action[0] < LIMIT_X_MIN:
            print(f"🛑 手臂拦截: X={action[0]:.3f} (Too Close)")
            return
        if action[1] > LIMIT_Y_MAX:
            print(f"🛑 手臂拦截: Y={action[1]:.3f} (Too Far)")
            return

        # === 🛡️ 2. 头部安全检查 [7-8] ===
        if len(action) >= 9:
            head_yaw = action[7]
            head_pitch = action[8]
            
            if abs(head_yaw) > LIMIT_HEAD_YAW:
                print(f"🛑 头部拦截: Yaw={head_yaw:.2f}")
                return
            if head_pitch < LIMIT_HEAD_PITCH_UP or head_pitch > LIMIT_HEAD_PITCH_DOWN:
                print(f"🛑 头部拦截: Pitch={head_pitch:.2f}")
                return

        # === 🛡️ 3. 🔥 夹爪安全检查 [9] ===
        if len(action) >= 10:
            gripper_val = action[9]
            
            # 简单的范围检查，防止模型输出 100 这样的离谱值
            if gripper_val < LIMIT_GRIPPER_MIN or gripper_val > LIMIT_GRIPPER_MAX:
                print(f"🛑 夹爪拦截: Val={gripper_val:.2f} (Out of limit)")
                # 这里可以选择 return 拦截，也可以选择 clamp 截断
                # 为了安全，我们选择截断成合法值继续执行
                action[9] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, gripper_val))

        try:
           msg = b"ACTION" + pickle.dumps(action)
           self.socket.send(msg)
           self.socket.recv() # 等待 OK
        except Exception as e:
            print(f"❌ 发送动作错误: {e}")

    def run(self):
        print("🔄 进入 10-DOF 推理循环...")
        
        while True:
            self.loop_count += 1 

            img, pose = self.get_observation()
            if img is None:
                if self.loop_count % 20 == 0: print("⏳ 等待 ROS 数据...")
                time.sleep(0.1)
                continue
            
            # 🔥 检查维度: 确保是 10 维 (7 arm + 2 head + 1 gripper)
            if self.loop_count == 1:
                print(f"🔍 输入 Pose 形状: {pose.shape} (预期: (10,))")
                if pose.shape[0] != 10:
                    print(f"⚠️ 警告: 接收到的 Pose 维度为 {pose.shape[0]}，但代码期望 10！")

            if len(self.obs_image_deque) == 0:
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img)
                    self.obs_state_deque.append(pose)
            else:
                self.obs_image_deque.append(img)
                self.obs_state_deque.append(pose)
            
            if len(self.action_queue) == 0:
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                
                try:
                    with torch.no_grad():
                        action_dict = self.policy.predict_action(obs_dict)
                except RuntimeError as e:
                    print(f"❌ 推理崩溃: {e}")
                    print("💡 可能原因: 模型是旧的9维模型，但输入是10维数据。请重新训练！")
                    time.sleep(1)
                    continue
                
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                
                for i in range(EXEC_STEPS):
                    self.action_queue.append(pred[i])

            action = self.action_queue.popleft()
            self.send_action(action)
            
            if self.loop_count % 10 == 0:
                # 打印 Arm(3) + Head(2) + Gripper(1)
                gripper_info = f", Grip: {action[9]:.2f}" if len(action) >= 10 else ""
                print(f"✅ [Step {self.loop_count}] Arm:{action[:3]} | Head:{action[7]:.1f},{action[8]:.1f}{gripper_info}")

            time.sleep(0.1)

if __name__ == "__main__":
    client = InferenceClient()
    client.run()













