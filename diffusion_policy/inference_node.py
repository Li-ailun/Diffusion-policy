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

# 引入官方的高精度睡眠工具
from diffusion_policy.common.precise_sleep import precise_sleep
# 🔥 [新增] 引入官方观测处理函数 (自动 Resize, Crop, Normalize)
from diffusion_policy.common.real_inference_util import get_real_obs_dict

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


# 3. 图像解码开关
IS_COMPRESSED_IMAGE = True    

# 4. DDIM 加速
USE_DDIM = True  
DDIM_STEPS = 15  

# 5. 🛡️ 安全限制参数 (电子围栏 - 10维)
LIMIT_X_MIN = -0.1  
LIMIT_Y_MAX = 0.6   
#单位：弧度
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
        # ⚠️ 确保这里和 ros_agent.py 一致 (使用 IPC)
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

        # --- 3. 初始化缓冲区 ---
        self.n_obs_steps = self.cfg.n_obs_steps
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        self.obs_image_second_deque = collections.deque(maxlen=self.n_obs_steps)
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 模型就绪! 双目视觉 + 10自由度控制")

    def decode_image(self, img_bytes):
        """
        🔥 [修改] 仅解码，不进行 Resize/Normalize。
        返回 RGB 格式的原始分辨率图像 (H, W, C) uint8
        """
        if img_bytes is None: return None
        np_arr = np.frombuffer(img_bytes, np.uint8)
        
        if IS_COMPRESSED_IMAGE:
            # imdecode 默认返回 BGR
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None: return None
        else:
            try:
                # 如果是 Raw bytes，需要根据你相机的原始分辨率 reshape
                # 例如 Zed 可能不是 480x848，请根据实际情况调整
                # 这里假设传入的是已经编码过的 CompressedImage，通常走上面那个分支
                img = np_arr.reshape((480, 848, 3)) 
            except ValueError: return None
        
        # ⚠️ 关键：转为 RGB。官方 get_real_obs_dict 默认不做颜色转换，所以这里要先转好。
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_observation(self):
        """
        🔥 [修改] 使用官方 get_real_obs_dict 进行标准化处理
        """
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj()
        if data is None:
            return None, None, None
        
        # 1. 解码出原始图像 (Raw RGB, uint8)
        raw_img1 = self.decode_image(data['img'])
        if raw_img1 is None: return None, None, None

        if 'img_second' not in data:
            print("❌ 错误: ZMQ 数据中缺少 'img_second'")
            return None, None, None
            
        raw_img2 = self.decode_image(data['img_second'])
        if raw_img2 is None: return None, None, None
        
        raw_pose = data['pose'] # 10维向量

        # 2. 构造符合官方函数要求的字典
        # ⚠️ 必须增加时间维度 T=1: (H,W,C) -> (1,H,W,C)
        env_obs = {
            'image': raw_img1[None, ...], 
            'image_second': raw_img2[None, ...],
            'agent_pos': raw_pose[None, ...]
        }

        # 3. ✨ 调用官方函数一键处理 ✨
        # 它会自动读取 self.cfg.task.shape_meta 来决定缩放到多少 (比如 96x96)
        # 并自动完成归一化 (/255.0) 和通道变换 (HWC->CHW)
        obs_dict = get_real_obs_dict(
            env_obs=env_obs, 
            shape_meta=self.cfg.task.shape_meta
        )

        # 4. 取出处理好的数据 (移除时间维度)
        # img1 已经是 (C, H, W) float32
        img1 = obs_dict['image'][0]
        img2 = obs_dict['image_second'][0]
        pose = obs_dict['agent_pos'][0]
        
        return img1, img2, pose 

    def send_action(self, action):
        """发送 10维 动作 (逻辑不变)"""
        # === 🛡️ 安全检查 (逻辑保持不变) ===
        if action[0] < LIMIT_X_MIN or action[1] > LIMIT_Y_MAX:
            # print(f"🛑 手臂拦截: {action[:2]}")
            return

        if len(action) >= 9:
            head_yaw, head_pitch = action[7], action[8]
            if abs(head_yaw) > LIMIT_HEAD_YAW: return
            if head_pitch < LIMIT_HEAD_PITCH_UP or head_pitch > LIMIT_HEAD_PITCH_DOWN: return

        if len(action) >= 10:
            gripper_val = action[9]
            action[9] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, gripper_val))

        try:
           msg = b"ACTION" + pickle.dumps(action)
           self.socket.send(msg)
           self.socket.recv() # 等待 OK
        except Exception as e:
            print(f"❌ 发送动作错误: {e}")

    def run(self):
        print("🔄 进入双目 10-DOF 推理循环 (高精度模式)...")

        dt = 1.0 / CONTROL_RATE
        t_start = time.monotonic()
        
        while True:
            t_end = t_start + dt
            self.loop_count += 1 

            # 1. 获取数据 (已通过官方函数处理)
            img1, img2, pose = self.get_observation()
            
            if img1 is None:
                if self.loop_count % 20 == 0: print("⏳ 等待完整 ROS 数据...")
                time.sleep(0.1) 
                t_start = time.monotonic() 
                continue
            
            # 2. 填充缓冲区
            # 注意：get_observation 返回的已经是 Tensor 友好的 numpy 格式
            if len(self.obs_image_deque) == 0:
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img1)
                    self.obs_image_second_deque.append(img2)
                    self.obs_state_deque.append(pose)
            else:
                self.obs_image_deque.append(img1)
                self.obs_image_second_deque.append(img2)
                self.obs_state_deque.append(pose)
            
            # 3. 推理
            if len(self.action_queue) == 0:
                # 构造输入字典
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'image_second': torch.from_numpy(np.stack(self.obs_image_second_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                
                try:
                    with torch.no_grad():
                        action_dict = self.policy.predict_action(obs_dict)
                except RuntimeError as e:
                    print(f"❌ 推理错误: {e}")
                    time.sleep(1)
                    continue
                
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                
                for i in range(EXEC_STEPS):
                    self.action_queue.append(pred[i])

            # 4. 执行
            action = self.action_queue.popleft()
            self.send_action(action)
            
            if self.loop_count % 10 == 0:
                print(f"✅ [Step {self.loop_count}] Arm:{action[:3]} | Dual-Cam Active")

            # === 时间控制 ===
            t_now = time.monotonic()
            remaining_time = t_end - t_now

            if remaining_time > 0:
                precise_sleep(remaining_time)
            else:
                if remaining_time < -0.02: 
                    print(f"⚠️ 警告: 循环超时 {abs(remaining_time)*1000:.1f}ms")

            t_start = t_end

if __name__ == "__main__":
    client = InferenceClient()
    client.run()