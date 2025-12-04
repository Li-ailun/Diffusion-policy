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

import sys
import os
import time
import collections
import numpy as np
import torch
import cv2
import dill
import zmq       # ZeroMQ 库，用于跨进程通信
import pickle    # 用于序列化 numpy 数组和 Python 对象
import hydra     # 用于动态加载模型配置

# ==========================================================
#DDPM (100步)：像是一个谨慎的盲人。他每次只敢迈出一小步（1步），小心翼翼地去噪。虽然走得很稳，但要走 100 步才能到终点。
#DDIM (15步)：像是一个视力很好的跳远运动员。他利用数学公式（隐式采样），看准了方向，一步能跨过盲人的 6-7 步。他只需要跳 15 次就能到达同样的终点。
# ==========================================================
# ==========================================================
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
# ==========================================================
# ==========================================================
#不需要重新训练模型
# ==========================================================


# Diffusion Policy Imports (训练框架的核心组件)
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# ==============================================================================
# 用户配置区域 (USER CONFIG)
# ==============================================================================
# 1. 模型路径
# 指向训练好的 .ckpt 文件。
# #直接右键目标ckpt复制路径即可
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.11.29/19.08.44_train_diffusion_unet_hybrid_my_robot_taskA/checkpoints/epoch=0200-train_loss=0.006.ckpt'

# 2. Topic 配置 (清晰思路，实际通讯通过 ZMQ 代理，本脚不负责订阅话题和发布话题)
# TOPIC_IMG_SUB = '/hdas/camera_head/left_raw/image_raw_color/compressed'
TOPIC_IMG_SUB = '/camera/camera/color/image_rect_raw' # 图像话题 (Raw Image)
TOPIC_STATE_SUB = '/motion_control/pose_ee_arm_left'  # 当前位姿反馈话题
TOPIC_ACTION_PUB = '/motion_target/target_pose_arm_left' # 目标位姿指令话题

# 3. 控制参数
MAX_STEPS = 16   # 模型预测视界 (Prediction Horizon)  # 模型一次预测未来 16 步
EXEC_STEPS = 8   # 执行视界 (Execution Horizon)：执行前 8 步后重新规划  #闭眼睛走几步再睁眼，模型虽然一次想好了未来 16 步怎么走（MAX_STEPS），但我们只采纳前 8 步。
CONTROL_RATE = 10.0 # 控制频率 (Hz)，决定 time.sleep(0.1) #每秒 10 次指令
IMG_SIZE = (96, 96) # 图像输入尺寸，必须与训练时的配置完全一致
ZMQ_PORT = 6666  # ZMQ 端口，必须与 ros_agent.py 一致


##==============================================================================
##==============================================================================
# 4. 🔥 图像解码开关 🔥
# True: 代理发送的是 CompressedImage (JPEG bytes)
# False: 代理发送的是 Raw Image (原始像素 bytes)  #（代码中分辨率必须和话题完全一致）
IS_COMPRESSED_IMAGE = False     
##==============================================================================
##==============================================================================


# 5. 🛡️ 安全限制参数 (电子围栏)
LIMIT_X_MIN = -0.1  # 最小 X 坐标 (小于此值视为太近，不执行)
LIMIT_Y_MAX = 0.6  # 最大 Y 值 (大于此值视为太远，不执行)
# ==============================================================================

class InferenceClient:
    def __init__(self):
        # 🔥 循环计数器，初始化全局计数器
        self.loop_count = 0
        # --- 1. ZMQ 初始化 ---
        print("🔌 正在连接 ROS Bridge...")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ) # REQ (请求) 模式
        self.socket.connect(f"tcp://localhost:{ZMQ_PORT}")
        print("✅ 连接建立成功！")
        
        # --- 2. 模型加载 (Model Loading) ---
        print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
        self.device = torch.device('cuda') # 强制使用 GPU
        
        # 使用 dill 加载 Checkpoint 文件，获取配置和权重
        payload = torch.load(open(CHECKPOINT_PATH, 'rb'), pickle_module=dill, map_location='cpu')
        self.cfg = payload['cfg']
        
        # 实例化正确的工作空间类 (关键修复，解决 KeyError)
        try:
            cls = hydra.utils.get_class(self.cfg._target_)
            workspace = cls(self.cfg)
        except ImportError:
            # 容错处理 (如果找不到 TrainDiffusionUnetHybridWorkspace)
            from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
            workspace = TrainDiffusionUnetHybridWorkspace(self.cfg)
            
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # 提取策略 (优先使用 EMA 权重，以保证动作平滑性)
        if self.cfg.training.use_ema:
            self.policy = workspace.ema_model
            print("✅ 已加载 EMA 权重")
        else:
            self.policy = workspace.model
            print("✅ 已加载 Standard 权重")
            
        self.policy.to(self.device)
        self.policy.eval()

# ========================将去噪步数从 100 步压缩到 10-15 步，推理速度将提升 5-10 倍=================================
# ==========================================================
# ==========================================================
        # 🔥🔥🔥 [关键优化] 切换到 DDIM 调度器 (提速 10 倍) 🔥🔥🔥
        if hasattr(self.policy, 'noise_scheduler'):
            self.policy.noise_scheduler = DDIMScheduler(
                num_train_timesteps=100,
                beta_start=0.0001,
                beta_end=0.02,
                # 必须与训练时的 beta_schedule 保持一致
                beta_schedule='squaredcos_cap_v2', 
                clip_sample=True,
                prediction_type='epsilon',
            )
            # 将推理步数从 100 降低到 15  #Diffusion 模型从“纯噪声”变成“清晰动作轨迹”需要迭代多少次。
            #数值越大：生成的动作越精准，但推理耗时越长（比如 1.7秒）。
            #数值越小：推理越快（比如 0.2秒），但如果太小（<5），生成的动作会变傻、变形。
            self.policy.num_inference_steps = 15  ###脑子转的圈数（生成一张图要画多少笔）
            print("🚀 已切换至 DDIM Scheduler (15 steps)，推理速度将大幅提升！")
# ==========================================================
# ==========================================================
# ==========================================================

        
        # --- 3. 初始化数据缓冲区 (Observation Buffer) ---
        self.n_obs_steps = self.cfg.n_obs_steps
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 Model Ready! 历史帧 ({self.n_obs_steps}) / 预测 ({MAX_STEPS})")

    def get_observation(self):
        """
        通过 ZMQ 向 ROS 代理请求最新的传感器数据
        返回: (处理后的图像, 原始位姿 numpy array)
        """
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj()
        if data is None:
            return None, None
        
        # --- 图像格式兼容处理 ---
        np_arr = np.frombuffer(data['img'], np.uint8)
        
        if IS_COMPRESSED_IMAGE:

##==============================================================================
##==============================================================================
            # 模式 1: CompressedImage (JPEG)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            # 🔥🔥🔥 检查解码是否成功，是否有损坏的图像数据 🔥🔥🔥
            if img is None:
                # 🔥 增加防刷屏判断
                if self.loop_count % 20 == 0:
                    print("❌ 错误: 图像解码失败 (cv2.imdecode returned None)")
                return None, None
        else:
            # 模式 2: Raw Image (原始字节流)
            try:
                #  Image 尺寸和通道数 
                # 🔥🔥🔥 核心修改：必须填入真实分辨率 (H, W, C) 🔥🔥🔥
                #因为raw比compressed特殊，impressed的分辨率已经发生改变适配代码，而raw的分辨率各种各样！！！
                #ros2 topiecho 相机话题 --once来查询分辨率
                img = np_arr.reshape((480, 848, 3)) 
            except ValueError as e:
                print(f"❌ Reshape 错误: {e}. 数据大小: {len(np_arr)}")
                return None, None# Reshape 失败，丢弃数据
##==============================================================================
##==============================================================================
        
        # --- 通用预处理 (必须与训练时一致) ---
        try:
           img = cv2.resize(img, IMG_SIZE)
           img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
           img = np.moveaxis(img, -1, 0) # HWC -> CHW
           img = img.astype(np.float32) / 255.0
        except Exception as e:
            # 🔥🔥🔥 捕获预处理错误 🔥🔥🔥
             # 🔥 增加防刷屏判断
            if self.loop_count % 20 == 0:
                print(f"❌ 图像预处理错误 (Resize/Color/Transpose): {e}")
            return None, None
        
        return img, data['pose']

    def send_action(self, action):
        """
        安全检查后，将动作指令发送给 ROS 代理
        """
        # === 🛡️ 安全过滤 (电子围栏) ===
        if action[0] < LIMIT_X_MIN:
            print(f"🛑 Safety: Blocked X={action[0]:.3f} (太近)")
            return
        if action[1] > LIMIT_Y_MAX:
            print(f"🛑 Safety: Blocked Y={action[1]:.3f} (太远)")
            return

        try:
           # 发送动作 (使用 pickle 序列化 numpy array)
           msg = b"ACTION" + pickle.dumps(action)
           self.socket.send(msg)

           # 🔥🔥🔥 等待响应的日志 🔥🔥🔥
           # 如果这里卡住，你就知道是 ros_agent 没回话
           if self.loop_count % 20 == 0: #每 20 步 (约2秒) 打印一次日志
               print(f"[{self.loop_count}] ⏳ 等待 ROS 代理确认...")

           self.socket.recv() # 阻塞等待# 等待代理确认收到 (REQ-REP 模式要求) 

        except zmq.ZMQError as e:
            print(f"❌ ZMQ 通信错误: {e}")
        except Exception as e:
            print(f"❌ 发送动作未知错误: {e}")

    def run(self):
        """主控制循环"""
        print("🔄 Entering Inference Loop (Ctrl+C to stop)...")
        
        while True:
            self.loop_count += 1 # 计数+1

            # 1. 获取数据
            img, pose = self.get_observation()
            if img is None:
                # 🔥 降低 "等待数据" 的打印频率
                # 假设循环大概 100Hz (sleep 0.1s的话是10Hz)，每 20 次打印一次 (约2秒)
                if self.loop_count % 20 == 0:
                    print(f"[{self.loop_count}] ⏳ 等待 ROS 数据...")
                
                time.sleep(0.1)
                continue
            
            # 2. 填充历史 Buffer
            if len(self.obs_image_deque) == 0:
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img)
                    self.obs_state_deque.append(pose)
            else:
                self.obs_image_deque.append(img)
                self.obs_state_deque.append(pose)
            
            # 3. 推理 (Receding Horizon 逻辑)
            if len(self.action_queue) == 0:
                # 堆叠历史帧，并增加 Batch 维度 (1, T, C, H, W)
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                
                try:
                    # 🔥 1. 记录开始时间
                    start_t = time.time()

                    # 调用模型预测轨迹
                    with torch.no_grad():
                        action_dict = self.policy.predict_action(obs_dict)
                    
                    # 🔥 2. 计算并打印耗时
                    # (加个频率限制，防止刷屏)
                    #if self.loop_count % 10 == 0:
                        print(f"⏱️ 推理耗时: {(time.time() - start_t):.3f}s")

                except Exception as e:
                    # 🔥🔥🔥 捕获推理错误 🔥🔥🔥
                    print(f"❌ 推理严重错误: {e}")
                    # 可以选择 continue 跳过这一帧，或者 break 退出
                    time.sleep(0.1)
                    continue
                
                # 获取结果并填充队列 (只取前 EXEC_STEPS 步)
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                for i in range(EXEC_STEPS):
                    self.action_queue.append(pred[i])

            
            # 4. 执行动作
            action = self.action_queue.popleft()
            self.send_action(action)
            
            # 🔥 降低 "执行动作" 的打印频率
            # 每发送 10 次指令打印一次
            if self.loop_count % 10 == 0:
                print(f"✅ [Step {self.loop_count}]")

            # 控制频率
            time.sleep(0.1)

if __name__ == "__main__":
    client = InferenceClient()
    client.run()