#九维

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
import zmq       # ZeroMQ 库，用于高效的跨进程通信
import pickle    # 用于序列化 Python 对象
import hydra     # 用于动态加载模型配置

# ==========================================================
# DDIM 调度器 (DDIMScheduler)
# ==========================================================
# 作用：将原本需要 100 步的去噪过程压缩到 15 步，大幅提升推理速度。
# DDIM 是一种确定性采样方法，比 DDPM 更快。
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

# Diffusion Policy 核心组件导入
# BaseWorkspace: 加载模型的基础类
# BaseImagePolicy: 处理图像输入的策略基类
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# ==============================================================================
# 用户配置区域 (USER CONFIG) - 请根据您的实际情况修改这里
# ==============================================================================

# 1. 模型路径
# 指向训练好的 .ckpt 权重文件。这是模型的大脑。
# 示例路径，请替换为您自己的路径
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.12.13/20.09.43_train_diffusion_unet_hybrid_my_robot_taskB/checkpoints/epoch=0250-train_loss=0.005.ckpt'

# 2. 话题配置 (仅作逻辑参考)
# 这些变量名有助于理解数据的来源，但在这个脚本中不直接用于订阅 ROS 话题。
# 实际的订阅逻辑在 ros_agent.py 中。
TOPIC_IMG_SUB = '/zed/zed_node/rgb/color/rect/image/compressed' 
TOPIC_STATE_SUB = '/motion_control/pose_ee_arm_left'  
TOPIC_ACTION_PUB = '/motion_target/target_pose_arm_left' 

# 3. 控制参数
MAX_STEPS = 16   # 预测视界 (Prediction Horizon)：模型一次推理会预测未来多少步的动作。
EXEC_STEPS = 8   # 执行视界 (Execution Horizon)：我们在重新规划前，实际执行模型预测的前多少步。
                 # (例如：模型预测了未来 16 步，我们只执行前 8 步，然后再次推理，这样更鲁棒)
CONTROL_RATE = 10.0 # 控制频率 (Hz)，决定主循环的 sleep 时间 (0.1秒)。
IMG_SIZE = (96, 96) # 图像输入尺寸，必须与训练时的配置完全一致。
ZMQ_PORT = 6666  # ZMQ 通信端口，必须与 ros_agent.py 中设置的一致。

# 4. 图像解码开关
# True: 接收 CompressedImage (JPEG 字节流)，需要 cv2.imdecode 解码。
# False: 接收 Raw Image (原始像素字节流)，需要 reshape 重塑形状。
IS_COMPRESSED_IMAGE = True    

# 5. 🔥🔥🔥 DDIM 加速配置 (新增) 🔥🔥🔥
# True: 启用 DDIM 加速 (推荐，推理快)（去噪10-20步获得位姿规划）
# False: 使用训练时的默认调度器 (通常是 DDPM，推理慢但精度最高，去噪一百步获得位姿规划)
USE_DDIM = True  

# DDIM 推理步数 (仅当 USE_DDIM = True 时生效)
# 建议范围: 10 - 20。太低(5)会导致动作变形，太高(50)就没有加速意义了。
# 默认 15 是速度与质量的最佳平衡点。
DDIM_STEPS = 15  

# 6. 🛡️ 安全限制参数 (电子围栏) - 保护机器人不发生碰撞
# 这些是硬编码的安全限制，如果模型预测出的动作超出了这些范围，指令将被拦截。

# --- 机械臂限制 (索引 0, 1) ---
LIMIT_X_MIN = -0.1  # 最小 X 坐标 (小于此值视为太近，不执行)
LIMIT_Y_MAX = 0.6   # 最大 Y 坐标 (大于此值视为太远，不执行)

# --- 🔥 头部限制 (索引 7, 8) - 单位：弧度 （1弧度=57.3度）（目标角度/57.3=目标弧度）---
# 限制头部的转动范围，防止线缆缠绕或撞击
LIMIT_HEAD_YAW   = 1.6  # Yaw 轴限制 (约 +/- 90 度)
LIMIT_HEAD_PITCH_UP = -0.35 # Pitch 上限 (约 -20 度，抬头)
LIMIT_HEAD_PITCH_DOWN = 1.4 # Pitch 下限 (约 80 度，低头)
# =============================================================================

class InferenceClient:
    def __init__(self):
        self.loop_count = 0 # 循环计数器，用于日志打印频率控制
        
        # --- 1. ZMQ 初始化 ---
        print("🔌 正在连接 ROS Bridge (ros_agent.py)...")
        self.context = zmq.Context()
        # 创建 REQ (Request) 套接字，作为客户端向 ROS Agent 请求数据
        # 模式：REQ-REP (请求-应答)，发送一个请求，必须等待一个应答。
        self.socket = self.context.socket(zmq.REQ) 
        self.socket.connect(f"tcp://localhost:{ZMQ_PORT}")
        print("✅ ZMQ 连接建立成功！")
        
        # --- 2. 模型加载 (Model Loading) ---
        print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
        self.device = torch.device('cuda') # 强制使用 GPU 加速，CPU 推理会太慢
        
        # 使用 dill 加载 Checkpoint 文件 (包含配置和权重)
        # map_location='cpu' 先加载到 CPU 内存，稍后再移到 GPU
        payload = torch.load(open(CHECKPOINT_PATH, 'rb'), pickle_module=dill, map_location='cpu')
        self.cfg = payload['cfg'] # 提取配置信息
        
        # 实例化 Workspace (处理不同代码版本的兼容性)
        # Workspace 是 Diffusion Policy 用来管理模型训练和评估的类
        try:
            cls = hydra.utils.get_class(self.cfg._target_)
            workspace = cls(self.cfg)
        except ImportError:
            # 如果找不到类 (例如路径变了)，尝试导入默认的 Workspace
            from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
            workspace = TrainDiffusionUnetHybridWorkspace(self.cfg)
            
        # 加载权重
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # 提取策略模型 (优先使用 EMA 权重)
        # EMA (Exponential Moving Average) 是训练过程中权重的滑动平均，通常比最后一次迭代的权重更鲁棒、动作更平滑。
        if self.cfg.training.use_ema:
            self.policy = workspace.ema_model
            print("✅ 已加载 EMA 权重")
        else:
            self.policy = workspace.model
            print("✅ 已加载 Standard 权重")
            
        self.policy.to(self.device) # 将模型移动到 GPU
        self.policy.eval() # 切换到评估模式 (关闭 Dropout 等训练专用层)

        # --- 调度器优化 (DDIM) ---
        # 🔥🔥🔥 根据配置决定是否使用 DDIM 🔥🔥🔥
        if USE_DDIM and hasattr(self.policy, 'noise_scheduler'):
            # 替换 Scheduler
            self.policy.noise_scheduler = DDIMScheduler(
                num_train_timesteps=100,
                beta_start=0.0001,
                beta_end=0.02,
                # 必须与训练时的 beta_schedule 保持一致，否则去噪会出错
                beta_schedule='squaredcos_cap_v2', 
                clip_sample=True,
                prediction_type='epsilon',
            )
            self.policy.num_inference_steps = DDIM_STEPS # 使用用户设置的步数
            print(f"🚀 已启用 DDIM 加速 (Steps: {DDIM_STEPS})")
        else:
            print(f"🐢 使用默认调度器 (DDPM, Steps: 100). 推理速度较慢。")

        
        # --- 3. 初始化数据缓冲区 (Observation Buffer) ---
        # 存储历史观测数据，因为模型可能需要过去几帧作为输入 (n_obs_steps)
        # 例如 n_obs_steps=2，意味着输入是 [当前帧, 上一帧]
        self.n_obs_steps = self.cfg.n_obs_steps
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        
        # 存储预测出的未来动作队列
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 模型就绪! 历史帧 ({self.n_obs_steps}) / 预测 ({MAX_STEPS})")

    def get_observation(self):
        """
        通过 ZMQ 向 ROS 代理请求最新的传感器数据。
        返回: (处理后的图像张量, 9维 Pose numpy 数组)
        如果获取失败，返回 (None, None)
        """
        # 发送请求指令 "GET_OBS"
        self.socket.send(b"GET_OBS")
        # 接收数据字典 {'img': bytes, 'pose': numpy array}
        data = self.socket.recv_pyobj()
        if data is None:
            return None, None
        
        # --- 图像处理 ---
        # 将字节流转换为 numpy 数组
        np_arr = np.frombuffer(data['img'], np.uint8)
        
        if IS_COMPRESSED_IMAGE:
            # 模式 1: 解码 JPEG 压缩图像
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                if self.loop_count % 20 == 0:
                    print("❌ 错误: 图像解码失败")
                return None, None
        else:
            # 模式 2: 处理 Raw Image 原始字节
            try:
                # 🔥 ZED 相机分辨率 (必须与实际硬件一致)
                # Raw Image 是一维数组，必须 reshape 回 (H, W, C)
                # 如果 ROS 发出的分辨率改变，这里必须同步修改！
                img = np_arr.reshape((480, 848, 3)) 
            except ValueError as e:
                print(f"❌ Reshape 错误: {e}. 数据长度: {len(np_arr)}")
                return None, None
        
        # --- 通用预处理 (必须与训练时的数据处理完全一致) ---
        try:
           # 1. 缩放到模型输入尺寸 (例如 96x96)
           img = cv2.resize(img, IMG_SIZE)
           # 2. BGR 转 RGB (OpenCV 默认读取为 BGR，PyTorch 模型通常训练于 RGB)
           img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
           # 3. 维度变换 HWC -> CHW (PyTorch 格式要求通道在前)
           img = np.moveaxis(img, -1, 0) 
           # 4. 归一化到 [0, 1] 浮点数
           img = img.astype(np.float32) / 255.0
        except Exception as e:
            if self.loop_count % 20 == 0:
                print(f"❌ 图像预处理错误: {e}")
            return None, None
        
        # 返回处理后的图像和原始位姿数据 (预期是 9维：7手臂 + 2头部)
        return img, data['pose'] 

    def send_action(self, action):
        """
        经过安全检查后，将动作指令发送给 ROS 代理。
        输入 Action 应该是 9 维向量。
        """
        # === 🛡️ 安全过滤 (电子围栏) ===
        
        # 1. 机械臂安全检查 (索引 0: X, 索引 1: Y)
        # 防止机械臂撞到人或超出工作空间
        if action[0] < LIMIT_X_MIN:
            print(f"🛑 手臂安全拦截: X={action[0]:.3f} (太近)")
            return
        if action[1] > LIMIT_Y_MAX:
            print(f"🛑 手臂安全拦截: Y={action[1]:.3f} (太远)")
            return

        # 2. 🔥 头部安全检查 (索引 7: Yaw, 索引 8: Pitch) - 仅当 action 包含头部数据时
        if len(action) >= 9:
            head_yaw = action[7]
            head_pitch = action[8]
            
            # 检查 Yaw (左右)
            if abs(head_yaw) > LIMIT_HEAD_YAW:
                print(f"🛑 头部安全拦截: Yaw={head_yaw:.2f}")
                return
            
            # 检查 Pitch (上下)
            # 注意: Pitch 的方向定义 (正负) 取决于硬件，需根据实际情况确认
            if head_pitch < LIMIT_HEAD_PITCH_UP or head_pitch > LIMIT_HEAD_PITCH_DOWN:
                print(f"🛑 头部安全拦截: Pitch={head_pitch:.2f}")
                return

        try:
           # 序列化动作数据并发送 "ACTION" 指令
           msg = b"ACTION" + pickle.dumps(action)
           self.socket.send(msg)

           # 打印等待日志 (防止卡死时无反馈)
           if self.loop_count % 20 == 0: 
               print(f"[{self.loop_count}] ⏳ 等待 ROS 代理确认...")

           # 阻塞等待 ROS 代理回复 "OK"
           # 这是为了确保 ROS 代理已经接收并处理了上一条指令，避免指令堆积
           self.socket.recv() 

        except zmq.ZMQError as e:
            print(f"❌ ZMQ 通信错误: {e}")
        except Exception as e:
            print(f"❌ 发送动作错误: {e}")

    def run(self):
        """主推理循环"""
        print("🔄 进入推理循环 (按 Ctrl+C 停止)...")
        
        while True:
            self.loop_count += 1 

            # 1. 获取数据 (图像 + 9维位姿)
            img, pose = self.get_observation()
            if img is None:
                # 如果没有数据 (例如 ROS 还没启动)，等待并重试
                if self.loop_count % 20 == 0:
                    print(f"[{self.loop_count}] ⏳ 等待 ROS 数据...")
                time.sleep(0.1)
                continue
            
            # 🔥 调试: 在第一次循环时检查输入维度，确保 ros_agent 发来的是 9维
            if self.loop_count == 1:
                print(f"🔍 输入 Pose 形状: {pose.shape} (预期为 9)")

            # 2. 填充历史缓冲区
            # 如果缓冲区为空，先用当前帧填满 (冷启动)
            if len(self.obs_image_deque) == 0:
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img)
                    self.obs_state_deque.append(pose)
            else:
                # 否则，追加最新一帧 (自动挤出最旧的一帧)
                self.obs_image_deque.append(img)
                self.obs_state_deque.append(pose)
            
            # 3. 模型推理 (Receding Horizon Control - 滚动优化控制)
            # 当动作队列为空时，调用模型生成一批新动作
            if len(self.action_queue) == 0:
                # 构造 Batch 输入 (1, T, C, H, W)
                # unsqueeze(0) 是增加 Batch 维度，因为模型期望输入是 Batch 的
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                
                try:
                    start_t = time.time()
                    # 推理过程 (使用 no_grad 禁用梯度计算，节省显存并加速)
                    with torch.no_grad():
                        action_dict = self.policy.predict_action(obs_dict)
                    
                    # 打印推理耗时 (可选)
                    # if self.loop_count % 10 == 0:
                    #     print(f"⏱️ 推理耗时: {(time.time() - start_t):.3f}s")

                except Exception as e:
                    print(f"❌ 推理错误: {e}")
                    time.sleep(0.1)
                    continue
                
                # 获取预测结果 (取 Batch 0)
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                
                # 只取前 EXEC_STEPS 步放入执行队列 (闭环控制)
                # 即使模型预测了未来 16 步，我们只执行前 8 步，然后重新根据最新观测进行预测
                # 这能有效纠正长时间预测的误差
                for i in range(EXEC_STEPS):
                    self.action_queue.append(pred[i])

            # 4. 执行动作
            # 从队列头部取出一个动作并发送
            action = self.action_queue.popleft()
            self.send_action(action)
            
            # 打印状态日志 (每10步一次，方便监控)
            if self.loop_count % 10 == 0:
                # 打印前 3 个手臂维度 (XYZ) 和 2 个头部维度 (Yaw/Pitch) 以供检查
                head_info = f" | Head: {action[7]:.2f}, {action[8]:.2f}" if len(action) >= 9 else ""
                print(f"✅ [Step {self.loop_count}] Arm: {action[:3]}{head_info}")

            # 控制循环频率 (约 10Hz)
            time.sleep(0.1)

if __name__ == "__main__":
    client = InferenceClient()
    client.run()

















# ##conda activate robodiff  ：为了加载模型且跳过代码中黄色警告（使用robodiff环境即可加载处黄线的类）
# ##建议参考diffusion_policy/real_world/: 这里是官方的硬件驱动（RealSense, Spacemouse）。（建议保留，以此为参考写你自己的推理代码）
# ##conda activate robodiff && python3 inference_node.py

# ##环境：Conda robodiff (Python 3.9)
# ##命令：conda activate robodiff && python inference_node.py
# ##作用：负责运行 AI 模型，通过 ZMQ 遥控终端 1。
# ###接受rosagent发送过来的图像和位姿，输出位姿给rosagent。


# #调试：EXEC_STEPS和MAX_STEPS 和num_inference_steps
#      #DDIM 很好，但在以下极端情况下要小心：
#                     # 步数num_inference_steps设置过低 (< 5步)：生成的动作会变形、甚至完全错误
#                     # 极度复杂的多模态任务要小心：无法寻找真正的下一步，可能维持现状，保持局部最优
# #DP默认迭代一百步来绘制MAX_STEPS，并取前EXEC_STEPS执行。
# #DDIM默认迭代num_inference_steps步来绘制MAX_STEPS，并取前EXEC_STEPS执行。
# #所以迭代一百的结果肯定很精准但是gpu需要算算算，num_inference_steps=15左右的大致路径和迭代100步差不多够用且gpu算得快

# import sys
# import os
# import time
# import collections
# import numpy as np
# import torch
# import cv2
# import dill
# import zmq       # ZeroMQ 库，用于跨进程通信
# import pickle    # 用于序列化 numpy 数组和 Python 对象
# import hydra     # 用于动态加载模型配置

# # ==========================================================
# #DDPM (100步)：像是一个谨慎的盲人。他每次只敢迈出一小步（1步），小心翼翼地去噪。虽然走得很稳，但要走 100 步才能到终点。
# #DDIM (15步)：像是一个视力很好的跳远运动员。他利用数学公式（隐式采样），看准了方向，一步能跨过盲人的 6-7 步。他只需要跳 15 次就能到达同样的终点。
# # ==========================================================
# # ==========================================================
# from diffusers.schedulers.scheduling_ddim import DDIMScheduler
# # ==========================================================
# # ==========================================================
# #不需要重新训练模型
# # ==========================================================


# # Diffusion Policy Imports (训练框架的核心组件)
# from diffusion_policy.workspace.base_workspace import BaseWorkspace
# from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# # ==============================================================================
# # 用户配置区域 (USER CONFIG)
# # ==============================================================================
# # 1. 模型路径
# # 指向训练好的 .ckpt 文件。
# # #直接右键目标ckpt复制路径即可
# CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.11.29/19.08.44_train_diffusion_unet_hybrid_my_robot_taskA/checkpoints/epoch=0200-train_loss=0.006.ckpt'

# # 2. Topic 配置 (清晰思路，实际通讯通过 ZMQ 代理，本脚不负责订阅话题和发布话题)
# # TOPIC_IMG_SUB = '/hdas/camera_head/left_raw/image_raw_color/compressed'
# TOPIC_IMG_SUB = '/camera/camera/color/image_rect_raw' # 图像话题 (Raw Image)
# TOPIC_STATE_SUB = '/motion_control/pose_ee_arm_left'  # 当前位姿反馈话题
# TOPIC_ACTION_PUB = '/motion_target/target_pose_arm_left' # 目标位姿指令话题

# # 3. 控制参数
# MAX_STEPS = 16   # 模型预测视界 (Prediction Horizon)  # 模型一次预测未来 16 步
# EXEC_STEPS = 8   # 执行视界 (Execution Horizon)：执行前 8 步后重新规划  #闭眼睛走几步再睁眼，模型虽然一次想好了未来 16 步怎么走（MAX_STEPS），但我们只采纳前 8 步。
# CONTROL_RATE = 10.0 # 控制频率 (Hz)，决定 time.sleep(0.1) #每秒 10 次指令
# IMG_SIZE = (96, 96) # 图像输入尺寸，必须与训练时的配置完全一致
# ZMQ_PORT = 6666  # ZMQ 端口，必须与 ros_agent.py 一致


# ##==============================================================================
# ##==============================================================================
# # 4. 🔥 图像解码开关 🔥
# # True: 代理发送的是 CompressedImage (JPEG bytes)
# # False: 代理发送的是 Raw Image (原始像素 bytes)  #（代码中分辨率必须和话题完全一致）
# IS_COMPRESSED_IMAGE = False     
# ##==============================================================================
# ##==============================================================================


# # 5. 🛡️ 安全限制参数 (电子围栏)
# LIMIT_X_MIN = -0.1  # 最小 X 坐标 (小于此值视为太近，不执行)
# LIMIT_Y_MAX = 0.6  # 最大 Y 值 (大于此值视为太远，不执行)
# # ==============================================================================

# class InferenceClient:
#     def __init__(self):
#         # 🔥 循环计数器，初始化全局计数器
#         self.loop_count = 0
#         # --- 1. ZMQ 初始化 ---
#         print("🔌 正在连接 ROS Bridge...")
#         self.context = zmq.Context()
#         self.socket = self.context.socket(zmq.REQ) # REQ (请求) 模式
#         self.socket.connect(f"tcp://localhost:{ZMQ_PORT}")
#         print("✅ 连接建立成功！")
        
#         # --- 2. 模型加载 (Model Loading) ---
#         print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
#         self.device = torch.device('cuda') # 强制使用 GPU
        
#         # 使用 dill 加载 Checkpoint 文件，获取配置和权重
#         payload = torch.load(open(CHECKPOINT_PATH, 'rb'), pickle_module=dill, map_location='cpu')
#         self.cfg = payload['cfg']
        
#         # 实例化正确的工作空间类 (关键修复，解决 KeyError)
#         try:
#             cls = hydra.utils.get_class(self.cfg._target_)
#             workspace = cls(self.cfg)
#         except ImportError:
#             # 容错处理 (如果找不到 TrainDiffusionUnetHybridWorkspace)
#             from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
#             workspace = TrainDiffusionUnetHybridWorkspace(self.cfg)
            
#         workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
#         # 提取策略 (优先使用 EMA 权重，以保证动作平滑性)
#         if self.cfg.training.use_ema:
#             self.policy = workspace.ema_model
#             print("✅ 已加载 EMA 权重")
#         else:
#             self.policy = workspace.model
#             print("✅ 已加载 Standard 权重")
            
#         self.policy.to(self.device)
#         self.policy.eval()

# # ========================将去噪步数从 100 步压缩到 10-15 步，推理速度将提升 5-10 倍=================================
# # ==========================================================
# # ==========================================================
#         # 🔥🔥🔥 [关键优化] 切换到 DDIM 调度器 (提速 10 倍) 🔥🔥🔥
#         if hasattr(self.policy, 'noise_scheduler'):
#             self.policy.noise_scheduler = DDIMScheduler(
#                 num_train_timesteps=100,
#                 beta_start=0.0001,
#                 beta_end=0.02,
#                 # 必须与训练时的 beta_schedule 保持一致
#                 beta_schedule='squaredcos_cap_v2', 
#                 clip_sample=True,
#                 prediction_type='epsilon',
#             )
#             # 将推理步数从 100 降低到 15  #Diffusion 模型从“纯噪声”变成“清晰动作轨迹”需要迭代多少次。
#             #数值越大：生成的动作越精准，但推理耗时越长（比如 1.7秒）。
#             #数值越小：推理越快（比如 0.2秒），但如果太小（<5），生成的动作会变傻、变形。
#             self.policy.num_inference_steps = 15  ###脑子转的圈数（生成一张图要画多少笔）
#             print("🚀 已切换至 DDIM Scheduler (15 steps)，推理速度将大幅提升！")
# # ==========================================================
# # ==========================================================
# # ==========================================================

        
#         # --- 3. 初始化数据缓冲区 (Observation Buffer) ---
#         self.n_obs_steps = self.cfg.n_obs_steps
#         self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
#         self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
#         self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
#         print(f"🚀 Model Ready! 历史帧 ({self.n_obs_steps}) / 预测 ({MAX_STEPS})")

#     def get_observation(self):
#         """
#         通过 ZMQ 向 ROS 代理请求最新的传感器数据
#         返回: (处理后的图像, 原始位姿 numpy array)
#         """
#         self.socket.send(b"GET_OBS")
#         data = self.socket.recv_pyobj()
#         if data is None:
#             return None, None
        
#         # --- 图像格式兼容处理 ---
#         np_arr = np.frombuffer(data['img'], np.uint8)
        
#         if IS_COMPRESSED_IMAGE:

# ##==============================================================================
# ##==============================================================================
#             # 模式 1: CompressedImage (JPEG)
#             img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#             # 🔥🔥🔥 检查解码是否成功，是否有损坏的图像数据 🔥🔥🔥
#             if img is None:
#                 # 🔥 增加防刷屏判断
#                 if self.loop_count % 20 == 0:
#                     print("❌ 错误: 图像解码失败 (cv2.imdecode returned None)")
#                 return None, None
#         else:
#             # 模式 2: Raw Image (原始字节流)
#             try:
#                 #  Image 尺寸和通道数 
#                 # 🔥🔥🔥 核心修改：必须填入真实分辨率 (H, W, C) 🔥🔥🔥
#                 #因为raw比compressed特殊，impressed的分辨率已经发生改变适配代码，而raw的分辨率各种各样！！！
#                 #ros2 topiecho 相机话题 --once来查询分辨率
#                 img = np_arr.reshape((480, 848, 3)) 
#             except ValueError as e:
#                 print(f"❌ Reshape 错误: {e}. 数据大小: {len(np_arr)}")
#                 return None, None# Reshape 失败，丢弃数据
# ##==============================================================================
# ##==============================================================================
        
#         # --- 通用预处理 (必须与训练时一致) ---
#         try:
#            img = cv2.resize(img, IMG_SIZE)
#            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
#            img = np.moveaxis(img, -1, 0) # HWC -> CHW
#            img = img.astype(np.float32) / 255.0
#         except Exception as e:
#             # 🔥🔥🔥 捕获预处理错误 🔥🔥🔥
#              # 🔥 增加防刷屏判断
#             if self.loop_count % 20 == 0:
#                 print(f"❌ 图像预处理错误 (Resize/Color/Transpose): {e}")
#             return None, None
        
#         return img, data['pose']

#     def send_action(self, action):
#         """
#         安全检查后，将动作指令发送给 ROS 代理
#         """
#         # === 🛡️ 安全过滤 (电子围栏) ===
#         if action[0] < LIMIT_X_MIN:
#             print(f"🛑 Safety: Blocked X={action[0]:.3f} (太近)")
#             return
#         if action[1] > LIMIT_Y_MAX:
#             print(f"🛑 Safety: Blocked Y={action[1]:.3f} (太远)")
#             return

#         try:
#            # 发送动作 (使用 pickle 序列化 numpy array)
#            msg = b"ACTION" + pickle.dumps(action)
#            self.socket.send(msg)

#            # 🔥🔥🔥 等待响应的日志 🔥🔥🔥
#            # 如果这里卡住，你就知道是 ros_agent 没回话
#            if self.loop_count % 20 == 0: #每 20 步 (约2秒) 打印一次日志
#                print(f"[{self.loop_count}] ⏳ 等待 ROS 代理确认...")

#            self.socket.recv() # 阻塞等待# 等待代理确认收到 (REQ-REP 模式要求) 

#         except zmq.ZMQError as e:
#             print(f"❌ ZMQ 通信错误: {e}")
#         except Exception as e:
#             print(f"❌ 发送动作未知错误: {e}")

#     def run(self):
#         """主控制循环"""
#         print("🔄 Entering Inference Loop (Ctrl+C to stop)...")
        
#         while True:
#             self.loop_count += 1 # 计数+1

#             # 1. 获取数据
#             img, pose = self.get_observation()
#             if img is None:
#                 # 🔥 降低 "等待数据" 的打印频率
#                 # 假设循环大概 100Hz (sleep 0.1s的话是10Hz)，每 20 次打印一次 (约2秒)
#                 if self.loop_count % 20 == 0:
#                     print(f"[{self.loop_count}] ⏳ 等待 ROS 数据...")
                
#                 time.sleep(0.1)
#                 continue
            
#             # 2. 填充历史 Buffer
#             if len(self.obs_image_deque) == 0:
#                 for _ in range(self.n_obs_steps):
#                     self.obs_image_deque.append(img)
#                     self.obs_state_deque.append(pose)
#             else:
#                 self.obs_image_deque.append(img)
#                 self.obs_state_deque.append(pose)
            
#             # 3. 推理 (Receding Horizon 逻辑)
#             if len(self.action_queue) == 0:
#                 # 堆叠历史帧，并增加 Batch 维度 (1, T, C, H, W)
#                 obs_dict = {
#                     'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
#                     'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
#                 }
                
#                 try:
#                     # 🔥 1. 记录开始时间
#                     start_t = time.time()

#                     # 调用模型预测轨迹
#                     with torch.no_grad():
#                         action_dict = self.policy.predict_action(obs_dict)
                    
#                     # 🔥 2. 计算并打印耗时
#                     # (加个频率限制，防止刷屏)
#                     #if self.loop_count % 10 == 0:
#                         print(f"⏱️ 推理耗时: {(time.time() - start_t):.3f}s")

#                 except Exception as e:
#                     # 🔥🔥🔥 捕获推理错误 🔥🔥🔥
#                     print(f"❌ 推理严重错误: {e}")
#                     # 可以选择 continue 跳过这一帧，或者 break 退出
#                     time.sleep(0.1)
#                     continue
                
#                 # 获取结果并填充队列 (只取前 EXEC_STEPS 步)
#                 pred = action_dict['action'].cpu().numpy().squeeze(0)
#                 for i in range(EXEC_STEPS):
#                     self.action_queue.append(pred[i])

            
#             # 4. 执行动作
#             action = self.action_queue.popleft()
#             self.send_action(action)
            
#             # 🔥 降低 "执行动作" 的打印频率
#             # 每发送 10 次指令打印一次
#             if self.loop_count % 10 == 0:
#                 print(f"✅ [Step {self.loop_count}]")

#             # 控制频率
#             time.sleep(0.1)

# if __name__ == "__main__":
#     client = InferenceClient()
#     client.run()