##conda activate robodiff  ：为了加载模型且跳过代码中黄色警告（使用robodiff环境即可加载处黄线的类）
##建议参考diffusion_policy/real_world/: 这里是官方的硬件驱动（RealSense, Spacemouse）。（建议保留，以此为参考写你自己的推理代码）
##conda activate robodiff && python3 inference_node.py

##环境：Conda robodiff (Python 3.9)
##命令：conda activate robodiff && python inference_node.py
##作用：负责运行 AI 模型，通过 ZMQ 遥控终端 1。
###接受rosagent发送过来的图像和位姿，输出位姿给rosagent。



               # ###十维 + 二个相机  或者 十维 + 一个相机 #### #

#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)
#或者 4路输入 (一维头部图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)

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

# 引入官方的高精度睡眠工具 (比 time.sleep 更准，能消除系统调度误差)
from diffusion_policy.common.precise_sleep import precise_sleep

# 🔥 [路径兼容] 尝试导入官方的观测处理函数
# 这个函数非常关键：它负责把摄像头原始分辨率(如640x480) 自动 Resize/Crop 到模型需要的尺寸(如96x96)
# 并进行归一化 (0~255 -> 0~1) 和维度变换 (HWC -> CHW)
try:
    from diffusion_policy.real_world.real_inference_util import get_real_obs_dict
except ImportError:
    try:
        from diffusion_policy.common.real_inference_util import get_real_obs_dict
    except ImportError:
        print("❌ 错误：找不到 real_inference_util.py，请检查 diffusion_policy 安装路径")
        raise

# DDIM 调度器 & 工作空间基类
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

# ==============================================================================
# 用户配置区域 (USER CONFIG)
# ==============================================================================

# 1. 模型路径 (⚠️ .ckpt 文件包含了模型权重和训练时的完整配置 cfg)
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.12.21/19.57.16_train_diffusion_unet_hybrid_my_robot_taskF/checkpoints/epoch=0050-train_loss=0.016.ckpt'

# 2. 控制参数
MAX_STEPS = 16       # 动作视窗大小：模型一次预测未来 16 步动作  # 预测视界 (Prediction Horizon)：模型一次推理会预测未来多少步的动作。
EXEC_STEPS = 8       # 执行步数：虽然预测 16 步，但我们只执行前 8 步 (MPC 里的 Receding Horizon Control)   # 执行视界 (Execution Horizon)：我们在重新规划前，实际执行模型预测的前多少步。
                     # (例如：模型预测了未来 16 步，我们只执行前 8 步，然后再次推理，这样更鲁棒)

CONTROL_RATE = 10.0  # 控制频率：10Hz (即每 100ms 循环一次)
# 10Hz 锁定：使用 precise_sleep (高精度睡眠) 替代普通的 time.sleep。
# 原理：它会计算推理消耗的时间，动态调整睡眠时间。
# 例如：目标 100ms 一次。如果推理用了 30ms，它就只睡 70ms。
# 这保证了控制循环严格稳定在 10Hz，避免了时间漂移。

# 3. 图像解码开关
IS_COMPRESSED_IMAGE = True  # True=处理 JPEG/PNG 流; False=处理 Raw Bytes


# 4. DDIM 加速配置
# True: 启用 DDIM 加速 (推荐，推理快)（去噪10-20步获得位姿规划）
# False: 使用训练时的默认调度器 (通常是 DDPM，推理慢但精度最高，去噪一百步获得位姿规划)
USE_DDIM = True      # 是否启用加速
# DDIM 推理步数 (仅当 USE_DDIM = True 时生效)
# 建议范围: 10 - 20。太低(5)会导致动作变形，太高(50)就没有加速意义了。
# 默认 15 是速度与质量的最佳平衡点。
DDIM_STEPS = 15      # 推理步数：从默认的 100 步压缩到 15 步，速度提升约 6 倍，精度略降但够用

# 5. 🛡️ 安全限制参数 (电子围栏 - 10维向量)
# 防止模型输出超出机械限位的动作，保护硬件
LIMIT_X_MIN = -0.1          # 机械臂 X 轴最小坐标 (米)
LIMIT_Y_MAX = 0.6           # 机械臂 Y 轴最大坐标 (米)
LIMIT_HEAD_YAW   = 1.6      # 头部左右转动限制 (弧度)
LIMIT_HEAD_PITCH_UP = -0.35 # 头部抬头限制
LIMIT_HEAD_PITCH_DOWN = 1.4 # 头部低头限制
LIMIT_GRIPPER_MIN = -0.1    # 夹爪最小值 (允许轻微负值以确保夹紧)
LIMIT_GRIPPER_MAX = 1.1     # 夹爪最大值

# =============================================================================

class InferenceClient:
    def __init__(self):
        self.loop_count = 0 
        
        # --- 1. ZMQ 初始化 (IPC 协议) ---
        print("🔌 正在连接 ROS Bridge (ros_agent.py)...")
        self.context = zmq.Context()
        # 使用 REQ (Request) 模式，对应服务端的 REP (Reply)
        self.socket = self.context.socket(zmq.REQ) 
        # 连接到本地临时文件，比 TCP 端口更快，延迟 < 0.1ms
        self.socket.connect("ipc:///tmp/ros_dp_socket")
        print("✅ ZMQ 连接建立成功！")
        
        # --- 2. 模型加载 (这是最耗时的一步) ---
        print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
        self.device = torch.device('cuda') 
        
        # 使用 dill 加载 pickle 文件 (处理 Lambda 函数等复杂对象)
        payload = torch.load(open(CHECKPOINT_PATH, 'rb'), pickle_module=dill, map_location='cpu')
        self.cfg = payload['cfg'] # 提取配置字典
        
        # 动态实例化 Workspace (根据配置文件中的 _target_ 字段)
        try:
            cls = hydra.utils.get_class(self.cfg._target_)
            workspace = cls(self.cfg)
        except ImportError:
            # 如果找不到类，尝试回退到默认的 Hybrid Workspace
            from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
            workspace = TrainDiffusionUnetHybridWorkspace(self.cfg)
            
        # 加载权重
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # EMA (Exponential Moving Average) 权重通常比标准权重更平滑、鲁棒
        if self.cfg.training.use_ema:
            self.policy = workspace.ema_model
            print("✅ 已加载 EMA 权重 (推荐)")
        else:
            self.policy = workspace.model
            print("✅ 已加载 Standard 权重")
            
        self.policy.to(self.device) 
        self.policy.eval() # 切换到推理模式 (关闭 Dropout 等)

        # --- DDIM 加速设置 ---
        # 这一步通过替换 Noise Scheduler 来减少推理所需的去噪步数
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

        # ============================================================
        # 🔥🔥🔥 [核心修改] 自动检测模型是否需要副相机 🔥🔥🔥
        # ============================================================
        # self.cfg.task.shape_meta 记录了训练时定义的数据输入形状
        obs_shape = self.cfg.task.shape_meta['obs']
        
        # 检查配置中是否存在 'image_second' 这个键
        self.use_second_camera = 'image_second' in obs_shape
        
        if self.use_second_camera:
            print("👀 检测到模型使用【双目】视觉 (Main + Second)")
        else:
            print("👁️ 检测到模型使用【单目】视觉 (Main Only)")

        # --- 3. 初始化缓冲区 (Observation Buffer) ---
        # Diffusion Policy 需要最近 n 帧的历史数据作为输入 (通常 n=2)
        self.n_obs_steps = self.cfg.n_obs_steps
        
        # 主相机队列
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        
        # 🔥 副相机队列：只有双目模式才初始化，省内存
        if self.use_second_camera:
            self.obs_image_second_deque = collections.deque(maxlen=self.n_obs_steps)
        else:
            self.obs_image_second_deque = None
            
        # 机器人状态队列 (10维: 7臂 + 2头 + 1爪)
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        
        # 动作队列：存储模型生成的未来动作
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 模型就绪! 10自由度控制")

    def decode_image(self, img_bytes):
        """
        辅助函数：将 ZMQ 收到的字节流解码为 RGB 图像
        """
        if img_bytes is None: return None
        np_arr = np.frombuffer(img_bytes, np.uint8)
        
        if IS_COMPRESSED_IMAGE:
            # cv2.imdecode 默认输出 BGR 格式
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None: return None
        else:
            # 如果是 Raw Bytes，需要根据相机分辨率手动 Reshape
            try:
                img = np_arr.reshape((480, 848, 3)) 
            except ValueError: return None
        
        # ⚠️ 必须转为 RGB，因为模型训练时使用的是 RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_observation(self):
        """
        🔥 [修改] 自适应获取观测数据
        从 ros_agent 获取数据 -> 解码 -> 调用官方函数预处理 -> 返回
        """
        # 1. 向 ROS Bridge 发起请求
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj() # 接收 Python 对象 (字典)
        
        if data is None:
            return None, None, None
        
        # 2. 解码主图 (必须有)
        raw_img1 = self.decode_image(data.get('img')) 
        if raw_img1 is None: return None, None, None

        # 3. 🔥 解码副图 (按需解码)
        raw_img2 = None
        if self.use_second_camera:
            # 如果模型需要副图，但数据包里没有，必须报错
            if 'img_second' not in data or data['img_second'] is None:
                print("❌ 错误: 模型配置为双目，但 ROS 端未发送 img_second！")
                return None, None, None
                
            raw_img2 = self.decode_image(data['img_second'])
            if raw_img2 is None: return None, None, None
        
        raw_pose = data['pose']

        # 4. 构造原始环境观测字典
        # 增加一个维度 (H,W,C) -> (1,H,W,C)，因为官方函数期望有时序维度
        env_obs = {
            'image': raw_img1[None, ...], 
            'agent_pos': raw_pose[None, ...]
        }
        
        # 🔥 只有双目模式才把副图放进字典
        if self.use_second_camera:
            env_obs['image_second'] = raw_img2[None, ...]

        # 5. ✨✨ 调用官方函数一键处理 ✨✨
        # 这个函数会自动读取 self.cfg...shape_meta 里的配置
        # 自动完成 Resize (如缩放到96x96), Crop, Normalize (/255.0), Channel-First (CHW)
        obs_dict = get_real_obs_dict(
            env_obs=env_obs, 
            shape_meta=self.cfg.task.shape_meta
        )

        # 6. 取出处理好的 Tensor (移除之前加的那个维度)
        img1 = obs_dict['image'][0]
        pose = obs_dict['agent_pos'][0]
        
        img2 = None
        if self.use_second_camera:
            img2 = obs_dict['image_second'][0]
        
        return img1, img2, pose 

    def send_action(self, action):
        """
        发送动作给 ros_agent，包含安全限制逻辑
        """
        # --- 电子围栏检查 ---
        if action[0] < LIMIT_X_MIN or action[1] > LIMIT_Y_MAX: return
        
        # --- 头部安全检查 ---
        if len(action) >= 9:
            head_yaw, head_pitch = action[7], action[8]
            if abs(head_yaw) > LIMIT_HEAD_YAW: return
            if head_pitch < LIMIT_HEAD_PITCH_UP or head_pitch > LIMIT_HEAD_PITCH_DOWN: return
            
        # --- 夹爪安全检查 ---
        if len(action) >= 10:
            gripper_val = action[9]
            action[9] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, gripper_val))

        # --- ZMQ 发送 ---
        try:
           msg = b"ACTION" + pickle.dumps(action)
           self.socket.send(msg)
           self.socket.recv() # 必须等待回复 (OK)，这是 REQ/REP 模式的要求
        except Exception as e:
            print(f"❌ 发送动作错误: {e}")

    def run(self):
        print("🔄 进入推理循环...")

        # 计算目标周期时间 (例如 0.1秒)
        dt = 1.0 / CONTROL_RATE
        t_start = time.monotonic()
        
        while True:
            # 设定这一轮循环理应结束的时间点
            t_end = t_start + dt
            self.loop_count += 1 

            # --- 1. 获取数据 ---
            img1, img2, pose = self.get_observation()
            
            # 如果 ROS 还没准备好，休息一下重试
            if img1 is None:
                if self.loop_count % 20 == 0: print("⏳ 等待完整 ROS 数据...")
                time.sleep(0.1) 
                t_start = time.monotonic() # 重置时间起点，防止累积误差
                continue
            
            # --- 2. 填充历史缓冲区 (🔥 自适应) ---
            if len(self.obs_image_deque) == 0:
                # 第一次填充：把同一帧复制 n 次填满队列 (Cold Start)
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img1)
                    self.obs_state_deque.append(pose)
                    if self.use_second_camera:
                        self.obs_image_second_deque.append(img2)
            else:
                # 后续填充：挤出最旧的一帧，加入最新的一帧
                self.obs_image_deque.append(img1)
                self.obs_state_deque.append(pose)
                if self.use_second_camera:
                    self.obs_image_second_deque.append(img2)
            
            # --- 3. 推理 (Inference) ---
            # 如果动作队列空了，就跑一次模型，生成一批新动作
            if len(self.action_queue) == 0:
                # 构造 PyTorch 输入字典
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                
                # 🔥 只有双目模式才把副图放入 Tensor
                if self.use_second_camera:
                    obs_dict['image_second'] = torch.from_numpy(np.stack(self.obs_image_second_deque)).unsqueeze(0).to(self.device)
                
                try:
                    with torch.no_grad(): # 关闭梯度计算，节省显存
                        action_dict = self.policy.predict_action(obs_dict)
                except RuntimeError as e:
                    print(f"❌ 推理错误: {e}")
                    time.sleep(1)
                    continue
                
                # 提取动作: (B, T, D) -> (T, D)
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                
                # 将预测出的前 EXEC_STEPS 步动作放入执行队列
                for i in range(EXEC_STEPS):
                    self.action_queue.append(pred[i])

            # --- 4. 执行 (Execution) ---
            # 从队列头部取出一个动作发送
            action = self.action_queue.popleft()
            self.send_action(action)
            
            # 每 10 步打印一次状态
            if self.loop_count % 10 == 0:
                mode_str = "Dual-Cam" if self.use_second_camera else "Single-Cam"
                print(f"✅ [Step {self.loop_count}] Arm:{action[:3]} | {mode_str}")

            # --- 5. 精准控频 (Timing Control) ---
            t_now = time.monotonic()
            remaining_time = t_end - t_now

            if remaining_time > 0:
                # 还有时间：高精度睡眠，等待下一个节拍
                precise_sleep(remaining_time)
            else:
                # 超时了：记录警告 (如果超时太多)
                if remaining_time < -0.02: 
                    print(f"⚠️ 警告: 循环超时 {abs(remaining_time)*1000:.1f}ms (GPU可能跑不过来了)")

            # 更新下一轮的起点
            t_start = t_end

if __name__ == "__main__":
    client = InferenceClient()
    client.run()