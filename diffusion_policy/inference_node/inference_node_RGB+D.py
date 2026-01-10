##conda activate robodiff  ：为了加载模型且跳过代码中黄色警告（使用robodiff环境即可加载处黄线的类）
##建议参考diffusion_policy/real_world/: 这里是官方的硬件驱动（RealSense, Spacemouse）。（建议保留，以此为参考写你自己的推理代码）
##conda activate robodiff && python3 inference_node.py

##环境：Conda robodiff (Python 3.9)
##命令：conda activate robodiff && python inference_node.py
##作用：负责运行 AI 模型，通过 ZMQ 遥控终端 1。
###接受rosagent发送过来的图像和位姿，输出位姿给rosagent。



#完整18维顺序: [L(7), R(7), H(2), GL(1), GR(1)]
#适配性高，只要有模型（至少含有主相机数据的训练+任意纬度动作），都可以适配进行推理。


# 请务必确认你的 task.yaml 配置文件中，形状定义是否也是 96？

# YAML

# shape_meta:
#   obs:
#     image:
#       shape: [3, 96, 96]  <--- 必须对应
#     depth:
#       shape: [1, 96, 96]  <--- 必须对应
# 如果你训练时用的是 84，请把脚本里的 IMG_SIZE 改成 84。

# 如果你训练时用的是 96，那就保持现状。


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

# 引入官方高精度睡眠工具
from diffusion_policy.common.precise_sleep import precise_sleep

# 引入官方的观测处理工具
try:
    from diffusion_policy.real_world.real_inference_util import get_real_obs_dict
except ImportError:
    try:
        from diffusion_policy.common.real_inference_util import get_real_obs_dict
    except ImportError:
        print("❌ 错误：找不到 real_inference_util.py")
        raise

from diffusers.schedulers.scheduling_ddim import DDIMScheduler

# ==============================================================================
# ⚙️ 用户配置区域 (USER CONFIG)
# ==============================================================================

# 🔥 [核心配置] 控制模式路由
# 必须与 ros_agent.py 中的配置保持一致！
# 'dual'  : 双臂模式 (模型输入输出包含 L+R)
# 'left'  : 单左臂模式 (模型只看左臂，脚本会自动提取左臂数据)
# 'right' : 单右臂模式 (模型只看右臂，脚本会自动提取右臂数据并"伪装"成主臂)
CONTROL_MODE = 'left' 

# 1. 模型路径
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2026.01.09/22.12.02_train_diffusion_unet_hybrid_taskA_single_camera_RGBD/checkpoints/epoch=0050-train_loss=0.003.ckpt'

# 2. 控制参数
MAX_STEPS = 16       # 动作视窗大小：模型一次预测未来 16 步动作  # 预测视界 (Prediction Horizon)：模型一次推理会预测未来多少步的动作。
EXEC_STEPS = 8       # 执行步数：虽然预测 16 步，但我们只执行前 8 步 ，然后再次推理，这样更鲁棒。
CONTROL_RATE = 10.0  # 控制频率：5Hz （1s五次）(即每 200ms 循环一次)
# 5Hz 锁定：使用 precise_sleep (高精度睡眠) 替代普通的 time.sleep。
# 原理：它会计算推理消耗的时间，动态调整睡眠时间。
# 例如：目标 200ms 一次。如果推理用了 180ms，它就只睡 20ms。
# 这保证了控制循环严格稳定在 5Hz，避免了时间漂移。

# 3. 图像解码开关 (True=接收JPEG流自己解压; False=接收Raw Bytes)
IS_COMPRESSED_IMAGE = True 
IMG_SIZE = 96        # 🔥 [关键] 模型输入的深度图像大小，必须提前进行定义，

# 🔥 [新增] 深度图归一化参数 (必须与 Dataset 代码保持一致！)
# D405 桌面抓取，建议 1000.0 (1米)
MAX_DEPTH_MM = 1000.0

# 4. DDIM 加速配置（用于加快推理速度）
# True: 启用 DDIM 加速 (推荐，推理快)（去噪10-20步获得位姿规划）
# False: 使用训练时的默认调度器 (通常是 DDPM，推理慢但精度最高，去噪100步才能获得位姿规划)
USE_DDIM = True      # 是否启用加速
# 建议范围: 10 - 20。太低(5)会导致动作变形，太高(50)就没有加速意义了。
# 默认 15 是速度与质量的最佳平衡点。
# 🔥🔥🔥 [关键]最好与配置文件统一，例如train_diffusion_unet_hybrid_workspace.yaml里改用DDIM 8步，那么推理节点也用8步，否则发挥不出最佳效果。
# 一开始train_diffusion_unet_hybrid_workspace.yaml用的DDPM 100步，而推理节点用DDIM 注定效果不好。
DDIM_STEPS = 8      # 推理步数：从默认的 100 步压缩到 15 步，速度提升约 6 倍，精度略降但够用


# 5. 🛡️ 安全限制参数 (电子围栏)
# 防止模型输出超出机械结构限制的动作
LIMIT_LEFT_X_MIN = -0.1          
LIMIT_LEFT_Y_MAX = 0.6           

LIMIT_RIGHT_X_MIN = -0.1          
LIMIT_RIGHT_Y_MIN = -0.6 

# 通用限制 (头和爪)
LIMIT_HEAD_YAW   = 1.6      
LIMIT_HEAD_PITCH_UP = -0.35 
LIMIT_HEAD_PITCH_DOWN = 1.4 
LIMIT_GRIPPER_MIN = -0.1    
LIMIT_GRIPPER_MAX = 1.1     

# =============================================================================

class InferenceClient:
    def __init__(self):
        self.loop_count = 0 
        
        # --- 1. ZMQ 通信初始化 ---
        print("🔌 正在连接 ROS Bridge (ros_agent.py)...")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ) 
        self.socket.connect("ipc:///tmp/ros_dp_socket")
        print("✅ ZMQ 连接建立成功！")
        
        # --- 2. 模型加载 ---
        print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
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

        # --- 模型自检 ---
        shape_meta = self.cfg.task.shape_meta
        obs_shape = shape_meta['obs']
        action_shape = shape_meta['action']

        print("\n" + "="*40)
        print(f"🔍 当前运行模式: 【{CONTROL_MODE.upper()}】")
        
        self.use_second_camera = 'image_second' in obs_shape
        self.use_depth = 'depth' in obs_shape
        self.use_depth_second = 'depth_second' in obs_shape
        
        print(f"  👁️ 视觉模式: RGB[{'双目' if self.use_second_camera else '单目'}] | Depth[{'主' if self.use_depth else ''}{'+副' if self.use_depth_second else ''}]")

        self.obs_pose_dim = obs_shape['agent_pos']['shape'][0]
        self.action_dim = action_shape['shape'][0]
        self.has_head = (self.obs_pose_dim in [10, 18]) 
        
        print(f"  📥 模型输入 Pose: {self.obs_pose_dim}D {'(含头)' if self.has_head else '(无头)'}")
        print(f"  📤 模型输出 Action: {self.action_dim}D")
        print("="*40 + "\n")

        # --- 3. 初始化历史缓冲区 ---
        self.n_obs_steps = self.cfg.n_obs_steps
        
        # RGB 队列
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        if self.use_second_camera:
            self.obs_image_second_deque = collections.deque(maxlen=self.n_obs_steps)
        else:
            self.obs_image_second_deque = None   
        
        # 深度 队列
        self.obs_depth_deque = collections.deque(maxlen=self.n_obs_steps) if self.use_depth else None
        self.obs_depth_second_deque = collections.deque(maxlen=self.n_obs_steps) if self.use_depth_second else None

        # 状态与动作队列
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 系统就绪!")

    # ==========================================================================
    # 🖼️ 图像处理函数
    # ==========================================================================
    def decode_rgb(self, img_bytes):
        """RGB 解码"""
        if img_bytes is None: return None
        np_arr = np.frombuffer(img_bytes, np.uint8)
        if IS_COMPRESSED_IMAGE:
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        else:
            img = np_arr.reshape((480, 848, 3)) 
        if img is None: return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

    def preprocess_depth(self, depth_bytes):
        """
        🔥 [修正版] 深度图解码与预处理
        输出: (H, W, 3) uint8 格式，范围 0-255
        这样可以完美兼容 get_real_obs_dict 的处理流程
        """
        if depth_bytes is None: return None
        np_arr = np.frombuffer(depth_bytes, np.uint8)
        
        # 1. 解码
        depth = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        if depth is None and len(np_arr) > 12: 
            depth = cv2.imdecode(np_arr[12:], cv2.IMREAD_UNCHANGED)
        if depth is None: return None

        # 2. 缩放
        depth = cv2.resize(depth, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        
        # 3. 归一化与截断 (0.0 - 1.0)
        depth = depth.astype(np.float32) / MAX_DEPTH_MM
        depth = np.clip(depth, 0.0, 1.0)
        
        # 4. 🔥 [关键修改] 转回 uint8 (0-255)
        depth_uint8 = (depth * 255).astype(np.uint8)

        # 5. 🔥 [关键修改] 维度调整 (H, W) -> (H, W, 3)
        depth_uint8 = depth_uint8[..., None] 
        depth_uint8 = np.repeat(depth_uint8, 3, axis=2) 

        return depth_uint8

    # ==========================================================================
    # 📥 观测获取 (🔥 之前缺失的函数)
    # ==========================================================================
    def get_observation(self):
        # 1. 请求数据
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj() 
        if data is None: return None
        
        # 2. RGB 解码
        raw_img1 = self.decode_rgb(data.get('img')) 
        if raw_img1 is None: return None
        
        raw_img2 = None
        if self.use_second_camera:
            raw_img2 = self.decode_rgb(data.get('img_second'))
            if raw_img2 is None: return None
            
        # 3. 深度处理
        proc_depth1 = None
        if self.use_depth:
            proc_depth1 = self.preprocess_depth(data.get('depth'))
            if proc_depth1 is None: return None

        proc_depth2 = None
        if self.use_depth_second:
            proc_depth2 = self.preprocess_depth(data.get('depth_second'))
            if proc_depth2 is None: return None

        # 4. 🔥 [核心修复] Pose 智能切片
        ros_pose = data['pose'] 
        n_pose = len(ros_pose)
        
        model_input_pose = None

        # 情况 A: 完美匹配 (ROS Agent 已经只发了左臂数据 8维)
        if n_pose == self.obs_pose_dim:
            model_input_pose = ros_pose
        
        # 情况 B: 全量数据 (ROS Agent 发了 18维，需要切片)
        elif n_pose == 18:
            SLICE_L_ARM = slice(0, 7)
            SLICE_HEAD  = slice(14, 16)
            SLICE_L_GRIP = slice(16, 17)
            SLICE_R_ARM = slice(7, 14)
            SLICE_R_GRIP = slice(17, 18)

            components = []
            if CONTROL_MODE == 'left':
                components.append(ros_pose[SLICE_L_ARM])   
                if self.has_head: components.append(ros_pose[SLICE_HEAD]) 
                components.append(ros_pose[SLICE_L_GRIP])   
            elif CONTROL_MODE == 'right':
                components.append(ros_pose[SLICE_R_ARM])   
                if self.has_head: components.append(ros_pose[SLICE_HEAD]) 
                components.append(ros_pose[SLICE_R_GRIP])   
            elif CONTROL_MODE == 'dual':
                components.append(ros_pose[SLICE_L_ARM])   
                components.append(ros_pose[SLICE_R_ARM])   
                if self.has_head: components.append(ros_pose[SLICE_HEAD]) 
                components.append(ros_pose[SLICE_L_GRIP])   
                components.append(ros_pose[SLICE_R_GRIP])   
            
            model_input_pose = np.concatenate(components)
        else:
            print(f"❌ 错误: ROS 数据维度异常! 收到了 {n_pose}, 但模型需要 {self.obs_pose_dim}")
            return None

        # 5. 构造 RGB 字典
        env_obs = {
            'image': raw_img1[None, ...], 
            'agent_pos': model_input_pose[None, ...] 
        }
        if self.use_second_camera:
            env_obs['image_second'] = raw_img2[None, ...]
            
        # 🔥 放入深度图
        if self.use_depth:
            env_obs['depth'] = proc_depth1[None, ...]
        if self.use_depth_second:
            env_obs['depth_second'] = proc_depth2[None, ...]

        # 6. 调用官方工具
        obs_dict = get_real_obs_dict(env_obs=env_obs, shape_meta=self.cfg.task.shape_meta)
        
        # 7. 返回结果
        result = {
            'image': obs_dict['image'][0],
            'agent_pos': obs_dict['agent_pos'][0],
        }
        if self.use_depth: result['depth'] = obs_dict['depth'][0]
        if self.use_second_camera: result['image_second'] = obs_dict['image_second'][0]
        if self.use_depth_second:  result['depth_second'] = obs_dict['depth_second'][0]
        
        return result

    # ==========================================================================
    # 📤 动作发送
    # ==========================================================================
    def send_action(self, action):
        is_safe = True
        n_dim = len(action)
        current_pose = action[0:7]
        current_grip = action[-1] 
        
        # 电子围栏
        if CONTROL_MODE == 'left':
            if current_pose[0] < LIMIT_LEFT_X_MIN or current_pose[1] > LIMIT_LEFT_Y_MAX: is_safe = False
        elif CONTROL_MODE == 'right':
            if current_pose[0] < LIMIT_RIGHT_X_MIN or current_pose[1] < LIMIT_RIGHT_Y_MIN: is_safe = False
        elif CONTROL_MODE == 'dual':
            if action[0] < LIMIT_LEFT_X_MIN: is_safe = False
            if action[7] < LIMIT_RIGHT_X_MIN: is_safe = False

        if n_dim in [10, 18]:
            h_idx = 7 if n_dim == 10 else 14
            h_yaw, h_pitch = action[h_idx], action[h_idx+1]
            if abs(h_yaw) > LIMIT_HEAD_YAW or h_pitch < LIMIT_HEAD_PITCH_UP or h_pitch > LIMIT_HEAD_PITCH_DOWN:
                is_safe = False

        action[-1] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, current_grip))
        if CONTROL_MODE == 'dual':
             idx = 17 if n_dim == 18 else 15
             action[idx] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, action[idx]))

        if not is_safe:
            print("⚠️ 动作超出安全范围，已拦截")
            return

        try:
           msg_body = pickle.dumps(action)
           msg = b"ACTION" + msg_body
           self.socket.send(msg, flags=0) 
           response = self.socket.recv() 
           if response != b"OK":
               print(f"⚠️ 警告: ROS Agent 返回异常 -> {response}")

        except zmq.ZMQError as e:
            print("\n" + "❌"*20)
            print(f"❌ 通信严重错误 (ZMQError): {e}")
            if e.errno == zmq.EFSM:
                print("   👉 原因: [状态机错乱] 建议重启 inference_node.py")
            elif e.errno == zmq.EAGAIN:
                print("   👉 原因: [超时] ROS Agent 未响应")
            elif e.errno == 111 or "Connection refused" in str(e): 
                 print("   👉 原因: [连接被拒] 请先启动 ros_agent.py")
            print("❌"*20 + "\n")

        except Exception as e:
            print(f"❌ 发送动作未知错误: {type(e).__name__}: {e}")

    # ==========================================================================
    # 🔄 主循环
    # ==========================================================================
    def run(self):
        print("🔄 进入推理循环...")
        dt = 1.0 / CONTROL_RATE
        t_start = time.monotonic()
        
        while True:
            t_end = t_start + dt
            self.loop_count += 1 

            # 1. 获取观测
            obs_data = self.get_observation()
            
            if obs_data is None:
                if self.loop_count % 20 == 0: print("⏳ 等待 ROS 数据...")
                time.sleep(0.1) 
                t_start = time.monotonic() 
                continue
            
            # 2. 填充历史 Buffer
            fill_steps = self.n_obs_steps if len(self.obs_image_deque) == 0 else 1
            
            for _ in range(fill_steps):
                self.obs_image_deque.append(obs_data['image'])
                self.obs_state_deque.append(obs_data['agent_pos'])
                if self.use_second_camera: 
                    self.obs_image_second_deque.append(obs_data['image_second'])
                if self.use_depth: 
                    self.obs_depth_deque.append(obs_data['depth'])
                if self.use_depth_second:
                    self.obs_depth_second_deque.append(obs_data['depth_second'])
            
            # 3. 模型推理
            if len(self.action_queue) == 0:
                obs_batch = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                if self.use_second_camera:
                    obs_batch['image_second'] = torch.from_numpy(np.stack(self.obs_image_second_deque)).unsqueeze(0).to(self.device)
                
                if self.use_depth:
                    # 这里的 stack 结果是 (T, 3, H, W)，unsqueeze 后变成 (1, T, 3, H, W)
                    obs_batch['depth'] = torch.from_numpy(np.stack(self.obs_depth_deque)).unsqueeze(0).to(self.device)
                if self.use_depth_second:
                    obs_batch['depth_second'] = torch.from_numpy(np.stack(self.obs_depth_second_deque)).unsqueeze(0).to(self.device)

                t_infer_start = time.time() 
                
                try:
                    with torch.no_grad():
                        action_dict = self.policy.predict_action(obs_batch)
                except RuntimeError as e:
                    err_msg = str(e)
                    print("\n" + "❌"*20)
                    print(f"❌ 致命错误: 模型推理失败")
                    print(f"📄 详情: {err_msg}")
                    print("-" * 40)
                    print("🔍 [调试现场 - 输入数据形状]:")
                    for key, value in obs_batch.items():
                        if hasattr(value, 'shape'):
                            print(f"   ➡️  {key}: {value.shape}")
                    print("❌"*20 + "\n")
                    time.sleep(5)
                    continue

                t_infer_end = time.time()
                print(f"⚡ 推理耗时: {(t_infer_end - t_infer_start)*1000:.1f} ms")
                
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                for i in range(EXEC_STEPS): self.action_queue.append(pred[i])

            # 4. 执行动作
            action = self.action_queue.popleft()
            self.send_action(action)
            
            if self.loop_count % 10 == 0:
                print(f"✅ [Step {self.loop_count}] Mode:[{CONTROL_MODE}]")

            # 5. 控频
            t_now = time.monotonic()
            remaining_time = t_end - t_now
            if remaining_time > 0: 
                precise_sleep(remaining_time)
            
            t_start = t_end

if __name__ == "__main__":
    client = InferenceClient()
    client.run()