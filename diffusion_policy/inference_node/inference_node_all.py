##conda activate robodiff  ：为了加载模型且跳过代码中黄色警告（使用robodiff环境即可加载处黄线的类）
##建议参考diffusion_policy/real_world/: 这里是官方的硬件驱动（RealSense, Spacemouse）。（建议保留，以此为参考写你自己的推理代码）
##conda activate robodiff && python3 inference_node.py

##环境：Conda robodiff (Python 3.9)
##命令：conda activate robodiff && python inference_node.py
##作用：负责运行 AI 模型，通过 ZMQ 遥控终端 1。
###接受rosagent发送过来的图像和位姿，输出位姿给rosagent。



#完整18维顺序: [L(7), R(7), H(2), GL(1), GR(1)]
#适配性高，只要有模型（至少含有主相机数据的训练+任意纬度动作），都可以适配进行推理。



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

# 引入官方高精度睡眠工具，确保控制频率稳定 (消除系统调度误差)
from diffusion_policy.common.precise_sleep import precise_sleep

# 引入官方的观测处理工具 (负责图像的 Resize, Crop, Normalize)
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

# 1. 模型路径 (.ckpt 文件包含权重和配置)
CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.12.23/01.06.28_train_diffusion_unet_hybrid_my_robot_taskF_left/checkpoints/epoch=0050-train_loss=0.019.ckpt'

# 2. 控制参数
MAX_STEPS = 16       # 动作视窗大小：模型一次预测未来 16 步动作  # 预测视界 (Prediction Horizon)：模型一次推理会预测未来多少步的动作。
EXEC_STEPS = 8       # 执行步数：虽然预测 16 步，但我们只执行前 8 步 ，然后再次推理，这样更鲁棒。
CONTROL_RATE = 5.0  # 控制频率：5Hz （1s五次）(即每 200ms 循环一次)
# 5Hz 锁定：使用 precise_sleep (高精度睡眠) 替代普通的 time.sleep。
# 原理：它会计算推理消耗的时间，动态调整睡眠时间。
# 例如：目标 200ms 一次。如果推理用了 180ms，它就只睡 20ms。
# 这保证了控制循环严格稳定在 5Hz，避免了时间漂移。
# 3. 图像解码开关 (True=接收JPEG流自己解压; False=接收Raw Bytes)
IS_COMPRESSED_IMAGE = True 

# 4. DDIM 加速配置（用于加快推理速度）
# True: 启用 DDIM 加速 (推荐，推理快)（去噪10-20步获得位姿规划）
# False: 使用训练时的默认调度器 (通常是 DDPM，推理慢但精度最高，去噪100步才能获得位姿规划)
USE_DDIM = True      # 是否启用加速
# 建议范围: 10 - 20。太低(5)会导致动作变形，太高(50)就没有加速意义了。
# 默认 15 是速度与质量的最佳平衡点。
DDIM_STEPS = 10      # 推理步数：从默认的 100 步压缩到 15 步，速度提升约 6 倍，精度略降但够用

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
        # 建立 REQ (Request) 客户端，向 ros_agent (Rep) 发送请求
        print("🔌 正在连接 ROS Bridge (ros_agent.py)...")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ) 
        self.socket.connect("ipc:///tmp/ros_dp_socket")
        print("✅ ZMQ 连接建立成功！")
        
        # --- 2. 模型加载 ---
        print(f"🧠 正在加载模型: {CHECKPOINT_PATH}")
        self.device = torch.device('cuda') 
        
        # 使用 dill 加载 pickle 文件 (支持复杂的 Python 对象)
        payload = torch.load(open(CHECKPOINT_PATH, 'rb'), pickle_module=dill, map_location='cpu')
        self.cfg = payload['cfg'] 
        
        # 实例化 Workspace (恢复训练环境)
        try:
            cls = hydra.utils.get_class(self.cfg._target_)
            workspace = cls(self.cfg)
        except ImportError:
            # 回退兼容逻辑
            from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace
            workspace = TrainDiffusionUnetHybridWorkspace(self.cfg)
            
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # 选择权重 (EMA 权重通常更平滑、鲁棒)
        if self.cfg.training.use_ema:
            self.policy = workspace.ema_model
            print("✅ 已加载 EMA 权重")
        else:
            self.policy = workspace.model
            print("✅ 已加载 Standard 权重")
            
        self.policy.to(self.device) 
        self.policy.eval() 

        # --- DDIM 调度器替换 (加速推理) ---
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
        # 🔥 模型自检 (Model Introspection)
        # ============================================================
        # 自动读取ckpt模型所需的输入形状，决定是否需要头部数据
        shape_meta = self.cfg.task.shape_meta
        obs_shape = shape_meta['obs']
        action_shape = shape_meta['action']

        print("\n" + "="*40)
        print(f"🔍 当前运行模式: 【{CONTROL_MODE.upper()}】")
        
        self.use_second_camera = 'image_second' in obs_shape
        print(f"  👁️ 视觉模式: {'【双目】' if self.use_second_camera else '【单目】'}")

        self.obs_pose_dim = obs_shape['agent_pos']['shape'][0]
        self.action_dim = action_shape['shape'][0]
        print(f"  📥 导入的ckpt的模型输入维度: {self.obs_pose_dim}D", end=" ")
        
        # 智能判断是否带头: 
        # 10D = 单臂(7)+头(2)+爪(1)
        # 18D = 双臂(14)+头(2)+双爪(2)
        # 8D/16D = 无头模式
        self.has_head = (self.obs_pose_dim in [10, 18]) 
        if self.has_head: print("(包含头部)")
        else: print("(不含头部 - 自动跳过 ROS 发来的头部数据)")
        
        print(f"  📤 模型输出维度: {self.action_dim}D")
        print("="*40 + "\n")

        # --- 3. 初始化历史缓冲区 (Deque) ---
        # Diffusion Policy 需要过去 N 帧的观测作为输入
        self.n_obs_steps = self.cfg.n_obs_steps
        self.obs_image_deque = collections.deque(maxlen=self.n_obs_steps)
        if self.use_second_camera:
            self.obs_image_second_deque = collections.deque(maxlen=self.n_obs_steps)
        else:
            self.obs_image_second_deque = None   
        self.obs_state_deque = collections.deque(maxlen=self.n_obs_steps)
        self.action_queue = collections.deque(maxlen=MAX_STEPS)
        
        print(f"🚀 系统就绪!")

    def decode_image(self, img_bytes):
        """辅助函数：将 ROS 传来的字节流解码为 RGB 图像"""
        if img_bytes is None: return None
        np_arr = np.frombuffer(img_bytes, np.uint8)
        if IS_COMPRESSED_IMAGE:
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        else:
            img = np_arr.reshape((480, 848, 3)) 
        if img is None: return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # OpenCV默认BGR，模型需要RGB

    def get_observation(self):
        """
        🔥 [核心逻辑] 智能切片与组装
        根据 CONTROL_MODE 从 ROS 的标准数据包中提取所需部分
        """
        # 1. 向 ROS Agent 请求数据
        self.socket.send(b"GET_OBS")
        data = self.socket.recv_pyobj()
        if data is None: return None, None, None
        
        # 2. 图像解码
        raw_img1 = self.decode_image(data.get('img')) 
        if raw_img1 is None: return None, None, None
        
        raw_img2 = None
        if self.use_second_camera:
            raw_img2 = self.decode_image(data.get('img_second'))
            if raw_img2 is None: return None, None, None
        
        # 3. Pose 提取与切片
        # ROS Agent 总是发送 18维标准数据: 
        # [左臂(0-7), 右臂(7-14), 头(14-16), 左爪(16), 右爪(17)]
        # 即使头部被禁用，ROS Agent 也会填入 0.0 占位，保证索引不变
        ros_pose = data['pose'] 
        model_input_pose = None
        
        # 🔥 [修改] 增强报错信息
        if len(ros_pose) < 18:
            print("\n" + "❌"*20)
            print(f"❌ 严重错误: ROS 数据维度不足 18")
            print(f"   📉 ros_agent.py发送了: {len(ros_pose)} 维")
            print(f"   📉 ros_agent.py发送的具体数据内容: {ros_pose}")
            print(f"   👉 原因: ros_agent.py 没有进行 [0.0] 补全。")
            print(f"   💡 解决: 请检查 ros_agent.py 的 zmq_loop 函数，确保 combined_state 始终是 18 维。")
            print("❌"*20 + "\n")
            return None, None, None

        # 定义切片索引 (为了代码可读性)
        SLICE_L_ARM = slice(0, 7)
        SLICE_R_ARM = slice(7, 14)
        SLICE_HEAD  = slice(14, 16)
        SLICE_L_GRIP = slice(16, 17)
        SLICE_R_GRIP = slice(17, 18)

        # 准备数据组件
        components = []
        
        # --- 根据模式拼装 ---
        if CONTROL_MODE == 'left':
            # 取左臂
            components.append(ros_pose[SLICE_L_ARM])   
            # 只有当模型需要头部时，才取头部数据
            if self.has_head:
                components.append(ros_pose[SLICE_HEAD]) 
            # 取左爪
            components.append(ros_pose[SLICE_L_GRIP])   

        elif CONTROL_MODE == 'right':
            # 🔥 关键：取右臂并放到最前面
            # 这样单臂模型会以为它在控制"主手臂"
            components.append(ros_pose[SLICE_R_ARM])   
            if self.has_head:
                components.append(ros_pose[SLICE_HEAD]) 
            components.append(ros_pose[SLICE_R_GRIP])   

        elif CONTROL_MODE == 'dual':
            # 双臂全量
            components.append(ros_pose[SLICE_L_ARM])   
            components.append(ros_pose[SLICE_R_ARM])   
            if self.has_head:
                components.append(ros_pose[SLICE_HEAD]) 
            components.append(ros_pose[SLICE_L_GRIP])   
            components.append(ros_pose[SLICE_R_GRIP])   

        # 拼接成最终输入向量
        model_input_pose = np.concatenate(components)

        # 4. 构造符合 Diffusion Policy 要求的字典
        env_obs = {
            'image': raw_img1[None, ...], 
            'agent_pos': model_input_pose[None, ...] 
        }
        if self.use_second_camera:
            env_obs['image_second'] = raw_img2[None, ...]

        # 5. 调用官方工具进行 Resize/Crop/Normalize
        obs_dict = get_real_obs_dict(env_obs=env_obs, shape_meta=self.cfg.task.shape_meta)
        
        return obs_dict['image'][0], (obs_dict['image_second'][0] if self.use_second_camera else None), obs_dict['agent_pos'][0]

    def send_action(self, action):
        """
        🔥 [核心逻辑] 动作发送与安全检查
        1. 直接发送原始维度 (8D/10D/16D/18D)，不进行补全。
        2. 动态安全检查：根据当前数据是否包含头部，决定是否检查头部限位。
        """
        is_safe = True
        n_dim = len(action)
        
        # 1. 提取基础数据 
        # 假设前7位总是机械臂 Pose (单臂是唯一的臂，双臂是左臂)
        current_pose = action[0:7]
        # 倒数第一位总是当前控制侧的夹爪
        current_grip = action[-1] 
        
        # 2. 机械臂电子围栏检查
        if CONTROL_MODE == 'left':
            if current_pose[0] < LIMIT_LEFT_X_MIN or current_pose[1] > LIMIT_LEFT_Y_MAX: is_safe = False
        elif CONTROL_MODE == 'right':
            if current_pose[0] < LIMIT_RIGHT_X_MIN or current_pose[1] < LIMIT_RIGHT_Y_MIN: is_safe = False
        elif CONTROL_MODE == 'dual':
            # 双臂检查: 左臂在 0-7, 右臂在 7-14
            if action[0] < LIMIT_LEFT_X_MIN: is_safe = False
            if action[7] < LIMIT_RIGHT_X_MIN: is_safe = False

        # 3. 头部限位检查 
        # [关键]: 只有维度显示"带头"时才检查，避免在 8维/16维 模式下索引越界
        # 单臂带头=10维, 双臂带头=18维
        if n_dim == 10:
            h_yaw, h_pitch = action[7], action[8]
            if abs(h_yaw) > LIMIT_HEAD_YAW or h_pitch < LIMIT_HEAD_PITCH_UP or h_pitch > LIMIT_HEAD_PITCH_DOWN:
                is_safe = False
        elif n_dim == 18:
            h_yaw, h_pitch = action[14], action[15]
            if abs(h_yaw) > LIMIT_HEAD_YAW or h_pitch < LIMIT_HEAD_PITCH_UP or h_pitch > LIMIT_HEAD_PITCH_DOWN:
                is_safe = False

        # 4. 夹爪限制 (原位修改数值，防止过大/过小)
        action[-1] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, current_grip))
        
        if CONTROL_MODE == 'dual': 
             # 双臂模式下，还需要检查右爪
             # 如果是 18维(带头)，右爪在 17
             # 如果是 16维(无头)，右爪在 15
             idx = 17 if n_dim == 18 else 15
             action[idx] = max(LIMIT_GRIPPER_MIN, min(LIMIT_GRIPPER_MAX, action[idx]))

        if not is_safe:
            print("⚠️ 动作超出安全范围，已拦截")
            return

        # 5. 发送数据
        # === 增强诊断版) ===
        try:
           # 1. 序列化数据
           msg_body = pickle.dumps(action)
           msg = b"ACTION" + msg_body
           
           # 2. 发送请求
           self.socket.send(msg, flags=0) # flags=0 表示阻塞发送
           
           # 3. 等待确认 (这里最容易卡住或报错)
           # 建议：如果不想无限死等，可以设置 socket.setsockopt(zmq.RCVTIMEO, 2000) # 2秒超时
           response = self.socket.recv() 
           
           if response != b"OK":
               print(f"⚠️ 警告: ROS Agent 返回异常 -> {response}")

        except zmq.ZMQError as e:
            # 🔥 针对 ZMQ 的详细诊断
            print("\n" + "❌"*20)
            print(f"❌ 通信严重错误 (ZMQError): {e}")
            
            if e.errno == zmq.EFSM:
                print("   👉 原因: [状态机错乱]")
                print("      你可能在上一次循环中 '发了请求但没收回信'，导致 ZMQ 卡死。")
                print("      💡 建议: 重启 inference_node.py，这通常能解决问题。")
            
            elif e.errno == zmq.EAGAIN:
                print("   👉 原因: [超时]")
                print("      ROS Agent 太久没有回复。")
                print("      💡 建议: 检查 ros_agent.py 是否还活着？")
                
            elif e.errno == 111 or "Connection refused" in str(e): # ECONNREFUSED
                 print("   👉 原因: [连接被拒]")
                 print("      找不到 ROS Agent。")
                 print("      💡 建议: 请先启动 ros_agent.py，或者检查 /tmp/ros_dp_socket 是否存在。")
            
            else:
                print("   👉 原因: 其他 ZMQ 底层错误。建议重启双方脚本。")
            
            print("❌"*20 + "\n")
            
            # 遇到通信错误，通常需要重置 Socket，这里简单粗暴点：建议用户重启
            # 也可以在这里写 self.reset_socket() 逻辑，但比较复杂

        except pickle.PicklingError as e:
            print(f"❌ 数据序列化错误: {e}")
            print("   👉 你的 action 数据里包含了无法被 Pickle 打包的对象（比如 lambda 函数等）。")

        except Exception as e:
            # 其他未知错误
            print(f"❌ 发送动作未知错误: {type(e).__name__}: {e}")

    def run(self):
        print("🔄 进入推理循环...")
        dt = 1.0 / CONTROL_RATE
        t_start = time.monotonic()
        
        while True:
            t_end = t_start + dt
            self.loop_count += 1 

            # 1. 获取观测
            img1, img2, pose = self.get_observation()
            
            if img1 is None:
                if self.loop_count % 20 == 0: print("⏳ 等待 ROS 数据...")
                time.sleep(0.1) 
                t_start = time.monotonic() 
                continue
            
            # 2. 填充历史 Buffer
            if len(self.obs_image_deque) == 0:
                # 第一次填充，复制 N 份填满
                for _ in range(self.n_obs_steps):
                    self.obs_image_deque.append(img1)
                    self.obs_state_deque.append(pose)
                    if self.use_second_camera: self.obs_image_second_deque.append(img2)
            else:
                # 后续填充，挤出最旧的一帧
                self.obs_image_deque.append(img1)
                self.obs_state_deque.append(pose)
                if self.use_second_camera: self.obs_image_second_deque.append(img2)
            
            # 3. 模型推理 (当动作队列为空时)
            if len(self.action_queue) == 0:
                # 准备 Batch 数据 (Batch Size = 1)
                obs_dict = {
                    'image': torch.from_numpy(np.stack(self.obs_image_deque)).unsqueeze(0).to(self.device),
                    'agent_pos': torch.from_numpy(np.stack(self.obs_state_deque)).unsqueeze(0).to(self.device)
                }
                if self.use_second_camera:
                    obs_dict['image_second'] = torch.from_numpy(np.stack(self.obs_image_second_deque)).unsqueeze(0).to(self.device)
                
                t_infer_start = time.time() 
                try:
                    with torch.no_grad():
                        action_dict = self.policy.predict_action(obs_dict)
                except RuntimeError as e:
                    err_msg = str(e)
                    print("\n" + "❌"*20)
                    print(f"❌ 致命错误: 模型推理失败 (RuntimeError)")
                    print(f"📄 错误详情: {err_msg}")
                    print("-" * 40)
                    
                    # --- 🕵️ 自动诊断模块 ---
                    print("🔍 [调试现场 - 输入数据形状]:")
                    for key, value in obs_dict.items():
                        if hasattr(value, 'shape'):
                            print(f"   ➡️  {key}: {value.shape} (dtype={value.dtype})")
                        else:
                            print(f"   ➡️  {key}: {type(value)}")

                    print("-" * 40)
                    print("💡 [智能解决建议]:")
                    
                    # 诊断 1: 维度/形状不匹配
                    if "size" in err_msg or "shape" in err_msg or "match" in err_msg:
                        print("   👉 **维度不匹配**！请重点检查以下几点：")
                        print("      1. 图像分辨率：模型需要的大小 vs 实际传入的大小。")
                        print(f"         (检查 real_inference_util.py 是否正确裁剪了图片)")
                        print(f"      2. 状态维度 (agent_pos)：")
                        print(f"         当前传入是 {obs_dict['agent_pos'].shape[1]}维，请确认模型是否也是训练的这个维度？")
                        print(f"         (单臂通常10/8维，双臂通常18/16维)")

                    # 诊断 2: 设备不匹配
                    elif "device" in err_msg:
                        print("   👉 **设备不匹配** (CPU vs GPU)。")
                        print("      请检查 tensor.to(self.device) 代码是否漏写。")

                    # 诊断 3: 显存不足
                    elif "memory" in err_msg:
                        print("   👉 **显存不足** (OOM)。")
                        print("      请关闭其他占用显存的程序，或重启计算机。")
                    
                    else:
                        print("   👉 未知错误，请截图错误详情询问开发者。")
                    
                    print("❌"*20 + "\n")
                    
                    # 遇到这种错误通常无法恢复，建议休眠更久以免刷屏，或者直接抛出
                    time.sleep(5)
                    continue
                t_infer_end = time.time()
                print(f"⚡ 推理耗时: {(t_infer_end - t_infer_start)*1000:.1f} ms")
                
                # 提取动作并填入队列 (Receding Horizon Control)
                pred = action_dict['action'].cpu().numpy().squeeze(0)
                for i in range(EXEC_STEPS): self.action_queue.append(pred[i])

            # 4. 执行动作 (取队首动作发送)
            action = self.action_queue.popleft()
            self.send_action(action)
            
            # 5. 状态打印
            if self.loop_count % 10 == 0:
                print(f"✅ [Step {self.loop_count}] Mode:[{CONTROL_MODE}] | ActDim:{len(action)}")

            # 6. 精确控频
            t_now = time.monotonic()
            remaining_time = t_end - t_now
            
            if remaining_time > 0: 
                precise_sleep(remaining_time)
            else:
                lag_ms = abs(remaining_time) * 1000
                # 滞后超过 2ms 且确实超时，才打印，防止轻微抖动刷屏
                if lag_ms > 2.0:
                    print("\n" + "!"*50)
                    print(f"⚠️  [警告] 循环严重超时! 滞后 {lag_ms:.1f} ms")
                    print(f"⚠️  目标频率: {CONTROL_RATE}Hz (要求每 {1000/CONTROL_RATE:.1f}ms 循环一次)")
                    
                    print("\n💡 [解决方案建议]:")
                    print(f"1. 降低控制频率: 当前 {CONTROL_RATE}Hz -> 尝试 {max(1.0, CONTROL_RATE - 1.0)}Hz")
                    print(f"2. 减少推理步数: 当前 DDIM_STEPS={DDIM_STEPS} -> 尝试 {max(1, DDIM_STEPS - 2)}")
                    print(f"3. 检查图像大小: 确保 ROS 发来的图片不要过大 (当前已开启解码: {IS_COMPRESSED_IMAGE})")
                    print(f"4. 检查系统负载: 使用 'nvidia-smi' 或 'htop' 查看是否有其他进程占用资源")
                    print("!"*50 + "\n")

            t_start = t_end

if __name__ == "__main__":
    client = InferenceClient()
    client.run()