###目前仅处理一个图像话题,官方代码的 ResNet 默认对一个图像话题的处理是 3 通道的，想录制多个相机画面后续再说（该代码和yaml文件都会改变）。
###每次mcap录制时：眼在手上的相机位置是本来就会改变的。但是其他类型的相机不可以改变位置，对于眼在手外的相机：在整个训练数据录制期间，相机相对于机器人基座（Robot Base）的物理位置和角度，必须保持绝对固定。

###########注意！！！！！！！！！！
#####必须补齐时间戳！！！！！！！t = timestamp * 1e-9  # 将纳秒转换为秒
###脚本执行后把结果发给ai判断是否zarr可用来训练！！！
###########注意！！！！！！！！！！


#十维 + 第二个相机
#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)

import os
import zarr
import numpy as np
import cv2
from glob import glob
from pathlib import Path 
import shutil
import pickle

# 引入 ROS Bags High Level API
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

# 引入 SciPy 库
from scipy.spatial.transform import Slerp, Rotation as R
from scipy.interpolate import interp1d

# ==============================================================================
# 用户配置区域 (USER CONFIG)
# ==============================================================================

# 1. 输入路径
# INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_A_or_C/'
INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_D'

# 2. 输出路径
OUTPUT_ZARR = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataD.zarr' # 改个名区分一下

# 3. Topic 设置
# 🔥 相机 1 (主相机 - ZED)
TOPIC_IMG_1 = '/zed/zed_node/rgb/color/rect/image/compressed'
# 🔥 相机 2 (副相机 - 新增)
TOPIC_IMG_2 = '/camera/camera/color/image_rect_raw/compressed'

TOPIC_POSE = '/motion_control/pose_ee_arm_left'
TOPIC_HEAD = '/head/joint_states'
TOPIC_GRIPPER = '/hdas/feedback_gripper_left'

HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']
GRIPPER_JOINT_NAME = 'gripper_left_joint'

# 4. 数据类型开关
IS_COMPRESSED_IMAGE = True 
IS_ODOMETRY = False          

# 5. 图像处理规格 (两个相机统一尺寸，或者你可以分别为它们定义尺寸)
IMG_W, IMG_H = 320, 240
# ==============================================================================

def process_image_msg(msg, is_compressed):
    """辅助函数：通用图像解码与缩放"""
    np_arr = np.frombuffer(msg.data, dtype=np.uint8)
    if is_compressed:
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) 
    else:
        try:
            img = np_arr.reshape((msg.height, msg.width, -1))
        except ValueError:
            return None

    if img is None: return None

    # Resize & Convert
    img = cv2.resize(img, (IMG_W, IMG_H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def read_mcap_data(mcap_path):
    """
    读取单个 mcap 文件，提取 五路数据 (图1, 图2, 臂, 头, 爪)
    """
    print(f"Processing: {mcap_path}")
    
    # 初始化列表
    img1_ts, img1_data = [], []
    img2_ts, img2_data = [], [] # 🔥 新增相机2
    pose_ts, pose_data = [], [] 
    head_ts, head_data = [], [] 
    grip_ts, grip_data = [], [] 

    with AnyReader([Path(mcap_path)]) as reader:
        # 🔥 监听列表加入 TOPIC_IMG_2
        target_topics = [TOPIC_IMG_1, TOPIC_IMG_2, TOPIC_POSE, TOPIC_HEAD, TOPIC_GRIPPER]
        connections = [x for x in reader.connections if x.topic in target_topics]
        
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            try:
                msg = reader.deserialize(rawdata, connection.msgtype)
                t = timestamp * 1e-9 # 纳秒转秒
                
                # --- A1. 处理主相机 ---
                if connection.topic == TOPIC_IMG_1:
                    img = process_image_msg(msg, IS_COMPRESSED_IMAGE)
                    if img is not None:
                        img1_ts.append(t)
                        img1_data.append(img)
                
                # --- A2. 🔥 处理副相机 ---
                elif connection.topic == TOPIC_IMG_2:
                    img = process_image_msg(msg, IS_COMPRESSED_IMAGE)
                    if img is not None:
                        img2_ts.append(t)
                        img2_data.append(img)

                # --- B. 处理机械臂位姿 ---
                elif connection.topic == TOPIC_POSE:
                    p = msg.pose.pose if IS_ODOMETRY else msg.pose
                    if p:
                        pose = [p.position.x, p.position.y, p.position.z,
                                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                        pose_ts.append(t)
                        pose_data.append(pose)
                
                # --- C. 处理头部关节 ---
                elif connection.topic == TOPIC_HEAD:
                    current_joints = []
                    found_all = True
                    try:
                        for target_joint in HEAD_JOINT_NAMES:
                            if target_joint in msg.name:
                                idx = msg.name.index(target_joint)
                                current_joints.append(msg.position[idx])
                            else:
                                found_all = False
                                break
                        if found_all:
                            head_ts.append(t)
                            head_data.append(current_joints)
                    except ValueError: pass
                
                # --- D. 处理夹爪数据 ---
                elif connection.topic == TOPIC_GRIPPER:
                    val = None
                    if hasattr(msg, 'name') and GRIPPER_JOINT_NAME in msg.name:
                        try:
                            idx = msg.name.index(GRIPPER_JOINT_NAME)
                            val = msg.position[idx]
                        except: pass
                    elif hasattr(msg, 'position') and len(msg.position) > 0:
                        val = msg.position[0]
                    
                    if val is not None:
                        grip_ts.append(t)
                        # 归一化 0-100 -> 0-1
                        normalized_val = float(val) / 100.0
                        grip_data.append([normalized_val]) 

            except Exception as e:
                # print(f"Error: {e}") 
                continue

    # 返回 10 个数组 (5对)
    return (np.array(img1_ts), np.array(img1_data), 
            np.array(img2_ts), np.array(img2_data), # 🔥 新增
            np.array(pose_ts), np.array(pose_data),
            np.array(head_ts), np.array(head_data),
            np.array(grip_ts), np.array(grip_data))

def synchronize_data(img1_ts, img1s, img2_ts, img2s, pose_ts, poses, head_ts, heads, grip_ts, grips):
    """
    核心步骤：5 个流 (双摄、手臂、头、爪) 的时间同步
    """
    # 基础检查
    if len(img1_ts) == 0 or len(pose_ts) == 0:
        print("警告: 缺少主数据。")
        return None, None, None
    if len(img2_ts) == 0:
        print(f"警告: 缺少副相机数据 ({TOPIC_IMG_2})。")
        return None, None, None # 严格模式，缺一不可

    # --- 1. 确定有效时间窗口 (五者交集) ---
    start_time = max(img1_ts[0], img2_ts[0], pose_ts[0], head_ts[0], grip_ts[0])
    end_time = min(img1_ts[-1], img2_ts[-1], pose_ts[-1], head_ts[-1], grip_ts[-1])

    # --- 2. 裁剪主相机 (作为主时钟 Master Clock) ---
    valid_mask = (img1_ts >= start_time) & (img1_ts <= end_time)
    img1_ts_clipped = img1_ts[valid_mask]
    img1s_clipped = img1s[valid_mask]

    if len(img1_ts_clipped) == 0:
        print("警告: 时间戳流之间没有重叠。")
        return None, None, None

    # --- 3. 🔥 副相机对齐 (Nearest Neighbor Matching) ---
    # 图像不能像位姿那样插值（会重影），必须找“最近的一帧”
    # 我们构建一个“时间 -> 索引”的映射函数
    # interp1d 输出浮点数索引，kind='nearest' 保证取整
    # 这里我们创建一个函数，输入主相机时间，输出副相机对应帧的索引
    idx_interp = interp1d(img2_ts, np.arange(len(img2_ts)), kind='nearest', bounds_error=False, fill_value=0)
    
    # 找到主相机每一帧对应的副相机索引
    matched_indices = idx_interp(img1_ts_clipped).astype(int)
    img2s_synced = img2s[matched_indices]

    # --- 4. 机械臂位姿插值 ---
    f_pos = interp1d(pose_ts, poses[:, :3], axis=0, kind='linear', fill_value="extrapolate")
    synced_arm_pos = f_pos(img1_ts_clipped)

    rotations = R.from_quat(poses[:, 3:])
    slerp = Slerp(pose_ts, rotations)
    synced_arm_rot = slerp(img1_ts_clipped).as_quat()

    # --- 5. 头部关节插值 ---
    f_head = interp1d(head_ts, heads, axis=0, kind='linear', fill_value="extrapolate")
    synced_head = f_head(img1_ts_clipped)
    
    # --- 6. 夹爪插值 ---
    f_grip = interp1d(grip_ts, grips, axis=0, kind='linear', fill_value="extrapolate")
    synced_grip = f_grip(img1_ts_clipped)

    # --- 7. 合并状态向量 (10维) ---
    # 状态维度依然是 10，因为相机不算在 state 里
    synced_state = np.concatenate([
        synced_arm_pos, 
        synced_arm_rot, 
        synced_head, 
        synced_grip
    ], axis=1) 

    # 返回: 图1, 图2, 状态
    return img1s_clipped, img2s_synced, synced_state

def save_to_official_zarr(img1_list, img2_list, state_list, action_list, output_path):
    """保存为 Zarr (双摄版)"""
    if len(img1_list) == 0:
        print("没有数据可保存！")
        return

    print(f"正在合并 {len(img1_list)} 个 episodes...")
    
    episode_ends = []
    current_idx = 0
    for img_seq in img1_list:
        current_idx += len(img_seq)
        episode_ends.append(current_idx)
    
    np_imgs1 = np.concatenate(img1_list, axis=0)
    np_imgs2 = np.concatenate(img2_list, axis=0) # 🔥
    np_states = np.concatenate(state_list, axis=0)
    np_actions = np.concatenate(action_list, axis=0)
    np_episode_ends = np.array(episode_ends, dtype=np.int64)
    
    print(f"Img1 维度: {np_imgs1.shape}")
    print(f"Img2 维度: {np_imgs2.shape}")
    print(f"State 维度: {np_states.shape} (预期: [N, 10])")

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"正在保存至 {output_path}...")
    root = zarr.open(output_path, mode='w')
    
    data_group = root.create_group('data')
    obs_group = data_group.create_group('obs') 
    
    # 🔥 保存两个图像数据集
    # 官方习惯：主视角叫 'image'，副视角可以叫 'image_secondary' 或 'image_wrist' 等
    # 这里我们叫 'image' 和 'image_second'
    print("写入主相机...")
    obs_group.create_dataset('image', data=np_imgs1, chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')
    
    print("写入副相机...")
    obs_group.create_dataset('image_second', data=np_imgs2, chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')

    print("写入状态和动作...")
    obs_group.create_dataset('agent_pos', data=np_states, dtype='float32')
    data_group.create_dataset('action', data=np_actions, dtype='float32')
    
    meta_group = root.create_group('meta')
    meta_group.create_dataset('episode_ends', data=np_episode_ends, dtype='int64')
    
    print("完成！")

def main():
    all_obs_imgs1 = []
    all_obs_imgs2 = [] # 🔥
    all_obs_states = []
    all_actions = []

    if os.path.isfile(INPUT_PATH):
        bag_files = [INPUT_PATH]
    else:
        bag_files = sorted(glob(os.path.join(INPUT_PATH, "*.mcap")))
    
    if not bag_files:
        print(f"❌ 错误: 找不到 .mcap 文件")
        return

    for bag_file in bag_files:
        # 1. 读取
        img1_ts, img1s, img2_ts, img2s, pose_ts, poses, head_ts, heads, grip_ts, grips = read_mcap_data(bag_file)
        
        # 2. 同步
        synced_img1s, synced_img2s, synced_states = synchronize_data(
            img1_ts, img1s, 
            img2_ts, img2s,
            pose_ts, poses, 
            head_ts, heads, 
            grip_ts, grips
        )
        
        if synced_img1s is None: continue

        # 3. 构建 Action
        # 舍弃最后一帧
        obs_img1s = synced_img1s[:-1]
        obs_img2s = synced_img2s[:-1]
        obs_states = synced_states[:-1]
        actions = synced_states[1:]

        all_obs_imgs1.append(obs_img1s)
        all_obs_imgs2.append(obs_img2s) # 🔥
        all_obs_states.append(obs_states)
        all_actions.append(actions)
        
        print(f"  -> {os.path.basename(bag_file)}: {len(obs_img1s)} 步 (10维 + 双摄)")
        
    save_to_official_zarr(all_obs_imgs1, all_obs_imgs2, all_obs_states, all_actions, OUTPUT_ZARR)

if __name__ == "__main__":
    main()