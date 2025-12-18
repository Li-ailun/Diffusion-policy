#十维
#4路输入 (一维头部图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)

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

# 1. 输入路径 (文件夹)
# INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_A_or_C/'
INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_D/'

# 2. 输出路径
OUTPUT_ZARR = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataE.zarr'

# 3. Topic 设置
TOPIC_IMG  = '/zed/zed_node/rgb/color/rect/image/compressed'
TOPIC_POSE = '/motion_control/pose_ee_arm_left'

# 头部关节
TOPIC_HEAD = '/head/joint_states'
HEAD_JOINT_NAMES = ['joint_yaw', 'joint_pitch']

# 🔥 新增：夹爪反馈 Topic 设置
TOPIC_GRIPPER = '/hdas/feedback_gripper_left' # 必须与录制时的反馈话题一致
# 🔥 新增：夹爪关节名称 (用于在 JointState 消息中查找数据)
# 请通过 ros2 topic echo /hdas/feedback_gripper_left 确认 name 字段
GRIPPER_JOINT_NAME = 'gripper_left_joint' # 或者是 'R1PRO_left_gripper_joint'，取决于驱动

# 4. 数据类型开关
IS_COMPRESSED_IMAGE = True 
IS_ODOMETRY = False          

# 5. 图像处理规格
IMG_W, IMG_H = 320, 240
# ==============================================================================

def read_mcap_data(mcap_path):
    """
    读取单个 mcap 文件，提取四路数据 (图, 臂, 头, 爪)
    """
    print(f"Processing: {mcap_path}")
    
    img_timestamps, img_data = [], []
    pose_timestamps, pose_data = [], [] # [x, y, z, qx, qy, qz, qw]
    head_timestamps, head_data = [], [] # [yaw, pitch]
    gripper_timestamps, gripper_data = [], [] # 🔥 [gripper_width]

    with AnyReader([Path(mcap_path)]) as reader:
        # 筛选我们需要的所有 Topic
        connections = [x for x in reader.connections if x.topic in [TOPIC_IMG, TOPIC_POSE, TOPIC_HEAD, TOPIC_GRIPPER]]
        
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            try:
                msg = reader.deserialize(rawdata, connection.msgtype)
                t = timestamp * 1e-9 # 纳秒转秒
                
                # --- A. 处理图像 ---
                if connection.topic == TOPIC_IMG:
                    np_arr = np.frombuffer(msg.data, dtype=np.uint8)
                    if IS_COMPRESSED_IMAGE:
                        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) 
                    else:
                        try:
                            img = np_arr.reshape((msg.height, msg.width, -1))
                        except ValueError:
                            continue

                    if img is None: continue

                    img = cv2.resize(img, (IMG_W, IMG_H))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    img_timestamps.append(t)
                    img_data.append(img)

                # --- B. 处理机械臂位姿 ---
                elif connection.topic == TOPIC_POSE:
                    p = msg.pose.pose if IS_ODOMETRY else msg.pose
                    if p:
                        pose = [p.position.x, p.position.y, p.position.z,
                                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                        pose_timestamps.append(t)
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
                            head_timestamps.append(t)
                            head_data.append(current_joints)
                    except ValueError: pass
                
                # --- D. 🔥 新增：处理夹爪数据 ---
                elif connection.topic == TOPIC_GRIPPER:
                    # 尝试按名字查找
                    val = None
                    if hasattr(msg, 'name') and GRIPPER_JOINT_NAME in msg.name:
                        try:
                            idx = msg.name.index(GRIPPER_JOINT_NAME)
                            val = msg.position[idx]
                        except: pass
                    # 如果找不到名字，或者是单轴 JointState，尝试盲取第一个
                    elif hasattr(msg, 'position') and len(msg.position) > 0:
                        val = msg.position[0]
                    
                    if val is not None:
                        gripper_timestamps.append(t)
                        
                        # 🔥🔥🔥 修正点：归一化 (0-100 -> 0-1) 🔥🔥🔥
                        # 强行把 0-100 的数值压缩到 0.0-1.0
                        normalized_val = float(val) / 100.0
                        
                        # 存为列表
                        gripper_data.append([normalized_val])
                        
            except Exception as e:
                print(f"Error processing {connection.topic}: {e}")
                continue

    # 返回 8 个数组 (4对)
    return (np.array(img_timestamps), np.array(img_data), 
            np.array(pose_timestamps), np.array(pose_data),
            np.array(head_timestamps), np.array(head_data),
            np.array(gripper_timestamps), np.array(gripper_data))

def synchronize_data(img_ts, imgs, pose_ts, poses, head_ts, heads, grip_ts, grips):
    """
    核心步骤：4 个流 (图像、手臂、头部、夹爪) 的时间同步
    """
    # 基础检查
    if len(img_ts) == 0 or len(pose_ts) == 0:
        print("警告: 缺少图像或位姿。")
        return None, None
    if len(head_ts) == 0:
        print(f"警告: 缺少头部数据 {HEAD_JOINT_NAMES}。")
        return None, None
    
    # 🔥 检查夹爪数据
    if len(grip_ts) == 0:
        print(f"警告: 缺少夹爪数据 ({TOPIC_GRIPPER})。")
        # 如果你想容错（比如有的数据没录夹爪），可以在这里生成全 0 数据
        # 但为了严格训练，建议返回 None
        return None, None

    # --- 1. 确定有效时间窗口 ---
    # 开始时间取四者最大的
    start_time = max(img_ts[0], pose_ts[0], head_ts[0], grip_ts[0])
    # 结束时间取四者最小的
    end_time = min(img_ts[-1], pose_ts[-1], head_ts[-1], grip_ts[-1])

    # --- 2. 裁剪图像数据 (主时钟) ---
    valid_mask = (img_ts >= start_time) & (img_ts <= end_time)
    img_ts_clipped = img_ts[valid_mask]
    imgs_clipped = imgs[valid_mask]

    if len(img_ts_clipped) == 0:
        print("警告: 时间戳流之间没有重叠。")
        return None, None

    # --- 3. 机械臂位姿插值 ---
    f_pos = interp1d(pose_ts, poses[:, :3], axis=0, kind='linear', fill_value="extrapolate")
    synced_arm_pos = f_pos(img_ts_clipped)

    rotations = R.from_quat(poses[:, 3:])
    slerp = Slerp(pose_ts, rotations)
    synced_arm_rot = slerp(img_ts_clipped).as_quat()

    # --- 4. 头部关节插值 ---
    f_head = interp1d(head_ts, heads, axis=0, kind='linear', fill_value="extrapolate")
    synced_head = f_head(img_ts_clipped)
    
    # --- 5. 🔥 新增：夹爪插值 ---
    f_grip = interp1d(grip_ts, grips, axis=0, kind='linear', fill_value="extrapolate")
    synced_grip = f_grip(img_ts_clipped)

    # --- 6. 合并状态向量 (10维) ---
    # [arm_pos(3), arm_rot(4), head(2), gripper(1)]
    synced_state = np.concatenate([
        synced_arm_pos, 
        synced_arm_rot, 
        synced_head, 
        synced_grip
    ], axis=1) # axis=1 表示在特征维度拼接

    return imgs_clipped, synced_state

def save_to_official_zarr(img_list, state_list, action_list, output_path):
    """保存为 Zarr"""
    if len(img_list) == 0:
        print("没有数据可保存！")
        return

    print(f"正在合并 {len(img_list)} 个 episodes...")
    
    episode_ends = []
    current_idx = 0
    for img_seq in img_list:
        current_idx += len(img_seq)
        episode_ends.append(current_idx)
    
    np_imgs = np.concatenate(img_list, axis=0)
    np_states = np.concatenate(state_list, axis=0)
    np_actions = np.concatenate(action_list, axis=0)
    np_episode_ends = np.array(episode_ends, dtype=np.int64)
    
    # 打印最终维度检查
    print(f"State维度: {np_states.shape} (预期: [N, 10])")
    print(f"Action维度: {np_actions.shape} (预期: [N, 10])")

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"正在保存至 {output_path}...")
    root = zarr.open(output_path, mode='w')
    
    data_group = root.create_group('data')
    obs_group = data_group.create_group('obs') 
    
    obs_group.create_dataset('image', data=np_imgs, chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')
    obs_group.create_dataset('agent_pos', data=np_states, dtype='float32')
    data_group.create_dataset('action', data=np_actions, dtype='float32')
    
    meta_group = root.create_group('meta')
    meta_group.create_dataset('episode_ends', data=np_episode_ends, dtype='int64')
    
    print("完成！")

def main():
    all_obs_imgs = []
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
        # 1. 读取 (8个返回值)
        img_ts, imgs, pose_ts, poses, head_ts, heads, grip_ts, grips = read_mcap_data(bag_file)
        
        # 2. 同步 (传入夹爪数据)
        synced_imgs, synced_states = synchronize_data(
            img_ts, imgs, 
            pose_ts, poses, 
            head_ts, heads, 
            grip_ts, grips
        )
        
        if synced_imgs is None: continue

        # 3. 构建 Action
        obs_imgs = synced_imgs[:-1]
        obs_states = synced_states[:-1]
        actions = synced_states[1:]

        all_obs_imgs.append(obs_imgs)
        all_obs_states.append(obs_states)
        all_actions.append(actions)
        
        print(f"  -> {os.path.basename(bag_file)}: {len(obs_imgs)} 步 (10维)")
        
    save_to_official_zarr(all_obs_imgs, all_obs_states, all_actions, OUTPUT_ZARR)

if __name__ == "__main__":
    main()