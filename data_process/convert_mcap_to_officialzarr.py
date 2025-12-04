###目前仅处理一个图像话题,官方代码的 ResNet 默认是处理 3 通道的，想录制多个相机画面后续再说（该代码和yaml文件都会改变）。
###每次mcap录制时：眼在手上的相机位置是本来就会改变的。但是其他类型的相机不可以改变位置，对于眼在手外的相机：在整个训练数据录制期间，相机相对于机器人基座（Robot Base）的物理位置和角度，必须保持绝对固定。
import os
import zarr
import numpy as np
import cv2
from glob import glob
from pathlib import Path 
import shutil
import pickle

# 引入 ROS Bags High Level API (用于读取 MCAP 文件)
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

# 引入 SciPy 库 (用于时间戳对齐和旋转插值)
from scipy.spatial.transform import Slerp, Rotation as R
from scipy.interpolate import interp1d

# ==============================================================================
# 用户配置区域 (USER CONFIG)
# ==============================================================================

# 1. 输入路径 (文件夹)
INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/'

# 2. 输出路径 (单个 Zarr 文件，将包含所有 episodes)
OUTPUT_ZARR = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataA.zarr'

# 3. Topic 设置
TOPIC_IMG = '/camera/camera/color/image_rect_raw'   # 图像话题 (Raw Image)
TOPIC_POSE = '/motion_control/pose_ee_arm_left'     # 末端位姿话题 (PoseStamped)

# 4. 图像/位姿数据类型开关 (必须根据实际录制情况设置)
IS_COMPRESSED_IMAGE = False  # False: 话题是 sensor_msgs/Image (原始数据)  # True ： 话题是compressed
IS_ODOMETRY = False          # False: 话题是 geometry_msgs/PoseStamped (位姿)  # True： 话题与底盘等有关
                    

# 5. 图像处理规格
IMG_W, IMG_H = 320, 240 # 统一图像尺寸 (转换成zarr之前先缩放图像画质)(后续训练时还会 Resize 到 96x96)
# ==============================================================================

def read_mcap_data(mcap_path):
    """
    读取单个 mcap 文件，提取原始时间戳和数据，并进行初步解码。
    """
    print(f"Processing: {mcap_path}")
    
    img_timestamps = []
    img_data = []
    pose_timestamps = []
    pose_data = [] # 格式: [x, y, z, qx, qy, qz, qw]

    # 使用 AnyReader 自动处理 ROS 2 消息类型和反序列化
    with AnyReader([Path(mcap_path)]) as reader:
        # 筛选只读取我们需要的 Topic 消息
        connections = [x for x in reader.connections if x.topic in [TOPIC_IMG, TOPIC_POSE]]
        
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            try:
                # msg 是反序列化后的 Python 对象
                msg = reader.deserialize(rawdata, connection.msgtype)
                
                # --- A. 处理图像 ---
                if connection.topic == TOPIC_IMG:
                    t = timestamp * 1e-9 # 纳秒转秒
                    
                    np_arr = np.frombuffer(msg.data, dtype=np.uint8)
                    
                    if IS_COMPRESSED_IMAGE:
                        # 模式 1: CompressedImage (JPEG)
                        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) 
                    else:
                        # 模式 2: Raw Image (sensor_msgs/Image)
                        try:
                            # 使用消息头中的 height/width 进行 reshape
                            img = np_arr.reshape((msg.height, msg.width, -1))
                        except ValueError:
                            # 可能是数据损坏，跳过
                            continue

                    if img is None:
                        continue

                    # 统一 Resize (这是初步处理，后续训练时还会 Resize 到 96x96)
                    img = cv2.resize(img, (IMG_W, IMG_H))
                    
                    # OpenCV 默认是 BGR，转换为 RGB 格式
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    img_timestamps.append(t)
                    img_data.append(img)

                # --- B. 处理位姿 ---
                elif connection.topic == TOPIC_POSE:
                    t = timestamp * 1e-9
                    p = None
                    
                    # 根据开关选择消息结构 (PoseStamped vs Odometry)
                    if IS_ODOMETRY:
                        p = msg.pose.pose 
                    else:
                        p = msg.pose # 假设是 PoseStamped
                    
                    # 提取 [x, y, z, qx, qy, qz, qw]
                    if p:
                        pose = [p.position.x, p.position.y, p.position.z,
                                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                        pose_timestamps.append(t)
                        pose_data.append(pose)
            
            except Exception as e:
                # 如果某个消息解码失败，跳过
                print(f"Error processing {connection.topic}: {e}")
                continue

    return np.array(img_timestamps), np.array(img_data), np.array(pose_timestamps), np.array(pose_data)

def synchronize_data(img_ts, imgs, pose_ts, poses):
    """
    核心步骤：时间对齐 (Time Synchronization) 和边界裁剪 (Clipping)
    """
    if len(img_ts) == 0 or len(pose_ts) == 0:
        print("Warning: Missing images or poses.")
        return None, None

    # --- 1. 获取位姿的有效时间范围 (解决 Slerp 越界问题) ---
    pose_start = pose_ts[0]
    pose_end = pose_ts[-1]

    # --- 2. 裁剪图像数据 (只保留在位姿时间范围内的帧) ---
    valid_mask = (img_ts >= pose_start) & (img_ts <= pose_end)
    img_ts_clipped = img_ts[valid_mask]
    imgs_clipped = imgs[valid_mask]

    if len(img_ts_clipped) == 0:
        print("Warning: No overlap between image and pose timestamps.")
        return None, None
    
    n_dropped = len(img_ts) - len(img_ts_clipped)
    if n_dropped > 0:
        print(f"  (Sync) Dropped {n_dropped} frames outside pose range.")

    # --- 3. 位置插值 (Linear Interpolation) ---
    # interp1d 用于线性插值 XYZ 位置
    f_pos = interp1d(pose_ts, poses[:, :3], axis=0, kind='linear', fill_value="extrapolate")
    synced_pos = f_pos(img_ts_clipped)

    # --- 4. 旋转插值 (SLERP - Spherical Linear Interpolation) ---
    # Slerp 用于四元数插值，保证平滑性
    rotations = R.from_quat(poses[:, 3:])
    slerp = Slerp(pose_ts, rotations)
    synced_rot = slerp(img_ts_clipped).as_quat()

    # 合并 [x, y, z, qx, qy, qz, qw] (7D Pose)
    synced_state = np.concatenate([synced_pos, synced_rot], axis=1)

    return imgs_clipped, synced_state

def save_to_official_zarr(img_list, state_list, action_list, output_path):
    """
    保存为官方 Diffusion Policy (Robomimic) 兼容格式
    注意：这是多 episode 格式。
    """
    if len(img_list) == 0:
        print("No data to save!")
        return

    print(f"Merging {len(img_list)} episodes...")
    
    # 1. 计算 episode_ends 数组 (记录每个 episode 在总数据中的结束索引)
    episode_ends = []
    current_idx = 0
    for img_seq in img_list:
        current_idx += len(img_seq)
        episode_ends.append(current_idx)
    
    # 2. 合并所有 Episode 序列成一个大数组
    np_imgs = np.concatenate(img_list, axis=0)
    np_states = np.concatenate(state_list, axis=0)
    np_actions = np.concatenate(action_list, axis=0)
    np_episode_ends = np.array(episode_ends, dtype=np.int64)
    
    # 检查并创建输出目录
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Saving to {output_path}...")
    root = zarr.open(output_path, mode='w')
    
    # 3. === 构建官方层级结构 ===
    data_group = root.create_group('data')
    obs_group = data_group.create_group('obs') # obs 观测组
    
    # a. 保存图像 (data/obs/image)
    print("Writing images...")
    obs_group.create_dataset('image', data=np_imgs, chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')
    
    # b. 保存状态 (data/obs/agent_pos)
    print("Writing states...")
    obs_group.create_dataset('agent_pos', data=np_states, dtype='float32')
    
    # c. 保存动作 (data/action)
    print("Writing actions...")
    data_group.create_dataset('action', data=np_actions, dtype='float32')
    
    # d. 保存 Meta 数据 (episode_ends)
    meta_group = root.create_group('meta')
    meta_group.create_dataset('episode_ends', data=np_episode_ends, dtype='int64')
    
    print("Done! Official Data Tree:")
    print(root.tree())

def main():
    """
    主程序：遍历 MCAP 文件并进行转换
    """
    all_obs_imgs = []
    all_obs_states = []
    all_actions = []

    # 1. 获取所有 MCAP 文件 (使用 sorted 保证文件处理顺序一致)
    if os.path.isfile(INPUT_PATH):
        bag_files = [INPUT_PATH]
    else:
        # 使用 glob 搜索文件夹下的所有 .mcap 文件
        bag_files = sorted(glob(os.path.join(INPUT_PATH, "*.mcap")))
    
    if not bag_files:
        print(f"❌ 错误: 找不到 .mcap 文件在: {INPUT_PATH}")
        return

    # 2. 逐个文件处理
    for bag_file in bag_files:
        # 读取原始数据
        img_ts, imgs, pose_ts, poses = read_mcap_data(bag_file)
        
        # 时间对齐
        synced_imgs, synced_states = synchronize_data(img_ts, imgs, pose_ts, poses)
        
        if synced_imgs is None:
            continue

        # 3. 构建 Action (Action(t) = State(t+1))
        # 抛弃最后 1 帧，因为它没有对应的未来状态作为 Action
        obs_imgs = synced_imgs[:-1]
        obs_states = synced_states[:-1]
        actions = synced_states[1:]

        # 4. 收集数据
        all_obs_imgs.append(obs_imgs)
        all_obs_states.append(obs_states)
        all_actions.append(actions)
        
        print(f"  -> Extracted {len(obs_imgs)} steps from {os.path.basename(bag_file)}")

    # 5. 保存数据
    save_to_official_zarr(all_obs_imgs, all_obs_states, all_actions, OUTPUT_ZARR)

if __name__ == "__main__":
    main()