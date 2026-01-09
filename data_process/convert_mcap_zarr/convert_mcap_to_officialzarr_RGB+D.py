###目前仅处理一个图像话题,官方代码的 ResNet 默认对一个图像话题的处理是 3 通道的，想录制多个相机画面后续再说（该代码和yaml文件都会改变）。
###每次mcap录制时：眼在手上的相机位置是本来就会改变的。但是其他类型的相机不可以改变位置，对于眼在手外的相机：在整个训练数据录制期间，相机相对于机器人基座（Robot Base）的物理位置和角度，必须保持绝对固定。

###########注意！！！！！！！！！！
#####必须补齐时间戳！！！！！！！t = timestamp * 1e-9  # 将纳秒转换为秒
###脚本执行后把结果发给ai判断是否zarr可用来训练！！！
###########注意！！！！！！！！！！


#最多支持  拼接顺序为 [左臂(7), 右臂(7), 头(2), 左爪(1), 右爪(1)]，总共 18维（全开状态下）。

#适配性高，至少含有  ###主相机数据###   的训练+任意纬度动作），都可以适配进行提取数据。

# [左臂x, y, z, qx, qy, qz, qw, 右臂x, y, z, qx, qy, qz, qw, 头yaw, 头pitch, 左爪, 右爪]
# 索引 0-6: 左臂 Pose (7)
# 索引 7-13: 右臂 Pose (7)
# 索引 14-15: 头部 (2)
# 索引 16: 左爪 (1)
# 索引 17: 右爪 (1)



import os
import zarr
import numpy as np
import cv2
from glob import glob
from pathlib import Path 
import shutil
import pickle
import gc 

from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Slerp, Rotation as R
from scipy.interpolate import interp1d

# ==============================================================================
# ⚙️ 用户配置区域 (USER CONFIG)
# ==============================================================================

CONTROL_MODE = 'left' 

# 1. 输入与输出
INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_B' 
OUTPUT_ZARR = f'/home/eren/DiffusionPolicy/zarr_data/my_robot_dataF_{CONTROL_MODE}_depth.zarr'

# 2. 基础传感器开关
USE_IMG_MAIN = True   
USE_IMG_SEC  = False  
USE_HEAD     = False   

USE_DEPTH_MAIN = True  
USE_DEPTH_SEC  = False  

# --- 自动派生 ---
USE_ARM_LEFT      = (CONTROL_MODE == 'left' or CONTROL_MODE == 'dual')
USE_ARM_RIGHT     = (CONTROL_MODE == 'right' or CONTROL_MODE == 'dual')
USE_GRIPPER_LEFT  = (CONTROL_MODE == 'left' or CONTROL_MODE == 'dual')
USE_GRIPPER_RIGHT = (CONTROL_MODE == 'right' or CONTROL_MODE == 'dual')

# 3. Topic 设置
TOPIC_IMG_MAIN       = '/camera/camera/color/image_rect_raw/compressed'
TOPIC_DEPTH_MAIN     = '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth'

TOPIC_IMG_SEC        = '/zed/zed_node/rgb/color/rect/image/compressed'
TOPIC_DEPTH_SEC      = '/zed/zed_node/depth/depth_registered/compressedDepth'

TOPIC_HEAD           = '/head/joint_states'
TOPIC_POSE_LEFT      = '/motion_control/pose_ee_arm_left'
TOPIC_GRIPPER_LEFT   = '/hdas/feedback_gripper_left'
GRIPPER_JOINT_LEFT   = 'gripper_left_joint'
TOPIC_POSE_RIGHT     = '/motion_control/pose_ee_arm_right'
TOPIC_GRIPPER_RIGHT  = '/hdas/feedback_gripper_right'
GRIPPER_JOINT_RIGHT  = 'gripper_right_joint' 

HEAD_JOINT_NAMES     = ['joint_yaw', 'joint_pitch']

IS_COMPRESSED_IMAGE = True 
IS_ODOMETRY = False          
IMG_W, IMG_H = 320, 240

# ==============================================================================
# 处理函数 (无变化)
# ==============================================================================

def process_image_msg(msg, is_compressed):
    try:
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        if is_compressed:
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) 
        else:
            img = np_arr.reshape((msg.height, msg.width, -1))
        if img is None: return None
        img = cv2.resize(img, (IMG_W, IMG_H))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except Exception: return None

def process_depth_msg(msg, is_compressed_depth):
    try:
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        if is_compressed_depth:
            depth_img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            if depth_img is None and len(np_arr) > 12:
                depth_img = cv2.imdecode(np_arr[12:], cv2.IMREAD_UNCHANGED)
        else:
            depth_img = np_arr.view(np.uint16).reshape((msg.height, msg.width))

        if depth_img is None: return None
        depth_img = cv2.resize(depth_img, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        if len(depth_img.shape) == 2:
            depth_img = depth_img[..., np.newaxis]
        return depth_img 
    except Exception: return None

def _extract_gripper_val(msg, joint_name):
    val = None
    if hasattr(msg, 'name') and joint_name in msg.name:
        try: idx = msg.name.index(joint_name); val = float(msg.position[idx])
        except: pass
    elif hasattr(msg, 'position') and len(msg.position) > 0:
        val = float(msg.position[0])
    return val

def _interpolate_pose(src_ts, src_val, target_ts):
    f_pos = interp1d(src_ts, src_val[:, :3], axis=0, kind='linear', fill_value="extrapolate")
    synced_pos = f_pos(target_ts)
    rotations = R.from_quat(src_val[:, 3:])
    slerp = Slerp(src_ts, rotations)
    synced_rot = slerp(target_ts).as_quat()
    return np.concatenate([synced_pos, synced_rot], axis=1)

def read_mcap_data(mcap_path):
    print(f"Processing: {mcap_path}")
    data_store = {
        'img1': {'ts': [], 'val': []}, 'img2': {'ts': [], 'val': []},
        'depth1': {'ts': [], 'val': []}, 'depth2': {'ts': [], 'val': []},
        'head': {'ts': [], 'val': []},
        'arm_left':  {'ts': [], 'val': []}, 'arm_right': {'ts': [], 'val': []},
        'grip_left': {'ts': [], 'val': []}, 'grip_right':{'ts': [], 'val': []}
    }
    target_topics = []
    if USE_IMG_MAIN: target_topics.append(TOPIC_IMG_MAIN)
    if USE_IMG_SEC:  target_topics.append(TOPIC_IMG_SEC)
    if USE_DEPTH_MAIN: target_topics.append(TOPIC_DEPTH_MAIN)
    if USE_DEPTH_SEC:  target_topics.append(TOPIC_DEPTH_SEC)
    if USE_HEAD:     target_topics.append(TOPIC_HEAD)
    if USE_ARM_LEFT: target_topics.append(TOPIC_POSE_LEFT)
    if USE_ARM_RIGHT:target_topics.append(TOPIC_POSE_RIGHT)
    if USE_GRIPPER_LEFT: target_topics.append(TOPIC_GRIPPER_LEFT)
    if USE_GRIPPER_RIGHT: target_topics.append(TOPIC_GRIPPER_RIGHT)

    try:
        with AnyReader([Path(mcap_path)]) as reader:
            connections = [x for x in reader.connections if x.topic in target_topics]
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                try:
                    msg = reader.deserialize(rawdata, connection.msgtype)
                    t = timestamp * 1e-9 
                    
                    if USE_IMG_MAIN and connection.topic == TOPIC_IMG_MAIN:
                        img = process_image_msg(msg, IS_COMPRESSED_IMAGE)
                        if img is not None: data_store['img1']['ts'].append(t); data_store['img1']['val'].append(img)
                    elif USE_IMG_SEC and connection.topic == TOPIC_IMG_SEC:
                        img = process_image_msg(msg, IS_COMPRESSED_IMAGE)
                        if img is not None: data_store['img2']['ts'].append(t); data_store['img2']['val'].append(img)
                    elif USE_DEPTH_MAIN and connection.topic == TOPIC_DEPTH_MAIN:
                        depth = process_depth_msg(msg, True) 
                        if depth is not None: data_store['depth1']['ts'].append(t); data_store['depth1']['val'].append(depth)
                    elif USE_DEPTH_SEC and connection.topic == TOPIC_DEPTH_SEC:
                        depth = process_depth_msg(msg, True)
                        if depth is not None: data_store['depth2']['ts'].append(t); data_store['depth2']['val'].append(depth)
                    elif USE_HEAD and connection.topic == TOPIC_HEAD:
                        # (略)
                        pass
                    elif USE_ARM_LEFT and connection.topic == TOPIC_POSE_LEFT:
                        p = msg.pose.pose if IS_ODOMETRY else msg.pose
                        if p:
                            pose = [p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                            data_store['arm_left']['ts'].append(t); data_store['arm_left']['val'].append(pose)
                    elif USE_GRIPPER_LEFT and connection.topic == TOPIC_GRIPPER_LEFT:
                        val = _extract_gripper_val(msg, GRIPPER_JOINT_LEFT)
                        if val is not None: data_store['grip_left']['ts'].append(t); data_store['grip_left']['val'].append([val/100.0])
                    elif USE_ARM_RIGHT and connection.topic == TOPIC_POSE_RIGHT:
                        p = msg.pose.pose if IS_ODOMETRY else msg.pose
                        if p:
                            pose = [p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                            data_store['arm_right']['ts'].append(t); data_store['arm_right']['val'].append(pose)
                    elif USE_GRIPPER_RIGHT and connection.topic == TOPIC_GRIPPER_RIGHT:
                        val = _extract_gripper_val(msg, GRIPPER_JOINT_RIGHT)
                        if val is not None: data_store['grip_right']['ts'].append(t); data_store['grip_right']['val'].append([val/100.0])
                except Exception: continue
    except Exception as e:
        print(f"Read error: {e}")
        return None

    results = {}
    for key in data_store:
        if len(data_store[key]['ts']) > 0:
            results[key + '_ts'] = np.array(data_store[key]['ts'])
            results[key + '_val'] = np.array(data_store[key]['val'])
        else:
            results[key + '_ts'] = np.array([])
            results[key + '_val'] = np.array([])
    return results

def synchronize_data(data_dict):
    if USE_IMG_MAIN and len(data_dict['img1_ts']) == 0: return None
    if USE_ARM_LEFT and len(data_dict['arm_left_ts']) == 0: return None
    
    # 1. 计算时间交集
    start_times = [data_dict['img1_ts'][0]]
    end_times = [data_dict['img1_ts'][-1]]
    
    if USE_ARM_LEFT:
        start_times.append(data_dict['arm_left_ts'][0])
        end_times.append(data_dict['arm_left_ts'][-1])
    if USE_ARM_RIGHT and len(data_dict['arm_right_ts']) > 0:
        start_times.append(data_dict['arm_right_ts'][0])
        end_times.append(data_dict['arm_right_ts'][-1])

    common_start = max(start_times) + 0.01
    common_end = min(end_times) - 0.01
    
    if common_start >= common_end:
        print(f"⚠️ 时间同步失败 (无交集)")
        return None

    img1_ts = data_dict['img1_ts']
    valid_mask = (img1_ts >= common_start) & (img1_ts <= common_end)
    target_ts = img1_ts[valid_mask]
    
    if len(target_ts) == 0: return None

    synced_data = {}
    synced_data['img1'] = data_dict['img1_val'][valid_mask]

    if USE_IMG_SEC and len(data_dict['img2_ts']) > 0:
        idx_interp = interp1d(data_dict['img2_ts'], np.arange(len(data_dict['img2_ts'])), kind='nearest', bounds_error=False, fill_value=0)
        synced_data['img2'] = data_dict['img2_val'][idx_interp(target_ts).astype(int)]

    if USE_DEPTH_MAIN and len(data_dict['depth1_ts']) > 0:
        idx_interp = interp1d(data_dict['depth1_ts'], np.arange(len(data_dict['depth1_ts'])), kind='nearest', bounds_error=False, fill_value=0)
        synced_data['depth1'] = data_dict['depth1_val'][idx_interp(target_ts).astype(int)]
    if USE_DEPTH_SEC and len(data_dict['depth2_ts']) > 0:
        idx_interp = interp1d(data_dict['depth2_ts'], np.arange(len(data_dict['depth2_ts'])), kind='nearest', bounds_error=False, fill_value=0)
        synced_data['depth2'] = data_dict['depth2_val'][idx_interp(target_ts).astype(int)]

    state_components = []
    if USE_ARM_LEFT: 
        synced_data['arm_left'] = _interpolate_pose(data_dict['arm_left_ts'], data_dict['arm_left_val'], target_ts)
        state_components.append(synced_data['arm_left'])
    if USE_ARM_RIGHT: 
        synced_data['arm_right'] = _interpolate_pose(data_dict['arm_right_ts'], data_dict['arm_right_val'], target_ts)
        state_components.append(synced_data['arm_right'])
    if USE_HEAD and len(data_dict['head_ts']) > 0:
        f = interp1d(data_dict['head_ts'], data_dict['head_val'], axis=0, kind='linear', fill_value="extrapolate")
        synced_data['head'] = f(target_ts)
        state_components.append(synced_data['head'])
    if USE_GRIPPER_LEFT and len(data_dict['grip_left_ts']) > 0:
        f = interp1d(data_dict['grip_left_ts'], data_dict['grip_left_val'], axis=0, kind='linear', fill_value="extrapolate")
        synced_data['grip_left'] = f(target_ts)
        state_components.append(synced_data['grip_left'])
    if USE_GRIPPER_RIGHT and len(data_dict['grip_right_ts']) > 0:
        f = interp1d(data_dict['grip_right_ts'], data_dict['grip_right_val'], axis=0, kind='linear', fill_value="extrapolate")
        synced_data['grip_right'] = f(target_ts)
        state_components.append(synced_data['grip_right'])

    if len(state_components) > 0:
        synced_data['state'] = np.concatenate(state_components, axis=1)
    
    return synced_data

# ==============================================================================
# 🔥 [核心修复] 对齐图像和状态的长度
# ==============================================================================

def append_single_episode_to_zarr(root_group, ep_data, current_step_count):
    data_group = root_group.require_group('data')
    obs_group = data_group.require_group('obs')
    meta_group = root_group.require_group('meta')
    
    # 🔥🔥🔥 修复点：既然 state 切掉了最后1帧，那么 img 也必须切掉最后1帧
    # 这样才能保证 (图像T) 对应 (状态T)
    
    # 1. 切片状态 (Obs=0~N-1, Action=1~N)
    state = ep_data['state'][:-1] 
    action = ep_data['state'][1:] 
    
    # 2. 切片图像 (0~N-1) 必须和 state 长度一致
    img = ep_data['img1'][:-1] 
    
    # 3. 处理可选数据 (同样切片)
    img2 = ep_data.get('img2')
    if img2 is not None: img2 = img2[:-1]
    
    depth = ep_data.get('depth1')
    if depth is not None: depth = depth[:-1]
    
    depth2 = ep_data.get('depth2')
    if depth2 is not None: depth2 = depth2[:-1]
    
    length = len(img)
    
    # --- 验证长度一致性 ---
    if len(state) != length:
        print(f"❌ 严重错误: 长度不匹配! Img={length}, State={len(state)}")
        return current_step_count

    # --- 初始化 Datasets (首次) ---
    if 'image' not in obs_group:
        obs_group.create_dataset('image', shape=(0, IMG_H, IMG_W, 3), chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')
        obs_group.create_dataset('agent_pos', shape=(0, state.shape[1]), chunks=(100, state.shape[1]), dtype='float32')
        data_group.create_dataset('action', shape=(0, action.shape[1]), chunks=(100, action.shape[1]), dtype='float32')
        meta_group.create_dataset('episode_ends', shape=(0,), chunks=(10,), dtype='int64')
        
        if img2 is not None:
             obs_group.create_dataset('image_second', shape=(0, IMG_H, IMG_W, 3), chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')
        if depth is not None:
             obs_group.create_dataset('depth', shape=(0, IMG_H, IMG_W, 1), chunks=(100, IMG_H, IMG_W, 1), dtype='uint16')
        if depth2 is not None:
             obs_group.create_dataset('depth_second', shape=(0, IMG_H, IMG_W, 1), chunks=(100, IMG_H, IMG_W, 1), dtype='uint16')

    # --- 追加数据 ---
    obs_group['image'].append(img, axis=0)
    obs_group['agent_pos'].append(state, axis=0)
    data_group['action'].append(action, axis=0)
    
    if img2 is not None and 'image_second' in obs_group:
        obs_group['image_second'].append(img2, axis=0)
    if depth is not None and 'depth' in obs_group:
        obs_group['depth'].append(depth, axis=0)
    if depth2 is not None and 'depth_second' in obs_group:
        obs_group['depth_second'].append(depth2, axis=0)
        
    new_end = current_step_count + length
    meta_group['episode_ends'].append([new_end], axis=0)
    
    return new_end

def main():
    if os.path.isfile(INPUT_PATH): bag_files = [INPUT_PATH]
    else: bag_files = sorted(glob(os.path.join(INPUT_PATH, "*.mcap")))
    
    if not bag_files: print(f"❌ 错误: 找不到 .mcap 文件"); return

    print(f"🚀 运行模式: {CONTROL_MODE.upper()}")
    print(f"📂 输出路径: {OUTPUT_ZARR}")
    
    if os.path.exists(OUTPUT_ZARR):
        shutil.rmtree(OUTPUT_ZARR)
    
    zarr_root = zarr.open(OUTPUT_ZARR, mode='w')
    
    total_steps = 0
    success_count = 0
    
    for i, bag_file in enumerate(bag_files):
        print(f"[{i+1}/{len(bag_files)}] 处理中: {os.path.basename(bag_file)}")
        
        raw_data = read_mcap_data(bag_file)
        if raw_data is None: continue
        
        synced_ep_data = synchronize_data(raw_data)
        if synced_ep_data is None: 
            print("   ⚠️ 同步失败或数据不足，跳过")
            del raw_data 
            continue
            
        steps = len(synced_ep_data['img1']) - 1 # 因为我们要切掉一帧
        if steps <= 0: continue

        total_steps = append_single_episode_to_zarr(zarr_root, synced_ep_data, total_steps)
        
        print(f"   ✅ 已写入: {steps} 步 (Total: {total_steps})")
        success_count += 1
        
        del raw_data
        del synced_ep_data
        if i % 10 == 0:
            gc.collect()

    print("="*40)
    print(f"🎉 全部完成！共处理 {success_count} 个文件。")
    print(f"💾 数据已保存至: {OUTPUT_ZARR}")

if __name__ == "__main__":
    main()