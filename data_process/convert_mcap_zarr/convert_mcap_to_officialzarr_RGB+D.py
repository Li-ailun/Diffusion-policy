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

from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Slerp, Rotation as R
from scipy.interpolate import interp1d

# ==============================================================================
# ⚙️ 用户配置区域 (USER CONFIG)
# ==============================================================================

# 🔥 [核心模式选择]
# 'dual'  : 双臂模式 (保存 18维 数据: L+R+H+GL+GR)
# 'left'  : 单左臂模式 (保存 10维 数据: L+H+GL)
# 'right' : 单右臂模式 (保存 10维 数据: R+H+GR -> 注意右臂会被放在最前!)
CONTROL_MODE = 'left' 

# 1. 输入与输出
INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_A' 
# 🔥 [修改] 输出文件名增加 _depth 标识
OUTPUT_ZARR = f'/home/eren/DiffusionPolicy/zarr_data/my_robot_dataA_{CONTROL_MODE}_depth.zarr'

# 2. 基础传感器开关
USE_IMG_MAIN = True   
USE_IMG_SEC  = True 
USE_HEAD     = False   

# 🔥 [新增] 深度图开关
USE_DEPTH_MAIN = True  
USE_DEPTH_SEC  = True  

# --- 自动派生开关 ---
USE_ARM_LEFT      = (CONTROL_MODE == 'left' or CONTROL_MODE == 'dual')
USE_ARM_RIGHT     = (CONTROL_MODE == 'right' or CONTROL_MODE == 'dual')
USE_GRIPPER_LEFT  = (CONTROL_MODE == 'left' or CONTROL_MODE == 'dual')
USE_GRIPPER_RIGHT = (CONTROL_MODE == 'right' or CONTROL_MODE == 'dual')

# 3. Topic 设置
TOPIC_IMG_MAIN       = '/zed/zed_node/rgb/color/rect/image/compressed'
# 🔥 [新增] 主相机深度 Topic (确保是对齐后的深度图 aligned/registered)
# 注意：如果是 compressedDepth 格式，解码需要特殊处理
TOPIC_DEPTH_MAIN     = '/zed/zed_node/depth/depth_registered/compressedDepth'

TOPIC_IMG_SEC        = '/camera/camera/color/image_rect_raw/compressed'
# 🔥 [新增] 副相机深度 Topic
TOPIC_DEPTH_SEC      = '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth'

TOPIC_HEAD           = '/head/joint_states'

# 左臂系
TOPIC_POSE_LEFT      = '/motion_control/pose_ee_arm_left'
TOPIC_GRIPPER_LEFT   = '/hdas/feedback_gripper_left'
GRIPPER_JOINT_LEFT   = 'gripper_left_joint'

# 右臂系
TOPIC_POSE_RIGHT     = '/motion_control/pose_ee_arm_right'
TOPIC_GRIPPER_RIGHT  = '/hdas/feedback_gripper_right'
GRIPPER_JOINT_RIGHT  = 'gripper_right_joint' 

HEAD_JOINT_NAMES     = ['joint_yaw', 'joint_pitch']

# 4. 其他设置
IS_COMPRESSED_IMAGE = True 
IS_ODOMETRY = False          
IMG_W, IMG_H = 320, 240

# ==============================================================================

def process_image_msg(msg, is_compressed):
    """处理 RGB 图像"""
    np_arr = np.frombuffer(msg.data, dtype=np.uint8)
    if is_compressed:
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) 
    else:
        try: img = np_arr.reshape((msg.height, msg.width, -1))
        except ValueError: return None
    if img is None: return None
    img = cv2.resize(img, (IMG_W, IMG_H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def process_depth_msg(msg, is_compressed_depth):
    """
    🔥 [新增] 处理深度图像
    注意：ROS 的 compressedDepth 格式包含 12 字节 header + PNG 数据。
    """
    try:
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        
        if is_compressed_depth:
            # 尝试直接解码 (部分实现不带 header)
            depth_img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            
            # 如果解码失败且数据够长，尝试跳过 12 字节 header (ROS 标准格式)
            if depth_img is None and len(np_arr) > 12:
                depth_img = cv2.imdecode(np_arr[12:], cv2.IMREAD_UNCHANGED)
                
        else:
            # Raw depth (通常是 16UC1 - uint16)
            depth_img = np_arr.view(np.uint16).reshape((msg.height, msg.width))

        if depth_img is None: return None

        # Resize (使用最近邻插值保持深度值原始性，避免产生不存在的深度值)
        depth_img = cv2.resize(depth_img, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        
        # 增加通道维度 (H, W) -> (H, W, 1)
        if len(depth_img.shape) == 2:
            depth_img = depth_img[..., np.newaxis]
            
        return depth_img # 返回 uint16 (mm) 或 float32 (m)

    except Exception as e:
        # print(f"Depth decode error: {e}")
        return None

def read_mcap_data(mcap_path):
    print(f"Processing: {mcap_path}")
    
    # 数据容器
    data_store = {
        'img1': {'ts': [], 'val': []},
        'img2': {'ts': [], 'val': []},
        # 🔥 [新增] 深度数据容器
        'depth1': {'ts': [], 'val': []}, 
        'depth2': {'ts': [], 'val': []},
        'head': {'ts': [], 'val': []},
        'arm_left':  {'ts': [], 'val': []},
        'arm_right': {'ts': [], 'val': []},
        'grip_left': {'ts': [], 'val': []},
        'grip_right':{'ts': [], 'val': []}
    }

    # 动态构建监听列表
    target_topics = []
    if USE_IMG_MAIN: target_topics.append(TOPIC_IMG_MAIN)
    if USE_IMG_SEC:  target_topics.append(TOPIC_IMG_SEC)
    # 🔥 [新增] 监听深度 Topic
    if USE_DEPTH_MAIN: target_topics.append(TOPIC_DEPTH_MAIN)
    if USE_DEPTH_SEC:  target_topics.append(TOPIC_DEPTH_SEC)
    
    if USE_HEAD:     target_topics.append(TOPIC_HEAD)
    if USE_ARM_LEFT: target_topics.append(TOPIC_POSE_LEFT)
    if USE_ARM_RIGHT:target_topics.append(TOPIC_POSE_RIGHT)
    if USE_GRIPPER_LEFT: target_topics.append(TOPIC_GRIPPER_LEFT)
    if USE_GRIPPER_RIGHT: target_topics.append(TOPIC_GRIPPER_RIGHT)

    with AnyReader([Path(mcap_path)]) as reader:
        connections = [x for x in reader.connections if x.topic in target_topics]
        
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            try:
                msg = reader.deserialize(rawdata, connection.msgtype)
                t = timestamp * 1e-9 
                
                # --- RGB ---
                if USE_IMG_MAIN and connection.topic == TOPIC_IMG_MAIN:
                    img = process_image_msg(msg, IS_COMPRESSED_IMAGE)
                    if img is not None:
                        data_store['img1']['ts'].append(t)
                        data_store['img1']['val'].append(img)
                elif USE_IMG_SEC and connection.topic == TOPIC_IMG_SEC:
                    img = process_image_msg(msg, IS_COMPRESSED_IMAGE)
                    if img is not None:
                        data_store['img2']['ts'].append(t)
                        data_store['img2']['val'].append(img)
                
                # --- 🔥 [新增] 深度 ---
                elif USE_DEPTH_MAIN and connection.topic == TOPIC_DEPTH_MAIN:
                    # 假设是 compressedDepth，如果是 raw 格式请改第二个参数为 False
                    depth = process_depth_msg(msg, is_compressed_depth=True) 
                    if depth is not None:
                        data_store['depth1']['ts'].append(t)
                        data_store['depth1']['val'].append(depth)
                elif USE_DEPTH_SEC and connection.topic == TOPIC_DEPTH_SEC:
                    depth = process_depth_msg(msg, is_compressed_depth=True)
                    if depth is not None:
                        data_store['depth2']['ts'].append(t)
                        data_store['depth2']['val'].append(depth)

                # --- 头部 ---
                elif USE_HEAD and connection.topic == TOPIC_HEAD:
                    current_joints = []
                    found_all = True
                    try:
                        for target_joint in HEAD_JOINT_NAMES:
                            if target_joint in msg.name:
                                idx = msg.name.index(target_joint)
                                current_joints.append(msg.position[idx])
                            else:
                                found_all = False; break
                        if found_all:
                            data_store['head']['ts'].append(t)
                            data_store['head']['val'].append(current_joints)
                    except ValueError: pass

                # --- 左侧 ---
                elif USE_ARM_LEFT and connection.topic == TOPIC_POSE_LEFT:
                    p = msg.pose.pose if IS_ODOMETRY else msg.pose
                    if p:
                        pose = [p.position.x, p.position.y, p.position.z,
                                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                        data_store['arm_left']['ts'].append(t)
                        data_store['arm_left']['val'].append(pose)
                elif USE_GRIPPER_LEFT and connection.topic == TOPIC_GRIPPER_LEFT:
                    val = _extract_gripper_val(msg, GRIPPER_JOINT_LEFT)
                    if val is not None:
                        data_store['grip_left']['ts'].append(t)
                        data_store['grip_left']['val'].append([val / 100.0])

                # --- 右侧 ---
                elif USE_ARM_RIGHT and connection.topic == TOPIC_POSE_RIGHT:
                    p = msg.pose.pose if IS_ODOMETRY else msg.pose
                    if p:
                        pose = [p.position.x, p.position.y, p.position.z,
                                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                        data_store['arm_right']['ts'].append(t)
                        data_store['arm_right']['val'].append(pose)
                elif USE_GRIPPER_RIGHT and connection.topic == TOPIC_GRIPPER_RIGHT:
                    val = _extract_gripper_val(msg, GRIPPER_JOINT_RIGHT)
                    if val is not None:
                        data_store['grip_right']['ts'].append(t)
                        data_store['grip_right']['val'].append([val / 100.0])

            except Exception: continue

    # 打印报告
    print("-" * 40)
    check_list = []
    if USE_IMG_MAIN: check_list.append(('img1', '主相机', TOPIC_IMG_MAIN))
    if USE_IMG_SEC:  check_list.append(('img2', '副相机', TOPIC_IMG_SEC))
    # 🔥 [新增] 检查列表
    if USE_DEPTH_MAIN: check_list.append(('depth1', '主深度', TOPIC_DEPTH_MAIN)) 
    if USE_DEPTH_SEC:  check_list.append(('depth2', '副深度', TOPIC_DEPTH_SEC))
    
    if USE_HEAD:     check_list.append(('head', '头部关节', TOPIC_HEAD))
    if USE_ARM_LEFT: check_list.append(('arm_left', '左臂Pose', TOPIC_POSE_LEFT))
    if USE_GRIPPER_LEFT: check_list.append(('grip_left', '左夹爪', TOPIC_GRIPPER_LEFT))
    if USE_ARM_RIGHT: check_list.append(('arm_right', '右臂Pose', TOPIC_POSE_RIGHT))
    if USE_GRIPPER_RIGHT: check_list.append(('grip_right', '右夹爪', TOPIC_GRIPPER_RIGHT))

    success_items = []
    missing_items = []

    for key, name, topic in check_list:
        count = len(data_store[key]['ts'])
        if count > 0:
            success_items.append(f"{name}({count}帧)")
        else:
            missing_items.append(f"{name} [Topic: {topic}]")

    if success_items:
        print(f"✅ 成功读取: {', '.join(success_items)}")
    
    if missing_items:
        print(f"❌ 读取失败 (配置开启但无数据):")
        for item in missing_items:
            print(f"   -> {item}")
    print("-" * 40)

    results = {}
    for key in data_store:
        results[key + '_ts'] = np.array(data_store[key]['ts'])
        results[key + '_val'] = np.array(data_store[key]['val'])
    return results

def _extract_gripper_val(msg, joint_name):
    val = None
    if hasattr(msg, 'name') and joint_name in msg.name:
        try: idx = msg.name.index(joint_name); val = float(msg.position[idx])
        except: pass
    elif hasattr(msg, 'position') and len(msg.position) > 0:
        val = float(msg.position[0])
    return val

def synchronize_data(data_dict):
    # 严格检查模式所需的关键数据
    missing_critical = []
    if USE_IMG_MAIN and len(data_dict['img1_ts']) == 0: missing_critical.append("主相机")
    if USE_ARM_LEFT and len(data_dict['arm_left_ts']) == 0: missing_critical.append("左臂")
    if USE_ARM_RIGHT and len(data_dict['arm_right_ts']) == 0: missing_critical.append("右臂")
    
    if missing_critical:
        print(f"⚠️ 跳过此 Episode: 缺少关键数据 {missing_critical}")
        return None
    
    # 时间窗口
    valid_ts_list = []
    if USE_IMG_MAIN: valid_ts_list.append(data_dict['img1_ts'])
    if USE_IMG_SEC and len(data_dict['img2_ts']) > 0: valid_ts_list.append(data_dict['img2_ts'])
    
    # 🔥 [新增] 深度时间戳验证
    if USE_DEPTH_MAIN and len(data_dict['depth1_ts']) > 0: valid_ts_list.append(data_dict['depth1_ts'])
    if USE_DEPTH_SEC and len(data_dict['depth2_ts']) > 0: valid_ts_list.append(data_dict['depth2_ts'])
    
    if USE_HEAD and len(data_dict['head_ts']) > 0: valid_ts_list.append(data_dict['head_ts'])
    
    if USE_ARM_LEFT: valid_ts_list.append(data_dict['arm_left_ts'])
    if USE_ARM_RIGHT: valid_ts_list.append(data_dict['arm_right_ts'])
    if USE_GRIPPER_LEFT and len(data_dict['grip_left_ts']) > 0: valid_ts_list.append(data_dict['grip_left_ts'])
    if USE_GRIPPER_RIGHT and len(data_dict['grip_right_ts']) > 0: valid_ts_list.append(data_dict['grip_right_ts'])

    if not valid_ts_list: return None

    start_time = max([ts[0] for ts in valid_ts_list])
    end_time = min([ts[-1] for ts in valid_ts_list])
    
    if start_time >= end_time:
        print(f"⚠️ 时间戳无效 (Start >= End)，跳过")
        return None

    img1_ts = data_dict['img1_ts']
    valid_mask = (img1_ts >= start_time) & (img1_ts <= end_time)
    target_ts = img1_ts[valid_mask]
    synced_data = {}

    if len(target_ts) == 0: 
        print(f"⚠️ 时间同步后无有效帧，跳过")
        return None

    # --- RGB 同步 ---
    if USE_IMG_MAIN: synced_data['img1'] = data_dict['img1_val'][valid_mask]
    if USE_IMG_SEC:
        idx_interp = interp1d(data_dict['img2_ts'], np.arange(len(data_dict['img2_ts'])), kind='nearest', bounds_error=False, fill_value=0)
        synced_data['img2'] = data_dict['img2_val'][idx_interp(target_ts).astype(int)]

    # --- 🔥 [新增] 深度图同步 ---
    if USE_DEPTH_MAIN and len(data_dict['depth1_ts']) > 0:
        idx_interp = interp1d(data_dict['depth1_ts'], np.arange(len(data_dict['depth1_ts'])), kind='nearest', bounds_error=False, fill_value=0)
        synced_data['depth1'] = data_dict['depth1_val'][idx_interp(target_ts).astype(int)]
    
    if USE_DEPTH_SEC and len(data_dict['depth2_ts']) > 0:
        idx_interp = interp1d(data_dict['depth2_ts'], np.arange(len(data_dict['depth2_ts'])), kind='nearest', bounds_error=False, fill_value=0)
        synced_data['depth2'] = data_dict['depth2_val'][idx_interp(target_ts).astype(int)]

    # --- 机器人状态同步 ---
    if USE_ARM_LEFT: synced_data['arm_left'] = _interpolate_pose(data_dict['arm_left_ts'], data_dict['arm_left_val'], target_ts)
    if USE_ARM_RIGHT: synced_data['arm_right'] = _interpolate_pose(data_dict['arm_right_ts'], data_dict['arm_right_val'], target_ts)
    
    if USE_HEAD and len(data_dict['head_ts']) > 0:
        f = interp1d(data_dict['head_ts'], data_dict['head_val'], axis=0, kind='linear', fill_value="extrapolate")
        synced_data['head'] = f(target_ts)

    if USE_GRIPPER_LEFT and len(data_dict['grip_left_ts']) > 0:
        f = interp1d(data_dict['grip_left_ts'], data_dict['grip_left_val'], axis=0, kind='linear', fill_value="extrapolate")
        synced_data['grip_left'] = f(target_ts)
        
    if USE_GRIPPER_RIGHT and len(data_dict['grip_right_ts']) > 0:
        f = interp1d(data_dict['grip_right_ts'], data_dict['grip_right_val'], axis=0, kind='linear', fill_value="extrapolate")
        synced_data['grip_right'] = f(target_ts)

    # 拼装向量
    state_components = []
    
    if CONTROL_MODE == 'dual':
        state_components.append(synced_data['arm_left'])
        state_components.append(synced_data['arm_right'])
        if USE_HEAD: state_components.append(synced_data['head'])
        state_components.append(synced_data['grip_left'])
        state_components.append(synced_data['grip_right'])
        
    elif CONTROL_MODE == 'left':
        state_components.append(synced_data['arm_left'])
        if USE_HEAD: state_components.append(synced_data['head'])
        state_components.append(synced_data['grip_left'])
        
    elif CONTROL_MODE == 'right':
        state_components.append(synced_data['arm_right'])
        if USE_HEAD: state_components.append(synced_data['head'])
        state_components.append(synced_data['grip_right'])
    
    if len(state_components) > 0:
        synced_data['state'] = np.concatenate(state_components, axis=1)
    
    return synced_data

def _interpolate_pose(src_ts, src_val, target_ts):
    f_pos = interp1d(src_ts, src_val[:, :3], axis=0, kind='linear', fill_value="extrapolate")
    synced_pos = f_pos(target_ts)
    rotations = R.from_quat(src_val[:, 3:])
    slerp = Slerp(src_ts, rotations)
    synced_rot = slerp(target_ts).as_quat()
    return np.concatenate([synced_pos, synced_rot], axis=1)

def save_to_official_zarr(all_data, output_path):
    if len(all_data) == 0: 
        print("❌ 没有任何有效数据被处理，Zarr 保存跳过。")
        return
    print(f"正在合并 {len(all_data)} 个 episodes...")
    
    episode_ends = []
    current_idx = 0
    first_key = list(all_data[0].keys())[0] 
    
    for ep_data in all_data:
        length = len(ep_data[first_key])
        current_idx += length
        episode_ends.append(current_idx)
    
    root = zarr.open(output_path, mode='w')
    data_group = root.create_group('data')
    obs_group = data_group.create_group('obs')
    meta_group = root.create_group('meta')
    
    # RGB
    if USE_IMG_MAIN:
        np_img1 = np.concatenate([ep['img1'] for ep in all_data], axis=0)
        obs_group.create_dataset('image', data=np_img1, chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')
    if USE_IMG_SEC:
        if 'img2' in all_data[0]:
            np_img2 = np.concatenate([ep['img2'] for ep in all_data], axis=0)
            obs_group.create_dataset('image_second', data=np_img2, chunks=(100, IMG_H, IMG_W, 3), dtype='uint8')

    # 🔥 [新增] 保存深度图
    # 假设深度图是 uint16 (毫米)，如果是 float32，dtype需要改为 float32
    if USE_DEPTH_MAIN and 'depth1' in all_data[0]:
        np_depth1 = np.concatenate([ep['depth1'] for ep in all_data], axis=0)
        obs_group.create_dataset('depth', data=np_depth1, chunks=(100, IMG_H, IMG_W, 1), dtype='uint16')
        print(f"写入深度图 (depth): {np_depth1.shape}")

    if USE_DEPTH_SEC and 'depth2' in all_data[0]:
        np_depth2 = np.concatenate([ep['depth2'] for ep in all_data], axis=0)
        obs_group.create_dataset('depth_second', data=np_depth2, chunks=(100, IMG_H, IMG_W, 1), dtype='uint16')
        print(f"写入副深度图 (depth_second): {np_depth2.shape}")

    # State & Action
    if 'state' in all_data[0]:
        np_obs_state = np.concatenate([ep['state'][:-1] for ep in all_data], axis=0)
        np_action = np.concatenate([ep['state'][1:] for ep in all_data], axis=0)
        
        dims = np_obs_state.shape[1]
        print(f"写入状态 (agent_pos): {np_obs_state.shape} -> [Dims: {dims}]")
        print(f"写入动作 (action): {np_action.shape} -> [Dims: {dims}]")
        
        obs_group.create_dataset('agent_pos', data=np_obs_state, dtype='float32')
        data_group.create_dataset('action', data=np_action, dtype='float32')

    meta_group.create_dataset('episode_ends', data=np.array(episode_ends, dtype=np.int64), dtype='int64')
    print(f"✅ 完成！保存至: {output_path}")

def main():
    all_episodes_data = []
    if os.path.isfile(INPUT_PATH): bag_files = [INPUT_PATH]
    else: bag_files = sorted(glob(os.path.join(INPUT_PATH, "*.mcap")))
    
    if not bag_files: print(f"❌ 错误: 找不到 .mcap 文件"); return

    print(f"🚀 运行模式: {CONTROL_MODE.upper()}")
    print(f"📂 输出路径: {OUTPUT_ZARR}")

    for bag_file in bag_files:
        raw_data = read_mcap_data(bag_file)
        synced_ep_data = synchronize_data(raw_data)
        if synced_ep_data is None: 
            print("   -> 跳过此文件")
            continue
        all_episodes_data.append(synced_ep_data)
        
        steps = len(synced_ep_data['img1'])
        dims = synced_ep_data['state'].shape[1] if 'state' in synced_ep_data else 0
        print(f"   -> 成功处理: {steps} 步 (Vec: {dims}D)")
        
    save_to_official_zarr(all_episodes_data, OUTPUT_ZARR)

if __name__ == "__main__":
    main()