#十维 + 第二个相机
#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)


####这是一个用于可视化和校验 Zarr 数据的 Python 脚本。它的核心目的是帮你进行“人肉对齐检查（Sanity Check）”。
# 在使用数据训练模型之前，必须确认：当视频里的机器人开始移动时，屏幕上显示的数值（状态/动作）是否也立刻发生了变化？ 
# 如果有明显的延迟（例如视频动了，数值几帧后才变），训练出的模型效果会很差。
####

#根据zarr数据自动拼接显示界面来观察数据内容

import zarr
import cv2
import numpy as np
import time
import os

# ================= CONFIG (配置区域) =================
# Zarr 文件路径：指向你的双臂数据
ZARR_PATH = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataA_left.zarr' 

# 播放速度 (FPS)
FPS = 15 
# 图像缩放倍率
SCALE = 1.2 # 双臂数据可能有两张图，建议稍微调小一点以免屏幕放不下
# ====================================================

def process_img_for_display(img_raw):
    """辅助函数：处理图像格式"""
    if img_raw.shape[0] == 3: 
        img_raw = np.moveaxis(img_raw, 0, -1)
    img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_RGB2BGR)
    return img_bgr

def draw_text(img, text, line_num, color=(0, 255, 0)):
    """辅助函数：绘制文字"""
    y = 30 + line_num * 30
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def format_vector_display(vec):
    """
    🔥 [核心修改] 增加 18维 双臂数据的解析支持
    """
    dim = len(vec)
    
    # --- 场景 A: 18维 (双臂全功能版) ---
    # 结构: [左臂(7), 右臂(7), 头(2), 左爪(1), 右爪(1)]
    if dim == 18:
        l_arm = vec[0:3]   # 左臂 XYZ
        r_arm = vec[7:10]  # 右臂 XYZ (从第7位开始)
        head  = vec[14:16] # 头 Yaw/Pitch
        l_grip = vec[16]
        r_grip = vec[17]
        
        return [
            (f"L-Arm: [{l_arm[0]:.2f}, {l_arm[1]:.2f}, {l_arm[2]:.2f}]", (255, 255, 0)),   # 青色
            (f"R-Arm: [{r_arm[0]:.2f}, {r_arm[1]:.2f}, {r_arm[2]:.2f}]", (255, 0, 255)),   # 洋红
            (f"Head : [{head[0]:.2f}, {head[1]:.2f}]", (200, 200, 200)),
            # 显示两个夹爪的状态
            (f"L-Grip: {l_grip:.2f} | R-Grip: {r_grip:.2f}", (0, 255, 0))
        ]

    # --- 场景 B: 10维 (单臂标准版) ---
    elif dim == 10:
        arm = vec[:3]
        head = vec[7:9]
        grip = vec[9]
        return [
            (f"Arm XYZ: [{arm[0]:.2f}, {arm[1]:.2f}, {arm[2]:.2f}]", (0, 255, 255)),
            (f"Head Y/P: [{head[0]:.2f}, {head[1]:.2f}]", (255, 100, 255)),
            (f"Gripper: {grip:.2f} {'(OPEN)' if grip>0.5 else '(CLOSE)'}", (0, 255, 0) if grip>0.5 else (0,0,255))
        ]
    
    # --- 场景 C: 8维 (单臂无头版) ---
    elif dim == 8:
        arm = vec[:3]
        grip = vec[7]
        return [
            (f"Arm XYZ: [{arm[0]:.2f}, {arm[1]:.2f}, {arm[2]:.2f}]", (0, 255, 255)),
            (f"Head: [DISABLED]", (100, 100, 100)),
            (f"Gripper: {grip:.2f}", (0, 255, 0) if grip>0.5 else (0,0,255))
        ]
    
    # --- 场景 D: 其他 ---
    else:
        raw_str = np.array2string(vec, precision=2, separator=',', suppress_small=True)
        return [(f"Raw ({dim}D): {raw_str}", (200, 200, 200))]

def main():
    if not os.path.exists(ZARR_PATH):
        print(f"❌ 错误: 找不到文件 {ZARR_PATH}")
        return

    print(f"📂 正在打开: {ZARR_PATH} ...")
    try:
        root = zarr.open(ZARR_PATH, mode='r')
    except Exception as e:
        print(f"❌ 打开失败: {e}")
        return

    # ========================================================
    # 1. 自动发现图像
    # ========================================================
    obs_group = root['data/obs']
    img_keys = []
    
    for key in obs_group.keys():
        item = obs_group[key]
        if hasattr(item, 'shape') and len(item.shape) >= 3:
            if 'image' in key or 'camera' in key:
                img_keys.append(key)
    
    img_keys.sort() # 确保顺序一致
    
    if not img_keys:
        print("❌ 未找到任何图像数据！")
        return
    
    print(f"👀 检测到 {len(img_keys)} 路图像流: {img_keys}")
    img_datasets = [obs_group[k] for k in img_keys]

    # ========================================================
    # 2. 读取状态与动作
    # ========================================================
    if 'agent_pos' in obs_group:
        states = obs_group['agent_pos']
    elif 'state' in obs_group:
        states = obs_group['state']
    else:
        print("❌ 未找到状态数据")
        return

    actions = root['data/action']
    episode_ends = root['meta/episode_ends'][:]

    state_dim = states.shape[1]
    print(f"🤖 检测到状态维度: {state_dim}D")

    # ========================================================
    # 3. 播放循环
    # ========================================================
    total_steps = len(img_datasets[0])
    current_episode_idx = 0
    start_idx = 0
    end_idx = episode_ends[0]
    idx = 0
    paused = False

    print("\n---------- 播放开始 ----------")
    print(f"Total Episodes: {len(episode_ends)}")
    print("🎮 控制: [空格]=暂停/继续, [N]=下一帧, [B]=上一帧, [Q]=退出")
    
    while idx < total_steps:
        if idx >= end_idx:
            current_episode_idx += 1
            if current_episode_idx >= len(episode_ends):
                print("🏁 播放结束")
                break
            start_idx = end_idx
            end_idx = episode_ends[current_episode_idx]
            print(f"--> Episode {current_episode_idx}")

        # A. 图像拼接
        display_list = []
        for i, ds in enumerate(img_datasets):
            raw = ds[idx]
            processed = process_img_for_display(raw)
            cv2.putText(processed, img_keys[i], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
            display_list.append(processed)
        
        combined_img = np.hstack(display_list)
        if SCALE != 1.0:
            combined_img = cv2.resize(combined_img, (0, 0), fx=SCALE, fy=SCALE)

        # B. 显示 HUD
        s = states[idx]
        ep_step = idx - start_idx
        draw_text(combined_img, f"Ep:{current_episode_idx} | Step:{ep_step}/{end_idx-start_idx}", 0)
        
        info_lines = format_vector_display(s)
        for i, (text, color) in enumerate(info_lines):
            draw_text(combined_img, text, i+1, color)

        cv2.imshow('Universal Zarr Player', combined_img)

        # C. 控制
        wait_time = 0 if paused else int(1000/FPS)
        key = cv2.waitKey(wait_time) & 0xFF
        
        if key == ord('q'): break
        elif key == ord(' '): paused = not paused
        elif key == ord('n') and paused: idx += 1
        elif key == ord('b') and paused: idx = max(0, idx - 1)
        
        if not paused: idx += 1

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()