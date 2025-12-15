#九维

####这是一个用于可视化和校验 Zarr 数据的 Python 脚本。它的核心目的是帮你进行“人肉对齐检查（Sanity Check）”。
# 在使用数据训练模型之前，必须确认：当视频里的机器人开始移动时，屏幕上显示的数值（状态/动作）是否也立刻发生了变化？ 
# 如果有明显的延迟（例如视频动了，数值几帧后才变），训练出的模型效果会很差。
####

import zarr
import cv2
import numpy as np
import time
import os

# ================= CONFIG =================
# 指向你的 Zarr 文件路径 (请确保指向 .zarr 文件夹)
ZARR_PATH = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataB.zarr'
# 播放速度 (FPS)
FPS = 15 
# ==========================================

def main():
    if not os.path.exists(ZARR_PATH):
        print(f"Error: File not found at {ZARR_PATH}")
        return

    print(f"Opening {ZARR_PATH}...")
    try:
        root = zarr.open(ZARR_PATH, mode='r')
    except Exception as e:
        print(f"Error opening Zarr file: {e}")
        return

    # ========================================================
    # 核心修改：适配官方 Robomimic 格式结构
    # ========================================================
    
    # 1. 读取图像 (官方路径: data/obs/image)
    if 'data/obs/image' in root:
        imgs = root['data/obs/image']
        print("Loaded images from: data/obs/image (Official)")
    elif 'data/img' in root:
        imgs = root['data/img']
        print("Loaded images from: data/img (Legacy)")
    else:
        print("Error: Cannot find image data!")
        return

    # 2. 读取状态 (官方路径: data/obs/agent_pos)
    if 'data/obs/agent_pos' in root:
        states = root['data/obs/agent_pos']
        print("Loaded states from: data/obs/agent_pos (Official)")
    elif 'data/state' in root:
        states = root['data/state']
        print("Loaded states from: data/state (Legacy)")
    else:
        print("Error: Cannot find state data!")
        return

    # 3. 读取动作 (通常还在 data/action)
    actions = root['data/action']
    episode_ends = root['meta/episode_ends'][:]

    total_steps = len(imgs)
    print(f"Total samples: {total_steps}")
    print(f"Total episodes: {len(episode_ends)}")
    print(f"Image Shape: {imgs.shape}")
    
    current_episode_idx = 0
    start_idx = 0
    end_idx = episode_ends[0]

    paused = False
    idx = 0

    print("\nControls:")
    print("  [SPACE]: Pause/Resume")
    print("  [N]: Next Frame (when paused)")
    print("  [Q]: Quit")

    while idx < total_steps:
        # 1. 检查是否切换 Episode
        if idx >= end_idx:
            current_episode_idx += 1
            if current_episode_idx >= len(episode_ends):
                print("End of all episodes.")
                break
            
            start_idx = end_idx
            end_idx = episode_ends[current_episode_idx]
            print(f"--- Starting Episode {current_episode_idx} ---")

        # 2. 读取图像
        img_raw = imgs[idx]
        
        # 这里的 img 可能是 (H, W, C) 也可能是 (C, H, W)，视之前的处理而定
        # 通常 Robomimic 格式里存的是 (H, W, C)
        if img_raw.shape[0] == 3: # 如果是 Channel First (3, H, W)
            img_raw = np.moveaxis(img_raw, 0, -1) # 转回 (H, W, 3)
            
        # 转换颜色 BGR 用于 OpenCV
        img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_RGB2BGR)

        # 3. 读取数值
        curr_state = states[idx]
        curr_action = actions[idx]

        # 4. 绘制
        display_img = cv2.resize(img_bgr, (0, 0), fx=2.0, fy=2.0) 
        
        ep_step = idx - start_idx
        cv2.putText(display_img, f"Ep: {current_episode_idx} | Step: {ep_step}/{end_idx-start_idx}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示状态
        pos_str = f"State: [{curr_state[0]:.2f}, {curr_state[1]:.2f}, ...]"
        cv2.putText(display_img, pos_str, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # 显示动作
        diff = np.linalg.norm(curr_action[:3] - curr_state[:3])
        color = (0, 0, 255) if diff > 0.001 else (100, 100, 100)
        cv2.putText(display_img, f"Action Diff: {diff:.4f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow('Official Data Check', display_img)

        # 5. 控制
        key = cv2.waitKey(0 if paused else int(1000/FPS)) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('n'):
            pass 
        
        if not paused:
            idx += 1
        if paused and key == ord('n'):
            idx += 1

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()