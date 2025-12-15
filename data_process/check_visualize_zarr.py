#十维 + 第二个相机
#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)


####这是一个用于可视化和校验 Zarr 数据的 Python 脚本。它的核心目的是帮你进行“人肉对齐检查（Sanity Check）”。
# 在使用数据训练模型之前，必须确认：当视频里的机器人开始移动时，屏幕上显示的数值（状态/动作）是否也立刻发生了变化？ 
# 如果有明显的延迟（例如视频动了，数值几帧后才变），训练出的模型效果会很差。
####

####
# Zarr 数据集校验工具 (Dual-Cam & 10-DOF Version)
# 核心目的：检查图像与数据的同步性（人肉对齐检查）
####

import zarr
import cv2
import numpy as np
import time
import os

# ================= CONFIG =================
# 指向你的新 Zarr 文件路径
ZARR_PATH = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataC_final.zarr'
# 播放速度 (FPS)
FPS = 15 
# 图像缩放倍率 (方便看清细节)
SCALE = 2.0
# ==========================================

def process_img_for_display(img_raw):
    """辅助函数：处理图像格式 (Channel转换 + BGR转换)"""
    # 检查维度: (C, H, W) -> (H, W, C)
    if img_raw.shape[0] == 3: 
        img_raw = np.moveaxis(img_raw, 0, -1)
    
    # RGB -> BGR (OpenCV 需要 BGR)
    img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_RGB2BGR)
    return img_bgr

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
    # 1. 读取数据 (自动适配官方路径)
    # ========================================================
    
    # --- A. 读取主相机 ---
    if 'data/obs/image' in root:
        imgs_main = root['data/obs/image']
        print("✅ 主相机 (Main): data/obs/image")
    else:
        print("❌ 错误: 找不到主相机数据!")
        return

    # --- B. 🔥 读取副相机 (如果存在) ---
    imgs_sec = None
    if 'data/obs/image_second' in root:
        imgs_sec = root['data/obs/image_second']
        print("✅ 副相机 (Second): data/obs/image_second")
    else:
        print("⚠️ 提示: 未找到副相机数据 (单摄模式)")

    # --- C. 读取状态 (10维) ---
    if 'data/obs/agent_pos' in root:
        states = root['data/obs/agent_pos']
        print(f"✅ 机器人状态: data/obs/agent_pos (Shape: {states.shape})")
    else:
        print("❌ 错误: 找不到状态数据!")
        return

    # --- D. 读取动作 ---
    actions = root['data/action']
    episode_ends = root['meta/episode_ends'][:]

    total_steps = len(imgs_main)
    print(f"\n📊 统计信息:")
    print(f"  - 总帧数: {total_steps}")
    print(f"  - Episodes: {len(episode_ends)}")
    
    current_episode_idx = 0
    start_idx = 0
    end_idx = episode_ends[0]

    paused = False
    idx = 0

    print("\n🎮 操作指南:")
    print("  [空格]: 暂停/继续")
    print("  [N]: 下一帧 (暂停时)")
    print("  [B]: 上一帧 (暂停时)")
    print("  [Q]: 退出")
    print("-" * 50)

    while idx < total_steps:
        # 1. Episode 切换逻辑
        if idx >= end_idx:
            current_episode_idx += 1
            if current_episode_idx >= len(episode_ends):
                print("🏁 所有 Episodes 播放完毕。")
                break
            
            start_idx = end_idx
            end_idx = episode_ends[current_episode_idx]
            print(f"--- 播放 Episode {current_episode_idx} ---")

        # 2. 图像处理与拼接
        img1 = process_img_for_display(imgs_main[idx])
        
        # 如果有副相机，左右拼接
        if imgs_sec is not None:
            img2 = process_img_for_display(imgs_sec[idx])
            # 水平拼接 (Hstack)
            display_img = np.hstack([img1, img2])
        else:
            display_img = img1

        # 放大便于观察
        display_img = cv2.resize(display_img, (0, 0), fx=SCALE, fy=SCALE) 

        # 3. 读取数值 (10维)
        s = states[idx] # state
        a = actions[idx] # action

        # 4. 绘制信息 HUD
        # 顶部栏: 进度
        ep_step = idx - start_idx
        cv2.putText(display_img, f"Ep:{current_episode_idx} | Step:{ep_step}/{end_idx-start_idx}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # --- 第一行: Arm (XYZ) ---
        # 假设前3维是 XYZ
        cv2.putText(display_img, f"Arm XYZ: [{s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f}]", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # --- 第二行: Head (Yaw/Pitch) ---
        # 第 7, 8 维 (索引 7, 8)
        head_str = "N/A"
        if len(s) >= 9:
            head_str = f"[{s[7]:.2f}, {s[8]:.2f}]"
        cv2.putText(display_img, f"Head Y/P: {head_str}", 
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 2)

        # --- 第三行: 🔥 Gripper (夹爪) ---
        # 第 9 维 (索引 9)
        grip_str = "N/A"
        color = (200, 200, 200)
        if len(s) >= 10:
            val = s[9]
            grip_str = f"{val:.2f}"
            # 如果数值大(张开)显绿色，数值小(闭合)显红色，方便直观判断
            if val > 0.5: 
                color = (0, 255, 0) # Green (Open)
                grip_str += " (OPEN)"
            else: 
                color = (0, 0, 255) # Red (Closed)
                grip_str += " (CLOSE)"
                
        cv2.putText(display_img, f"Gripper: {grip_str}", 
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow('Dual-Cam Data Check', display_img)

        # 5. 按键控制
        wait_time = 0 if paused else int(1000/FPS)
        key = cv2.waitKey(wait_time) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('n') and paused:
            idx += 1
        elif key == ord('b') and paused: # Back
            idx = max(0, idx - 1)
        
        if not paused:
            idx += 1

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()