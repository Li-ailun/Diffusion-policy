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
import sys

# ================= CONFIG (配置区域) =================
# Zarr 文件路径
ZARR_PATH = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataA_left.zarr' 

# 播放速度 (FPS)
FPS = 15 
# 图像缩放倍率
SCALE = 1.0 
# ====================================================

def process_img_for_display(img_raw):
    if img_raw.shape[0] == 3: 
        img_raw = np.moveaxis(img_raw, 0, -1)
    img_bgr = cv2.cvtColor(img_raw, cv2.COLOR_RGB2BGR)
    return img_bgr

def draw_text(img, text, line_num, color=(0, 255, 0), font_scale=0.6, thickness=2):
    y = 30 + line_num * 30
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

def print_zarr_info(root):
    """打印 Zarr 文件内容的详细树状结构和形状"""
    print("\n" + "="*50)
    print("📦 Zarr 数据集内容概览 (Content Inspection):")
    print("="*50)

    def visit_func(name, obj):
        indent = "  " * (name.count('/') + 1)
        if isinstance(obj, zarr.Array):
            print(f"{indent}📄 {name.split('/')[-1]} : {obj.shape} ({obj.dtype})")
        elif isinstance(obj, zarr.Group):
            print(f"{indent}📂 {name.split('/')[-1]}/")

    print("root/")
    root.visititems(visit_func)
    print("="*50 + "\n")

def analyze_mode(state_dim):
    """智能分析机器人模式"""
    print("🔍 模式分析 (Mode Analysis):")
    print(f"  👉 输入状态维度: {state_dim}D")
    
    mode_str = "Unknown"
    
    # --- 18D: 双臂全功能 ---
    if state_dim == 18:
        mode_str = "双臂全功能 (Dual Arm Full)"
        print("  ✅ 判定为: [双臂] Left(7)+Right(7)+Head(2)+Grip(2)")
        
    # --- 16D: 双臂无头 (新增) ---
    elif state_dim == 16:
        mode_str = "双臂无头 (Dual Arm No-Head)"
        print("  ✅ 判定为: [双臂无头] Left(7)+Right(7)+Grip(2)")
        
    # --- 10D: 单臂标准 ---
    elif state_dim == 10:
        mode_str = "单臂标准 (Single Arm Standard)"
        print("  ✅ 判定为: [单臂（不区分左右臂，推理脚本自动区分）] Arm(7)+Head(2)+Grip(1)")
        
    # --- 8D: 单臂无头 ---
    elif state_dim == 8:
        mode_str = "单臂无头 (Single Arm No-Head)"
        print("  ✅ 判定为: [单臂（不区分左右臂，推理脚本自动区分）] Arm(7)+Grip(1)")
        
    else:
        print(f"  ⚠️ 未知维度结构")
    
    print("-" * 30 + "\n")
    return mode_str

def format_vector_display(vec):
    """解析 18/16/10/8 维机器人状态"""
    dim = len(vec)
    
    # === 18维: 双臂 + 头 ===
    if dim == 18: 
        l_arm = vec[0:3]; r_arm = vec[7:10]; head = vec[14:16]; l_grip = vec[16]; r_grip = vec[17]
        return [
            (f"L-Arm: {l_arm[0]:.2f}, {l_arm[1]:.2f}, {l_arm[2]:.2f}", (255, 255, 0)),
            (f"R-Arm: {r_arm[0]:.2f}, {r_arm[1]:.2f}, {r_arm[2]:.2f}", (255, 0, 255)),
            (f"Head : {head[0]:.2f}, {head[1]:.2f}", (200, 200, 200)),
            (f"Grips: L={l_grip:.2f} | R={r_grip:.2f}", (0, 255, 0))
        ]
        
    # === 16维: 双臂 (无头) [新增] ===
    elif dim == 16:
        l_arm = vec[0:3]   # 0-2
        r_arm = vec[7:10]  # 7-9
        l_grip = vec[14]   # 14
        r_grip = vec[15]   # 15
        return [
            (f"L-Arm: {l_arm[0]:.2f}, {l_arm[1]:.2f}, {l_arm[2]:.2f}", (255, 255, 0)), # 青色
            (f"R-Arm: {r_arm[0]:.2f}, {r_arm[1]:.2f}, {r_arm[2]:.2f}", (255, 0, 255)), # 洋红
            (f"Head : [DISABLED]", (100, 100, 100)), # 灰色
            (f"Grips: L={l_grip:.2f} | R={r_grip:.2f}", (0, 255, 0))
        ]

    # === 10维: 单臂 + 头 ===
    elif dim == 10:
        arm = vec[:3]; head = vec[7:9]; grip = vec[9]
        return [
            (f"Arm: {arm[0]:.2f}, {arm[1]:.2f}, {arm[2]:.2f}", (0, 255, 255)),
            (f"Head: {head[0]:.2f}, {head[1]:.2f}", (255, 100, 255)),
            (f"Grip: {grip:.2f}", (0, 255, 0))
        ]
        
    # === 8维: 单臂 (无头) ===
    elif dim == 8:
        arm = vec[:3]; grip = vec[7]
        return [(f"Arm: {arm[0]:.2f}, {arm[1]:.2f}, {arm[2]:.2f} | Grip: {grip:.2f}", (0, 255, 255))]
        
    else:
        return [(f"Raw {dim}D: {vec[:4]}...", (200, 200, 200))]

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

    # 1. 打印详细信息
    print_zarr_info(root)

    # 2. 发现图像
    obs_group = root['data/obs']
    img_keys = [k for k in obs_group.keys() if 'image' in k or 'camera' in k]
    img_keys.sort()
    
    if not img_keys: 
        print("❌ 未找到图像数据")
        return
    
    img_datasets = [obs_group[k] for k in img_keys]

    # 3. 状态与分析
    states = obs_group['agent_pos'] if 'agent_pos' in obs_group else obs_group['state']
    episode_ends = root['meta/episode_ends'][:]
    total_episodes = len(episode_ends)
    total_steps = len(states)
    
    state_dim = states.shape[1]
    analyze_mode(state_dim) # 打印模式分析
    
    print(f"📊 统计数据:")
    print(f"  - 总帧数 (Total Steps): {total_steps}")
    print(f"  - 回合数 (Episodes)   : {total_episodes}")
    print(f"  - 平均帧数/回合       : {total_steps / total_episodes:.1f}")
    
    # 4. 播放器初始化
    current_episode_idx = 0
    start_idx = 0
    end_idx = episode_ends[0]
    idx = 0
    
    paused = False
    input_mode = False
    input_buffer = ""

    print("\n---------- 播放器就绪 ----------")
    print("🎮 控制: [Space]=暂停, [N/B]=逐帧, [E]=跳转Episode, [Q]=退出")
    print("🛑 退出: 可按 [Q] 或 [Ctrl+C]")

    cv2.namedWindow('Zarr Player', cv2.WINDOW_NORMAL)
    cv2.moveWindow('Zarr Player', 100, 100)

    try:
        while True:
            # --- A. 自动跳转逻辑 ---
            if idx >= end_idx:
                current_episode_idx += 1
                if current_episode_idx >= total_episodes:
                    print("🏁 播放结束，重置到开头")
                    current_episode_idx = 0
                    idx = 0
                    start_idx = 0
                    end_idx = episode_ends[0]
                else:
                    start_idx = end_idx
                    end_idx = episode_ends[current_episode_idx]

            # --- B. 图像渲染 ---
            display_list = []
            for i, ds in enumerate(img_datasets):
                raw = ds[idx]
                processed = process_img_for_display(raw)
                cv2.putText(processed, img_keys[i], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                display_list.append(processed)
            
            combined_img = np.hstack(display_list)
            if SCALE != 1.0:
                combined_img = cv2.resize(combined_img, (0, 0), fx=SCALE, fy=SCALE)

            # --- C. HUD 显示 ---
            ep_step = idx - start_idx
            ep_len = end_idx - start_idx
            
            draw_text(combined_img, f"Episode: {current_episode_idx} / {total_episodes-1}", 0, (0, 255, 255))
            draw_text(combined_img, f"Step: {ep_step} / {ep_len} (Global: {idx})", 1)
            
            s = states[idx]
            info_lines = format_vector_display(s)
            for i, (text, color) in enumerate(info_lines):
                draw_text(combined_img, text, i+2, color)

            # UI 绘制
            if input_mode:
                h, w = combined_img.shape[:2]
                overlay = combined_img.copy()
                cv2.rectangle(overlay, (0, h//2 - 50), (w, h//2 + 50), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, combined_img, 0.3, 0, combined_img)
                prompt = f"GOTO Episode (0-{total_episodes-1}): {input_buffer}_"
                cv2.putText(combined_img, prompt, (50, h//2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            cv2.imshow('Zarr Player', combined_img)

            # --- D. 键盘控制 ---
            wait_time = 0 if (paused or input_mode) else int(1000/FPS)
            
            key = cv2.waitKey(wait_time) & 0xFF

            if key == 3: # Ctrl+C
                raise KeyboardInterrupt
            
            if key == 255: # 无按键
                if not paused and not input_mode: idx += 1
                continue

            # === 输入模式 ===
            if input_mode:
                if key == 27: # ESC
                    input_mode = False; input_buffer = ""
                elif key == 13: # Enter
                    if input_buffer.isdigit():
                        target_ep = int(input_buffer)
                        if 0 <= target_ep < total_episodes:
                            current_episode_idx = target_ep
                            start_idx = 0 if target_ep == 0 else episode_ends[target_ep - 1]
                            end_idx = episode_ends[target_ep]
                            idx = start_idx
                            print(f"⏩ 跳转到 Episode {target_ep}")
                        else:
                            print(f"⚠️ Episode {target_ep} 超出范围!")
                    input_mode = False; input_buffer = ""
                elif key == 8: # Backspace
                    input_buffer = input_buffer[:-1]
                elif 48 <= key <= 57: # 0-9
                    input_buffer += chr(key)
            
            # === 普通模式 ===
            else:
                if key == ord('q'): break
                elif key == ord(' '): paused = not paused
                elif key == ord('n'): idx = min(idx + 1, end_idx - 1); paused = True
                elif key == ord('b'): idx = max(idx - 1, start_idx); paused = True
                elif key == ord('e'): input_mode = True; paused = True; input_buffer = ""
                elif key == 83: idx = end_idx 
                elif key == 81: 
                    if current_episode_idx > 0:
                        target_ep = current_episode_idx - 1
                        start_idx = 0 if target_ep == 0 else episode_ends[target_ep - 1]
                        end_idx = episode_ends[target_ep]
                        idx = start_idx; current_episode_idx = target_ep

            if not paused and not input_mode: idx += 1

    except KeyboardInterrupt:
        print("\n\n👋 用户强制退出 (Ctrl+C)")
    finally:
        cv2.destroyAllWindows()
        print("✅ 播放器已关闭")

if __name__ == "__main__":
    main()


