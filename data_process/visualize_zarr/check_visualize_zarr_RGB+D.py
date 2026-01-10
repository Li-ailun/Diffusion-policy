#十维 + 第二个相机
#5路输入 (一维头部图像 + 一维副图像 + 七维机械臂末端 + 二维颈部 + 一维夹爪) 和 3路输出 (七维机械臂末端 + 二维颈部 + 一维夹爪)


####这是一个用于可视化和校验 Zarr 数据的 Python 脚本。它的核心目的是帮你进行“人肉对齐检查（Sanity Check）”。
# 在使用数据训练模型之前，必须确认：当视频里的机器人开始移动时，屏幕上显示的数值（状态/动作）是否也立刻发生了变化？ 
# 如果有明显的延迟（例如视频动了，数值几帧后才变），训练出的模型效果会很差。
####

#根据zarr数据自动拼接显示界面来观察数据内容

#必须在开始训练之前检查zarr数据，观察数据是否对齐等！！！！！数据可用再开始训练！！！

import zarr
import cv2
import numpy as np
import time
import os
import sys

# ================= CONFIG (配置区域) =================
ZARR_PATH = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataF_left_depth.zarr'

FPS = 15 
SCALE = 2.0 
# ====================================================

def process_img_for_display(img_raw):
    """
    处理图像：支持 RGB 和 Depth
    """
    if img_raw.ndim == 3 and (img_raw.shape[0] == 3 or img_raw.shape[0] == 1): 
        img_raw = np.moveaxis(img_raw, 0, -1)
    
    is_depth = (img_raw.ndim == 2) or (img_raw.ndim == 3 and img_raw.shape[-1] == 1)

    if is_depth:
        depth_map = img_raw.squeeze()
        # 归一化深度图以便可视化 (0-255)
        # 注意：这里的 min/max 是基于当前帧的，如果全黑可能是全0
        min_val, max_val = np.min(depth_map), np.max(depth_map)
        if max_val > min_val:
            depth_norm = (depth_map - min_val) / (max_val - min_val) * 255
        else:
            depth_norm = depth_map * 0
            
        depth_uint8 = depth_norm.astype(np.uint8)
        img_display = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
    else:
        img_display = cv2.cvtColor(img_raw, cv2.COLOR_RGB2BGR)

    return img_display

def draw_text(img, text, line_num, color=(0, 255, 0), font_scale=0.6, thickness=2):
    y = 30 + line_num * 30
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

def print_zarr_info(root):
    print("\n" + "="*50)
    print("📦 Zarr 数据集内容概览:")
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
    print("🔍 模式分析:")
    print(f"  👉 输入状态维度: {state_dim}D")
    mode_str = "Unknown"
    if state_dim == 18: mode_str = "双臂全功能"
    elif state_dim == 16: mode_str = "双臂无头"
    elif state_dim == 10: mode_str = "单臂标准"
    elif state_dim == 8: mode_str = "单臂无头"
    else: print(f"  ⚠️ 未知维度结构")
    print("-" * 30 + "\n")
    return mode_str

def format_vector_display(vec):
    dim = len(vec)
    if dim == 18: 
        l_arm = vec[0:3]; r_arm = vec[7:10]; head = vec[14:16]; l_grip = vec[16]; r_grip = vec[17]
        return [
            (f"L-Arm: {l_arm[0]:.2f}, {l_arm[1]:.2f}, {l_arm[2]:.2f}", (255, 255, 0)),
            (f"R-Arm: {r_arm[0]:.2f}, {r_arm[1]:.2f}, {r_arm[2]:.2f}", (255, 0, 255)),
            (f"Head : {head[0]:.2f}, {head[1]:.2f}", (200, 200, 200)),
            (f"Grips: L={l_grip:.2f} | R={r_grip:.2f}", (0, 255, 0))
        ]
    elif dim == 10:
        arm = vec[:3]; head = vec[7:9]; grip = vec[9]
        return [
            (f"Arm: {arm[0]:.2f}, {arm[1]:.2f}, {arm[2]:.2f}", (0, 255, 255)),
            (f"Head: {head[0]:.2f}, {head[1]:.2f}", (255, 100, 255)),
            (f"Grip: {grip:.2f}", (0, 255, 0))
        ]
    elif dim == 8: # 单臂无头
        arm = vec[:3]; grip = vec[7]
        return [
            (f"Arm: {arm[0]:.2f}, {arm[1]:.2f}, {arm[2]:.2f}", (0, 255, 255)),
            (f"Grip: {grip:.2f}", (0, 255, 0))
        ]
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

    print_zarr_info(root)

    obs_group = root['data/obs']
    img_keys = [k for k in obs_group.keys() if 'image' in k or 'camera' in k or 'depth' in k]
    img_keys.sort()
    
    if not img_keys: 
        print("❌ 未找到图像或深度数据")
        return
    
    print(f"✅ 发现视觉数据: {img_keys}")
    
    img_datasets = [obs_group[k] for k in img_keys]
    states = obs_group['agent_pos'] if 'agent_pos' in obs_group else obs_group['state']
    episode_ends = root['meta/episode_ends'][:]
    total_episodes = len(episode_ends)
    
    state_dim = states.shape[1]
    analyze_mode(state_dim)
    
    current_episode_idx = 0
    start_idx = 0
    end_idx = episode_ends[0]
    idx = 0
    
    paused = False
    
    # 🔥 [新增] 输入模式状态变量
    input_mode = False
    input_buffer = ""

    print("\n---------- 播放器就绪 ----------")
    print("🎮 控制指南:")
    print("  [Space] 暂停/播放")
    print("  [N] 下一帧 (暂停时)")
    print("  [B] 上一帧 (暂停时)")
    print("  [Q] 退出")
    print("  🔥 [E] 跳转到指定 Episode (输入数字后回车)")
    print("--------------------------------")

    cv2.namedWindow('Zarr Player', cv2.WINDOW_NORMAL)
    cv2.moveWindow('Zarr Player', 100, 100)

    try:
        while True:
            # --- 自动播放逻辑 ---
            if not input_mode and idx >= end_idx:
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

            # --- 渲染图像 ---
            display_list = []
            for i, ds in enumerate(img_datasets):
                # 保护边界
                safe_idx = min(idx, len(ds)-1)
                raw = ds[safe_idx]
                processed = process_img_for_display(raw)
                label = img_keys[i]
                cv2.putText(processed, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                display_list.append(processed)
            
            combined_img = np.hstack(display_list)
            if SCALE != 1.0:
                combined_img = cv2.resize(combined_img, (0, 0), fx=SCALE, fy=SCALE)

            # --- 绘制信息 ---
            ep_step = idx - start_idx
            ep_len = end_idx - start_idx
            
            draw_text(combined_img, f"Episode: {current_episode_idx} / {total_episodes-1}", 0, (0, 255, 255))
            draw_text(combined_img, f"Step: {ep_step} / {ep_len} (Global: {idx})", 1)
            
            # 绘制状态向量
            safe_idx = min(idx, len(states)-1)
            s = states[safe_idx]
            info_lines = format_vector_display(s)
            for i, (text, color) in enumerate(info_lines):
                draw_text(combined_img, text, i+2, color)

            # --- 🔥 [新增] 绘制输入框 (如果处于输入模式) ---
            if input_mode:
                h, w = combined_img.shape[:2]
                overlay = combined_img.copy()
                # 绘制半透明黑色背景
                cv2.rectangle(overlay, (0, h//2 - 40), (w, h//2 + 40), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.8, combined_img, 0.2, 0, combined_img)
                
                prompt = f"GOTO Episode (0-{total_episodes-1}): {input_buffer}_"
                # 居中文字
                text_size = cv2.getTextSize(prompt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
                text_x = (w - text_size[0]) // 2
                cv2.putText(combined_img, prompt, (text_x, h//2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow('Zarr Player', combined_img)

            # --- 键盘控制 ---
            # 如果暂停或输入模式，无限等待；否则按 FPS 等待
            wait_time = 0 if (paused or input_mode) else int(1000/FPS)
            key = cv2.waitKey(wait_time) & 0xFF

            if key == 3: raise KeyboardInterrupt # Ctrl+C
            
            # 处理特殊按键 255 (无按键)
            if key == 255:
                if not paused and not input_mode: idx += 1
                continue

            # --- 输入模式逻辑 ---
            if input_mode:
                if key == 27: # ESC 取消
                    input_mode = False
                    input_buffer = ""
                    print("🚫 取消跳转")
                elif key == 13: # Enter 确认
                    if input_buffer.isdigit():
                        target_ep = int(input_buffer)
                        if 0 <= target_ep < total_episodes:
                            current_episode_idx = target_ep
                            # 计算新的 start/end
                            start_idx = 0 if target_ep == 0 else episode_ends[target_ep - 1]
                            end_idx = episode_ends[target_ep]
                            idx = start_idx
                            print(f"⏩ 跳转成功: Episode {target_ep}")
                        else:
                            print(f"⚠️ 范围错误: {target_ep} (最大 {total_episodes-1})")
                    input_mode = False
                    input_buffer = ""
                elif key == 8: # Backspace
                    input_buffer = input_buffer[:-1]
                elif 48 <= key <= 57: # 数字 0-9
                    input_buffer += chr(key)
            
            # --- 常规控制模式 ---
            else:
                if key == ord('q'): break
                elif key == ord(' '): paused = not paused
                elif key == ord('n'): # Next frame
                    idx = min(idx + 1, end_idx - 1)
                    paused = True
                elif key == ord('b'): # Back frame
                    idx = max(idx - 1, start_idx)
                    paused = True
                elif key == ord('e'): # Enable Input Mode
                    input_mode = True
                    paused = True # 自动暂停方便输入
                    input_buffer = ""

            # 自动前进
            if not paused and not input_mode:
                idx += 1

    except KeyboardInterrupt:
        print("\n👋 退出")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()