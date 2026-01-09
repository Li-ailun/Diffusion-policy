#仅可视化mcap里的深度信息，
#播放的是mcap里的原始数据流
#根据mcap里记录的原始数据流，把深度信息赋予颜色，正常应该是较近的无效处为蓝色，较远的无效处为红色，有效区域内应该是彩色。
#深度信息为：uint16 能存储的最大整数就是 2<16 - 1 = 65535 即0-65535，数字越大表示越远

#脚本输出深度信息的数据类型和最大值，最大值应该是较大变化的，几乎无变化说明深度信息有问题
#对于realsense相机来说， realsense-viewer中的2d模式下，深度画面应该是饱满的，越近颜色越偏蓝色，越远越偏红色。该脚本同理。

import os
import numpy as np
import cv2
from glob import glob
from pathlib import Path 
from rosbags.highlevel import AnyReader

# ==============================================================================
# ⚙️ 用户配置 (USER CONFIG)
# ==============================================================================

# 1. MCAP 文件所在文件夹
INPUT_PATH = '/home/eren/DiffusionPolicy/mcap/mcap_B' 

# 2. 想要检查的深度话题 (Topic)
TOPIC_DEPTH_MAIN = '/zed/zed_node/depth/depth_registered/compressedDepth'
TOPIC_DEPTH_SEC  = '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth'

# 3. 画面显示设置
IMG_W, IMG_H = 640, 360  # 显示窗口大小
MAX_DIST_MM = 2000       # 热力图显示的最远距离 (毫米)

# 4. 🔥 [新增] 播放速度设置
TARGET_FPS = 10         # 默认目标帧率 (FPS)
                         # 30 = 正常速度 (约33ms延迟)
                         # 60 = 快进 (约16ms延迟)
                         # 10 = 慢放 (约100ms延迟)

# ==============================================================================

def decode_depth(msg):
    """
    通用深度解码函数：支持 Raw (16UC1) 和 CompressedDepth
    """
    try:
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        
        # 1. 尝试作为 compressedDepth (带 header) 解码
        depth_img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        
        # 如果解码失败且数据够长，尝试跳过 12 字节 header (标准 ROS compressedDepth)
        if depth_img is None and len(np_arr) > 12:
            depth_img = cv2.imdecode(np_arr[12:], cv2.IMREAD_UNCHANGED)
            
        # 2. 如果还不行，尝试作为 Raw uint16 直接 reshape (针对非压缩 topic)
        if depth_img is None:
             depth_img = np_arr.view(np.uint16).reshape((msg.height, msg.width))

        return depth_img
    except Exception:
        return None

def normalize_to_heatmap(depth_img):
    """
    将 16位 深度图转换为 8位 彩色热力图，方便人眼观察逻辑
    """
    if depth_img is None: return None
    
    # 截断：只关注 0 ~ MAX_DIST_MM 范围内的深度
    depth_clipped = np.clip(depth_img, 0, MAX_DIST_MM)
    
    # 归一化：0~255
    depth_norm = cv2.normalize(depth_clipped, None, 0, 255, cv2.NORM_MINMAX)
    depth_8u = depth_norm.astype(np.uint8)
    
    # 伪彩
    heatmap = cv2.applyColorMap(depth_8u, cv2.COLORMAP_JET)
    return heatmap

def main():
    # 1. 扫描文件
    if os.path.isfile(INPUT_PATH):
        bag_files = [INPUT_PATH]
    else:
        bag_files = sorted(glob(os.path.join(INPUT_PATH, "*.mcap")))
    
    if not bag_files:
        print(f"❌ 找不到 MCAP 文件: {INPUT_PATH}")
        return

    # 初始化等待时间 (毫秒)
    current_wait_ms = int(1000 / TARGET_FPS)

    print(f"🔍 开始检查 {len(bag_files)} 个文件...")
    print(f"🎮 键盘控制:")
    print(f"   [SPACE] 暂停/继续")
    print(f"   [W]     加速 (Delay -5ms)")
    print(f"   [S]     减速 (Delay +5ms)")
    print(f"   [R]     重置速度")
    print(f"   [N]     下一个文件")
    print(f"   [Q]     退出")

    for bag_path in bag_files:
        print(f"\n📂 正在播放: {os.path.basename(bag_path)}")
        
        with AnyReader([Path(bag_path)]) as reader:
            topics = [t for t in [TOPIC_DEPTH_MAIN, TOPIC_DEPTH_SEC] if t]
            connections = [x for x in reader.connections if x.topic in topics]
            
            if not connections:
                print("   ⚠️ 该文件中没有找到指定的深度话题！")
                continue

            for connection, timestamp, rawdata in reader.messages(connections=connections):
                msg = reader.deserialize(rawdata, connection.msgtype)
                
                # 解码
                depth_raw = decode_depth(msg)
                if depth_raw is not None:
                 print(f"数据类型: {depth_raw.dtype}") 
                # 输出应该是 uint16
    
                print(f"最大值: {np.max(depth_raw)}") 
                # 输出应该能看到超过 255 的数字
                if depth_raw is None:
                    continue
                
                # 转热力图
                heatmap = normalize_to_heatmap(depth_raw)
                heatmap = cv2.resize(heatmap, (IMG_W, IMG_H))
                
                # 叠加信息 (话题名 + 速度)
                topic_name = connection.topic.split('/')[-2]
                cv2.putText(heatmap, f"Topic: {topic_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 显示当前速度信息
                speed_text = f"Delay: {current_wait_ms}ms (~{1000//current_wait_ms if current_wait_ms > 0 else 999} FPS)"
                cv2.putText(heatmap, speed_text, (10, IMG_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
                
                # 显示
                window_name = "Main Depth" if connection.topic == TOPIC_DEPTH_MAIN else "Sec Depth"
                cv2.imshow(window_name, heatmap)
                
                # 键盘控制 & 速度控制
                key = cv2.waitKey(current_wait_ms) & 0xFF
                
                if key == ord('q'): # Quit
                    return
                elif key == ord('n'): # Next file
                    break
                elif key == ord(' '): # Pause
                    print("   ⏸️  暂停中... 按任意键继续")
                    cv2.waitKey(0)
                elif key == ord('w'): # Faster
                    current_wait_ms = max(1, current_wait_ms - 5)
                elif key == ord('s'): # Slower
                    current_wait_ms += 5
                elif key == ord('r'): # Reset
                    current_wait_ms = int(1000 / TARGET_FPS)

        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()