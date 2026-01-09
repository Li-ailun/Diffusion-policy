import os
import shutil

def move_mcap_files():
    # ================= 配置区域 =================
    # 源文件夹路径 (存放那些 Left_Task... 文件夹的地方)
    source_base_dir = "/home/eren/MCAP"
    
    # 目标文件夹路径 (你要把 .mcap 集中存放的地方)
    target_dir = "/home/eren/DiffusionPolicy/mcap/mcap_B"
    # ===========================================

    # 1. 如果目标目录不存在，自动创建
    if not os.path.exists(target_dir):
        print(f"目标目录不存在，正在创建: {target_dir}")
        os.makedirs(target_dir)

    print(f"正在扫描目录: {source_base_dir} ...")
    
    count = 0
    # 2. 遍历源目录下的所有项目
    for folder_name in os.listdir(source_base_dir):
        folder_path = os.path.join(source_base_dir, folder_name)

        # 3. 确保它是一个文件夹 (忽略原本就在根目录的文件)
        if os.path.isdir(folder_path):
            
            # 逻辑改进：
            # 不再硬性检查 "my_recording" 开头。
            # 只要文件夹里包含 "文件夹名_0.mcap"，我们就认为它是目标数据。
            # 这将自动兼容 Left_..., Middle_..., Right_... 以及 Task1, Task2 等命名。
            
            expected_file_name = f"{folder_name}_0.mcap"
            source_file_path = os.path.join(folder_path, expected_file_name)

            # 4. 检查预期的 .mcap 文件是否存在
            if os.path.exists(source_file_path):
                target_file_path = os.path.join(target_dir, expected_file_name)
                
                try:
                    # 移动文件
                    shutil.move(source_file_path, target_file_path)
                    print(f"[成功] 发现并移动: {expected_file_name}")
                    count += 1
                    
                    # (可选) 移动完文件后，原来的空文件夹是否要删除？
                    # 如果你想删除空文件夹，可以取消下面这行的注释：
                    # os.rmdir(folder_path) 
                    
                except Exception as e:
                    print(f"[错误] 移动 {expected_file_name} 失败: {e}")
            else:
                # 文件夹存在，但里面没有对应命名的 .mcap 文件
                # 这种通常是系统文件夹或非数据文件夹，直接跳过即可
                # print(f"[跳过] 文件夹 {folder_name} 中未找到 {expected_file_name}")
                pass

    print(f"\n操作完成！共成功移动了 {count} 个 MCAP 文件。")
    print(f"文件已保存至: {target_dir}")

if __name__ == "__main__":
    move_mcap_files()