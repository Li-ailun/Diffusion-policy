#它会遍历 /home/eren 目录下所有以 my_recording 开头的文件夹，找到里面的 .mcap 文件并移动到目标位置。
import os
import shutil

def move_mcap_files():
    # 1. 定义源目录和目标目录
    source_base_dir = "/home/eren"
    target_dir = "/home/eren/DiffusionPolicy/mcap/mcap_A_or_C"

    # 2. 如果目标目录不存在，自动创建
    if not os.path.exists(target_dir):
        print(f"目标目录不存在，正在创建: {target_dir}")
        os.makedirs(target_dir)

    # 3. 遍历源目录下的所有文件夹
    count = 0
    for folder_name in os.listdir(source_base_dir):
        folder_path = os.path.join(source_base_dir, folder_name)

        # 检查是否是文件夹，且名字以 "my_recording" 开头
        if os.path.isdir(folder_path) and folder_name.startswith("my_recording"):
            
            # 根据截图规律，文件名应该是 "文件夹名_0.mcap"
            # 例如: my_recording15 -> my_recording15_0.mcap
            file_name = f"{folder_name}_0.mcap"
            source_file_path = os.path.join(folder_path, file_name)

            # 4. 检查文件是否存在，存在则移动
            if os.path.exists(source_file_path):
                target_file_path = os.path.join(target_dir, file_name)
                
                try:
                    shutil.move(source_file_path, target_file_path)
                    print(f"[成功] 已移动: {file_name}")
                    count += 1
                except Exception as e:
                    print(f"[错误] 移动 {file_name} 失败: {e}")
            else:
                # 这是一个可选的提示，如果文件夹里没找到对应的文件
                print(f"[跳过] 在 {folder_name} 中未找到 {file_name}")
                pass

    print(f"\n操作完成，共移动了 {count} 个文件。")

if __name__ == "__main__":
    move_mcap_files()