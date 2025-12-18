########检查DP加载zarr（给定zarr具体地址）数据时，可以识别到的内容。
# 虽然不是训练必须，但当你录了新数据，想快速看看 image 和 image_second 对不对齐，或者数据能不能读出来时，这个脚本是你的救命稻草。

import inspect
import sys
import os

# 尝试导入 ZarrDataset
try:
    from diffusion_policy.dataset.zarr_dataset import ZarrDataset
except ImportError:
    print("❌ 无法导入 ZarrDataset，请检查环境路径")
    sys.exit(1)

# 1. 检查搬运工的“说明书” (查看 __init__ 支持什么参数)
print("="*40)
print("🕵️  ZarrDataset 参数签名检查")
print("="*40)
sig = inspect.signature(ZarrDataset.__init__)
print(f"支持的参数: {sig}")

# 2. 尝试实际加载一次数据
print("\n" + "="*40)
print("🧪 实际数据加载测试")
print("="*40)

zarr_path = '/home/eren/DiffusionPolicy/zarr_data/my_robot_dataC_final.zarr'

if not os.path.exists(zarr_path):
    print(f"❌ 文件不存在: {zarr_path}")
    sys.exit(1)

try:
    # 模拟配置文件中的初始化方式 (不带 shape_meta)
    ds = ZarrDataset(
        dataset_path=zarr_path,
        horizon=16,
        pad_before=1,
        pad_after=1,
        n_obs_steps=2
    )
    print("✅ ZarrDataset 初始化成功！")
    
    # 获取第一个样本，看看里面到底有什么
    sample = ds[0]
    obs_keys = list(sample['obs'].keys())
    print(f"\n📦 读取到的 Obs Keys: {obs_keys}")
    
    if 'image_second' in obs_keys:
        print("\n🎉 成功！搬运工读到了 'image_second'！")
        print("如果是这种情况，那问题可能出在 hydra 配置文件没生效。")
    else:
        print("\n😱 失败！搬运工弄丢了 'image_second'！")
        print("💡 推测：搬运工可能有一个默认的过滤列表，我们需要找到参数来覆盖它。")

except Exception as e:
    print(f"\n❌ 初始化或读取出错: {e}")
    # 如果报错，打印出具体的错误
    import traceback
    traceback.print_exc()