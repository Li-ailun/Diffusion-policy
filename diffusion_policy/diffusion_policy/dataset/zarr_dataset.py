# (你写的，你的核心)

#############double camera or single camera
######其中副相机的数据名称必须固定为：image_second
######加入第三个相机时还要继续定义新的名称例如：image_third

## 因为数据长度不对齐、库版本冲突等所以创建了zarr_dataset.py
## 2025-12-15 Modified for Dual Camera Support (image + image_second)




from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
import torch
import numpy as np
import zarr
import os
import torchvision.transforms as T

# ===========================================================
# 模式 A: 硬盘版 Buffer (适合大数据，省内存)
# ===========================================================
class DiskReplayBuffer:
    def __init__(self, zarr_path):
        print(f"💿 [Disk Mode] Opening Zarr: {zarr_path}")
        self.root = zarr.open(os.path.expanduser(zarr_path), mode='r')
        self._data = self.root 
        
        self._episode_ends = self.root['meta/episode_ends'][:]
        
        # 虚拟修剪 (Virtual Trimming)
        # 获取所有可能的长度，取最小值以保证安全
        lengths = []
        if 'data/action' in self.root: lengths.append(self.root['data/action'].shape[0])
        if 'data/obs/image' in self.root: lengths.append(self.root['data/obs/image'].shape[0])
        if 'data/obs/image_second' in self.root: lengths.append(self.root['data/obs/image_second'].shape[0])
        # 🔥 新增: 检查深度图长度
        if 'data/obs/depth' in self.root: lengths.append(self.root['data/obs/depth'].shape[0])
        if 'data/obs/depth_second' in self.root: lengths.append(self.root['data/obs/depth_second'].shape[0])
        
        safe_limit = min(lengths) if lengths else 0
        
        if self._episode_ends[-1] > safe_limit:
            print(f"✂️ [Disk Mode] Virtual Trimming: {self._episode_ends[-1]} -> {safe_limit}")
            self._episode_ends[-1] = safe_limit

    @property
    def n_episodes(self): return self._episode_ends.shape[0]
    @property
    def episode_ends(self): return self._episode_ends
    def __getitem__(self, key): return self.root[key]
    def __contains__(self, key): return key in self.root
    def keys(self): return self.root.keys()

# ===========================================================
# 模式 B: 内存版 Buffer (速度快，带物理安全气囊)
# ===========================================================
class MemoryReplayBuffer:
    def __init__(self, zarr_path):
        print(f"🧠 [RAM Mode] Loading Zarr to Memory: {zarr_path}")
        root = zarr.open(os.path.expanduser(zarr_path), mode='r')
        
        self._data = {}
        def visitor(name, obj):
            if isinstance(obj, zarr.Array):
                self._data[name] = obj[:] 
        root.visititems(visitor)
        
        self._episode_ends = self._data['meta/episode_ends'][:]
        
        # 物理修剪
        lengths = []
        if 'data/action' in self._data: lengths.append(self._data['data/action'].shape[0])
        if 'data/obs/image' in self._data: lengths.append(self._data['data/obs/image'].shape[0])
        if 'data/obs/image_second' in self._data: lengths.append(self._data['data/obs/image_second'].shape[0])
        # 🔥 新增: 检查深度图长度
        if 'data/obs/depth' in self._data: lengths.append(self._data['data/obs/depth'].shape[0])
        if 'data/obs/depth_second' in self._data: lengths.append(self._data['data/obs/depth_second'].shape[0])
        
        safe_limit = min(lengths) if lengths else 0
        
        if self._episode_ends[-1] > safe_limit:
            print(f"✂️ [RAM Mode] Physical Trimming: {self._episode_ends[-1]} -> {safe_limit}")
            self._episode_ends[-1] = safe_limit
            for k, v in self._data.items():
                if v.shape[0] > safe_limit and k != 'meta/episode_ends':
                    self._data[k] = v[:safe_limit]

        # 安全气囊
        print("🛡️ Adding Safety Padding...")
        pad_len = 16
        for k, v in self._data.items():
            if k != 'meta/episode_ends' and isinstance(v, np.ndarray):
                last_frame = v[-1:]
                padding = np.repeat(last_frame, pad_len, axis=0)
                self._data[k] = np.concatenate([v, padding], axis=0)

    @property
    def n_episodes(self): return self._episode_ends.shape[0]
    @property
    def episode_ends(self): return self._episode_ends
    def __getitem__(self, key): return self._data[key]
    def __contains__(self, key): return key in self._data
    def keys(self): return self._data.keys()

# ===========================================================
# 主数据集类 
# ===========================================================
class ZarrDataset(BaseImageDataset):
    def __init__(self,
            dataset_path,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=1,
            use_img=True,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            load_to_ram=True 
            ):
        
        super().__init__()
        
        self.load_to_ram = load_to_ram
        if self.load_to_ram:
            self.replay_buffer = MemoryReplayBuffer(zarr_path=dataset_path)
        else:
            self.replay_buffer = DiskReplayBuffer(zarr_path=dataset_path)
            
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.resize = T.Resize((96, 96), antialias=True)
        
        # 构建索引
        self.indices = []
        last_end = 0
        for end in self.replay_buffer.episode_ends:
            for i in range(last_end, end):
                self.indices.append(i)
            last_end = end
            
        if val_ratio > 0:
            val_size = int(len(self.indices) * val_ratio)
            self.val_indices = self.indices[:val_size]
            self.train_indices = self.indices[val_size:]
            self.is_train = True
        else:
            self.val_indices = []
            self.train_indices = self.indices
            self.is_train = True

    def get_validation_dataset(self):
        val_set = ZarrDataset.__new__(ZarrDataset)
        val_set.replay_buffer = self.replay_buffer
        val_set.horizon = self.horizon
        val_set.n_obs_steps = self.n_obs_steps
        val_set.resize = self.resize
        val_set.train_indices = self.train_indices
        val_set.val_indices = self.val_indices
        val_set.is_train = False
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        print("📊 Computing normalization stats...")
        limit = self.replay_buffer.episode_ends[-1]
        data = { 'action': self.replay_buffer['data/action'][:limit] }
        if 'data/obs/agent_pos' in self.replay_buffer:
            data['agent_pos'] = self.replay_buffer['data/obs/agent_pos'][:limit]
        
        # 不需要归一化图像数据 (image, depth)，只归一化低维数据
            
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self):
        return len(self.train_indices) if self.is_train else len(self.val_indices)

    def process_image(self, img_numpy):
        """RGB图像处理: / 255.0"""
        img = torch.from_numpy(img_numpy).float() / 255.0
        # (K, H, W, C) -> (K, C, H, W)
        img = torch.einsum('k h w c -> k c h w', img)
        img = self.resize(img)
        return img

    def process_depth(self, depth_numpy):
        """🔥 新增: 深度图处理: 归一化 uint16 -> [0, 1]"""
        # 注意：这里假设最大深度是 1000mm (1米)
        MAX_DEPTH_MM = 1000.0 
        
        depth = torch.from_numpy(depth_numpy).float()
        depth = depth / MAX_DEPTH_MM
        
        # 简单截断，防止超过 1米 的值变成 > 1.0 
        depth = torch.clamp(depth, 0.0, 1.0)
        
        # (K, H, W, C) -> (K, C, H, W)
        depth = torch.einsum('k h w c -> k c h w', depth)
        
        # 使用 Nearest 插值
        resize_nearest = T.Resize((96, 96), interpolation=T.InterpolationMode.NEAREST, antialias=True)
        depth = resize_nearest(depth)
        
        # 🔥🔥🔥🔥🔥 核心补丁 🔥🔥🔥🔥🔥
        # 必须把 1 通道复制成 3 通道，否则 ResNet 会报错！
        # [K, 1, 96, 96] -> [K, 3, 96, 96]
        depth = depth.repeat(1, 3, 1, 1)
        
        return depth

    def __getitem__(self, idx):
        if self.is_train:
            global_idx = self.train_indices[idx]
        else:
            global_idx = self.val_indices[idx]
            
        ep_idx = np.searchsorted(self.replay_buffer.episode_ends, global_idx, side='right')
        ep_end = self.replay_buffer.episode_ends[ep_idx]
        
        target_end = global_idx + self.horizon
        actual_end = min(target_end, ep_end)
        
        sample = {}
        # 🔥 修改: 显式声明需要读取的 Key，加入 depth
        keys = [
            'data/obs/image', 
            'data/obs/agent_pos', 
            'data/action', 
            'data/obs/image_second',
            'data/obs/depth',        # <--- 新增
            'data/obs/depth_second'  # <--- 新增
        ]
        
        for key in keys:
            if key not in self.replay_buffer:
                continue
                
            data_slice = self.replay_buffer[key][global_idx : actual_end]
            
            current_len = data_slice.shape[0]
            if current_len < self.horizon:
                pad_len = self.horizon - current_len
                last_frame = data_slice[-1:]
                padding = np.repeat(last_frame, pad_len, axis=0)
                data_slice = np.concatenate([data_slice, padding], axis=0)
            
            sample[key] = data_slice

        # 构建输出字典
        data = {
            'obs': {
                'image': sample['data/obs/image'], 
                'agent_pos': sample['data/obs/agent_pos'], 
            },
            'action': sample['data/action'] 
        }
        
        # 如果读到了可选数据，加入 data['obs']
        if 'data/obs/image_second' in sample:
            data['obs']['image_second'] = sample['data/obs/image_second']
        
        # 🔥 新增: 将深度图加入 data['obs']
        if 'data/obs/depth' in sample:
            data['obs']['depth'] = sample['data/obs/depth']
            
        if 'data/obs/depth_second' in sample:
            data['obs']['depth_second'] = sample['data/obs/depth_second']

        # --- 图像预处理 ---
        # 1. 处理主 RGB
        data['obs']['image'] = self.process_image(data['obs']['image'])
        
        # 2. 处理副 RGB
        if 'image_second' in data['obs']:
            data['obs']['image_second'] = self.process_image(data['obs']['image_second'])
            
        # 3. 🔥 处理主深度图
        if 'depth' in data['obs']:
            data['obs']['depth'] = self.process_depth(data['obs']['depth'])

        # 4. 🔥 处理副深度图
        if 'depth_second' in data['obs']:
            data['obs']['depth_second'] = self.process_depth(data['obs']['depth_second'])
        
        # 截取前 n_obs_steps 帧 (对于 obs 部分)
        for key in data['obs']:
            data['obs'][key] = data['obs'][key][:self.n_obs_steps]
            
        return data







# from diffusion_policy.dataset.base_dataset import BaseImageDataset
# from diffusion_policy.model.common.normalizer import LinearNormalizer
# import torch
# import numpy as np
# import zarr
# import os
# import torchvision.transforms as T

# # ===========================================================
# # 模式 A: 硬盘版 Buffer (适合大数据，省内存)
# # ===========================================================
# class DiskReplayBuffer:
#     def __init__(self, zarr_path):
#         print(f"💿 [Disk Mode] Opening Zarr: {zarr_path}")
#         self.root = zarr.open(os.path.expanduser(zarr_path), mode='r')
#         self._data = self.root 
        
#         self._episode_ends = self.root['meta/episode_ends'][:]
        
#         # 虚拟修剪 (Virtual Trimming)
#         len_action = self.root['data/action'].shape[0]
#         len_img = self.root['data/obs/image'].shape[0]
        
#         # 🔥 修改 1: 检查 image_second 长度 (如果存在)
#         safe_limit = min(len_action, len_img)
#         if 'data/obs/image_second' in self.root:
#             len_img_sec = self.root['data/obs/image_second'].shape[0]
#             safe_limit = min(safe_limit, len_img_sec)
        
#         if self._episode_ends[-1] > safe_limit:
#             print(f"✂️ [Disk Mode] Virtual Trimming: {self._episode_ends[-1]} -> {safe_limit}")
#             self._episode_ends[-1] = safe_limit

#     @property
#     def n_episodes(self): return self._episode_ends.shape[0]
#     @property
#     def episode_ends(self): return self._episode_ends
#     def __getitem__(self, key): return self.root[key]
#     def __contains__(self, key): return key in self.root
#     def keys(self): return self.root.keys()

# # ===========================================================
# # 模式 B: 内存版 Buffer (速度快，带物理安全气囊)
# # ===========================================================
# class MemoryReplayBuffer:
#     def __init__(self, zarr_path):
#         print(f"🧠 [RAM Mode] Loading Zarr to Memory: {zarr_path}")
#         root = zarr.open(os.path.expanduser(zarr_path), mode='r')
        
#         self._data = {}
#         def visitor(name, obj):
#             if isinstance(obj, zarr.Array):
#                 self._data[name] = obj[:] 
#         root.visititems(visitor)
        
#         self._episode_ends = self._data['meta/episode_ends'][:]
        
#         # 物理修剪
#         len_action = self._data['data/action'].shape[0]
#         len_img = self._data['data/obs/image'].shape[0]
        
#         # 🔥 修改 1: 检查 image_second 长度
#         safe_limit = min(len_action, len_img)
#         if 'data/obs/image_second' in self._data:
#             len_img_sec = self._data['data/obs/image_second'].shape[0]
#             safe_limit = min(safe_limit, len_img_sec)
        
#         if self._episode_ends[-1] > safe_limit:
#             print(f"✂️ [RAM Mode] Physical Trimming: {self._episode_ends[-1]} -> {safe_limit}")
#             self._episode_ends[-1] = safe_limit
#             for k, v in self._data.items():
#                 if v.shape[0] > safe_limit and k != 'meta/episode_ends':
#                     self._data[k] = v[:safe_limit]

#         # 安全气囊
#         print("🛡️ Adding Safety Padding...")
#         pad_len = 16
#         for k, v in self._data.items():
#             if k != 'meta/episode_ends' and isinstance(v, np.ndarray):
#                 last_frame = v[-1:]
#                 padding = np.repeat(last_frame, pad_len, axis=0)
#                 self._data[k] = np.concatenate([v, padding], axis=0)

#     @property
#     def n_episodes(self): return self._episode_ends.shape[0]
#     @property
#     def episode_ends(self): return self._episode_ends
#     def __getitem__(self, key): return self._data[key]
#     def __contains__(self, key): return key in self._data
#     def keys(self): return self._data.keys()

# # ===========================================================
# # 主数据集类 
# # ===========================================================
# class ZarrDataset(BaseImageDataset):
#     def __init__(self,
#             dataset_path,
#             horizon=1,
#             pad_before=0,
#             pad_after=0,
#             n_obs_steps=1,
#             use_img=True,
#             seed=42,
#             val_ratio=0.0,
#             max_train_episodes=None,
#             load_to_ram=True 
#             ):
        
#         super().__init__()
        
#         self.load_to_ram = load_to_ram
#         if self.load_to_ram:
#             self.replay_buffer = MemoryReplayBuffer(zarr_path=dataset_path)
#         else:
#             self.replay_buffer = DiskReplayBuffer(zarr_path=dataset_path)
            
#         self.horizon = horizon
#         self.n_obs_steps = n_obs_steps
#         self.resize = T.Resize((96, 96), antialias=True)
        
#         # 构建索引
#         self.indices = []
#         last_end = 0
#         for end in self.replay_buffer.episode_ends:
#             for i in range(last_end, end):
#                 self.indices.append(i)
#             last_end = end
            
#         if val_ratio > 0:
#             val_size = int(len(self.indices) * val_ratio)
#             self.val_indices = self.indices[:val_size]
#             self.train_indices = self.indices[val_size:]
#             self.is_train = True
#         else:
#             self.val_indices = []
#             self.train_indices = self.indices
#             self.is_train = True

#     def get_validation_dataset(self):
#         val_set = ZarrDataset.__new__(ZarrDataset)
#         val_set.replay_buffer = self.replay_buffer
#         val_set.horizon = self.horizon
#         val_set.n_obs_steps = self.n_obs_steps
#         val_set.resize = self.resize
#         val_set.train_indices = self.train_indices
#         val_set.val_indices = self.val_indices
#         val_set.is_train = False
#         return val_set

#     def get_normalizer(self, mode='limits', **kwargs):
#         print("📊 Computing normalization stats...")
#         limit = self.replay_buffer.episode_ends[-1]
#         data = { 'action': self.replay_buffer['data/action'][:limit] }
#         if 'data/obs/agent_pos' in self.replay_buffer:
#             data['agent_pos'] = self.replay_buffer['data/obs/agent_pos'][:limit]
        
#         # 🔥 这里不需要归一化 image_second，只归一化低维数据
            
#         normalizer = LinearNormalizer()
#         normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
#         return normalizer

#     def __len__(self):
#         return len(self.train_indices) if self.is_train else len(self.val_indices)

#     def process_image(self, img_numpy):
#         """辅助函数: 统一处理图像 (Tensor转换 + 维度调整 + Resize)"""
#         img = torch.from_numpy(img_numpy).float() / 255.0
#         # (K, H, W, C) -> (K, C, H, W)
#         img = torch.einsum('k h w c -> k c h w', img)
#         img = self.resize(img)
#         return img

#     def __getitem__(self, idx):
#         if self.is_train:
#             global_idx = self.train_indices[idx]
#         else:
#             global_idx = self.val_indices[idx]
            
#         ep_idx = np.searchsorted(self.replay_buffer.episode_ends, global_idx, side='right')
#         ep_end = self.replay_buffer.episode_ends[ep_idx]
        
#         target_end = global_idx + self.horizon
#         actual_end = min(target_end, ep_end)
        
#         sample = {}
#         # 🔥 修改 2: 显式声明需要读取的 Key，包含 image_second
#         keys = ['data/obs/image', 'data/obs/agent_pos', 'data/action', 'data/obs/image_second']
        
#         for key in keys:
#             if key not in self.replay_buffer:
#                 continue
                
#             data_slice = self.replay_buffer[key][global_idx : actual_end]
            
#             current_len = data_slice.shape[0]
#             if current_len < self.horizon:
#                 pad_len = self.horizon - current_len
#                 last_frame = data_slice[-1:]
#                 padding = np.repeat(last_frame, pad_len, axis=0)
#                 data_slice = np.concatenate([data_slice, padding], axis=0)
            
#             sample[key] = data_slice

#         data = {
#             'obs': {
#                 'image': sample['data/obs/image'], 
#                 'agent_pos': sample['data/obs/agent_pos'], 
#             },
#             'action': sample['data/action'] 
#         }
        
#         # 🔥 修改 3: 如果读到了 image_second，把它加进 data['obs']
#         if 'data/obs/image_second' in sample:
#             data['obs']['image_second'] = sample['data/obs/image_second']

#         # --- 图像预处理 ---
#         # 1. 处理主图像
#         data['obs']['image'] = self.process_image(data['obs']['image'])
        
#         # 2. 🔥 处理副图像 (如果存在)
#         if 'image_second' in data['obs']:
#             data['obs']['image_second'] = self.process_image(data['obs']['image_second'])
        
#         # 截取前 n_obs_steps 帧 (对于 obs 部分)
#         for key in data['obs']:
#             data['obs'][key] = data['obs'][key][:self.n_obs_steps]
            
#         return data

#############single camera

# ##因为数据长度不对齐、库版本冲突等所以创建了zarr_dataset.py，如果zarr数据变成了“标准品”，你就不需要用我写的那个 ZarrDataset，也不用改任何底层代码，直接用官方配置就能跑。

# #把zarr前后都删掉两帧保证帧数一定对齐



# from diffusion_policy.dataset.base_dataset import BaseImageDataset
# from diffusion_policy.model.common.normalizer import LinearNormalizer
# import torch
# import numpy as np
# import zarr
# import os
# import torchvision.transforms as T

# # ===========================================================
# # 模式 A: 硬盘版 Buffer (适合大数据，省内存)
# # ===========================================================
# class DiskReplayBuffer:
#     def __init__(self, zarr_path):
#         print(f"💿 [Disk Mode] Opening Zarr: {zarr_path}")
#         # mode='r' 只读模式，不加载数据到内存
#         self.root = zarr.open(os.path.expanduser(zarr_path), mode='r')
#         self._data = self.root # 兼容接口
        
#         # 1. 只读入 episode_ends
#         self._episode_ends = self.root['meta/episode_ends'][:]
        
#         # 2. 虚拟修剪 (Virtual Trimming)
#         # 确保不会读到数组越界的地方
#         len_action = self.root['data/action'].shape[0]
#         len_img = self.root['data/obs/image'].shape[0]
#         safe_limit = min(len_action, len_img)
        
#         if self._episode_ends[-1] > safe_limit:
#             print(f"✂️ [Disk Mode] Virtual Trimming: {self._episode_ends[-1]} -> {safe_limit}")
#             self._episode_ends[-1] = safe_limit

#     @property
#     def n_episodes(self):
#         return self._episode_ends.shape[0]
    
#     @property
#     def episode_ends(self):
#         return self._episode_ends

#     def __getitem__(self, key):
#         # 返回 Zarr 数组对象
#         return self.root[key]
    
#     def __contains__(self, key):
#         return key in self.root
    
#     def keys(self):
#         return self.root.keys()

# # ===========================================================
# # 模式 B: 内存版 Buffer (速度快，带物理安全气囊)
# # ===========================================================
# class MemoryReplayBuffer:
#     def __init__(self, zarr_path):
#         print(f"🧠 [RAM Mode] Loading Zarr to Memory: {zarr_path}")
#         root = zarr.open(os.path.expanduser(zarr_path), mode='r')
        
#         self._data = {}
#         def visitor(name, obj):
#             if isinstance(obj, zarr.Array):
#                 self._data[name] = obj[:] # 全部读入内存 numpy array
#         root.visititems(visitor)
        
#         self._episode_ends = self._data['meta/episode_ends'][:]
        
#         # 1. 物理修剪
#         len_action = self._data['data/action'].shape[0]
#         len_img = self._data['data/obs/image'].shape[0]
#         safe_limit = min(len_action, len_img)
        
#         if self._episode_ends[-1] > safe_limit:
#             print(f"✂️ [RAM Mode] Physical Trimming: {self._episode_ends[-1]} -> {safe_limit}")
#             self._episode_ends[-1] = safe_limit
#             for k, v in self._data.items():
#                 if v.shape[0] > safe_limit and k != 'meta/episode_ends':
#                     self._data[k] = v[:safe_limit]

#         # 2. 安全气囊 (Safety Padding)
#         # 在末尾增加冗余数据，双重保险防止越界
#         print("🛡️ Adding Safety Padding...")
#         pad_len = 16
#         for k, v in self._data.items():
#             if k != 'meta/episode_ends' and isinstance(v, np.ndarray):
#                 last_frame = v[-1:]
#                 padding = np.repeat(last_frame, pad_len, axis=0)
#                 self._data[k] = np.concatenate([v, padding], axis=0)

#     @property
#     def n_episodes(self):
#         return self._episode_ends.shape[0]
    
#     @property
#     def episode_ends(self):
#         return self._episode_ends

#     def __getitem__(self, key):
#         return self._data[key]
    
#     def __contains__(self, key):
#         return key in self._data
    
#     def keys(self):
#         return self._data.keys()

# # ===========================================================
# # 主数据集类 (集成手动采样逻辑)
# # ===========================================================
# class ZarrDataset(BaseImageDataset):
#     def __init__(self,
#             dataset_path,
#             horizon=1,
#             pad_before=0,
#             pad_after=0,
#             n_obs_steps=1,
#             use_img=True,
#             seed=42,
#             val_ratio=0.0,
#             max_train_episodes=None,
#             load_to_ram=True # <--- 开关
#             ):
        
#         super().__init__()
        
#         self.load_to_ram = load_to_ram
        
#         # 🔥 1. 选择 Buffer 模式 🔥
#         if self.load_to_ram:
#             self.replay_buffer = MemoryReplayBuffer(zarr_path=dataset_path)
#         else:
#             self.replay_buffer = DiskReplayBuffer(zarr_path=dataset_path)
            
#         self.horizon = horizon
#         self.n_obs_steps = n_obs_steps
#         self.resize = T.Resize((96, 96), antialias=True)
        
#         # 🔥 2. 手动构建索引 (完全替代 Sampler) 🔥
#         self.indices = []
#         last_end = 0
#         for end in self.replay_buffer.episode_ends:
#             # 允许采样直到 Episode 结束
#             for i in range(last_end, end):
#                 self.indices.append(i)
#             last_end = end
            
#         # 3. 划分训练/验证集
#         if val_ratio > 0:
#             val_size = int(len(self.indices) * val_ratio)
#             self.val_indices = self.indices[:val_size]
#             self.train_indices = self.indices[val_size:]
#             self.is_train = True
#         else:
#             self.val_indices = []
#             self.train_indices = self.indices
#             self.is_train = True

#     def get_validation_dataset(self):
#         val_set = ZarrDataset.__new__(ZarrDataset)
#         val_set.replay_buffer = self.replay_buffer
#         val_set.horizon = self.horizon
#         val_set.n_obs_steps = self.n_obs_steps
#         val_set.resize = self.resize
#         val_set.train_indices = self.train_indices
#         val_set.val_indices = self.val_indices
#         val_set.is_train = False
#         return val_set

#     def get_normalizer(self, mode='limits', **kwargs):
#         print("📊 Computing normalization stats...")
#         limit = self.replay_buffer.episode_ends[-1]
        
#         # 即使是 Disk 模式，也只读取 action 部分到内存计算，开销可控
#         data = {
#             'action': self.replay_buffer['data/action'][:limit]
#         }
#         if 'data/obs/agent_pos' in self.replay_buffer:
#             data['agent_pos'] = self.replay_buffer['data/obs/agent_pos'][:limit]
            
#         normalizer = LinearNormalizer()
#         normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
#         return normalizer

#     def __len__(self):
#         if self.is_train:
#             return len(self.train_indices)
#         else:
#             return len(self.val_indices)

#     def __getitem__(self, idx):
#         # 1. 获取全局索引
#         if self.is_train:
#             global_idx = self.train_indices[idx]
#         else:
#             global_idx = self.val_indices[idx]
            
#         # 2. 确定当前 Episode 边界 (防止跨越 Episode 读取)
#         ep_idx = np.searchsorted(self.replay_buffer.episode_ends, global_idx, side='right')
#         ep_end = self.replay_buffer.episode_ends[ep_idx]
        
#         # 3. 计算切片范围
#         target_end = global_idx + self.horizon
#         actual_end = min(target_end, ep_end)
        
#         # 4. 手动采样与补全
#         sample = {}
#         keys = ['data/obs/image', 'data/obs/agent_pos', 'data/action']
        
#         for key in keys:
#             if key not in self.replay_buffer:
#                 continue
                
#             # 读取数据 (Disk模式下这里才会触发IO)
#             data_slice = self.replay_buffer[key][global_idx : actual_end]
            
#             # Padding (如果长度不够，用最后一帧填充)
#             current_len = data_slice.shape[0]
#             if current_len < self.horizon:
#                 pad_len = self.horizon - current_len
#                 last_frame = data_slice[-1:]
#                 padding = np.repeat(last_frame, pad_len, axis=0)
#                 data_slice = np.concatenate([data_slice, padding], axis=0)
            
#             sample[key] = data_slice

#         # 5. 格式整理与图像预处理
#         data = {
#             'obs': {
#                 'image': sample['data/obs/image'], 
#                 'agent_pos': sample['data/obs/agent_pos'], 
#             },
#             'action': sample['data/action'] 
#         }
        
#         img = data['obs']['image'] 
#         img = torch.from_numpy(img).float() / 255.0
#         img = torch.einsum('k h w c -> k c h w', img)
        
#         # 强制 Resize 到 96x96
#         img = self.resize(img)
#         data['obs']['image'] = img
        
#         for key in data['obs']:
#             data['obs'][key] = data['obs'][key][:self.n_obs_steps]
            
#         return data
