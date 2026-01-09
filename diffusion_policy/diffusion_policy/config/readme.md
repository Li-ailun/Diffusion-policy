1,config/task目录下放置了我们需要的任务配置


2,config下的各种yaml：
         这里存放的是 算法架构 (Algorithms) 的配置。虽然大部分你现在没用，但它们定义了“大脑的结构”。

（1）train_diffusion_unet_hybrid_workspace.yaml （目前用的这个算法结构）(这是你的核心架构：Diffusion + UNet + 混合输入)
（2）train_diffusion_unet_lowdim_workspace.yaml (如果你以后想测试不带图像的训练)
（3）train_diffusion_unet_image_workspace.yaml (如果你以后想测试纯图像、没有关节数据的训练)
（4）train_diffusion_transformer_... (基于 Transformer 的架构。研究 Transformer 版的 Diffusion Policy)


（5）其他的
train_bet_... (BET 算法，另一种早期的行为克隆)
train_ibc_... (IBC 算法)
train_robomimic_... (Robomimic 原生算法，你不需要)


训练指令HF_ENDPOINT=https://hf-mirror.com python train.py   --config-name=train_diffusion_unet_hybrid_workspace   task=taskA_single_camera_RGBD   dataloader.num_workers=4   val_dataloader.num_workers=0 中
         --config-name=train_diffusion_unet_hybrid_workspace 就是决定使用该目录中的哪些网络结构，但需要先进行修改才能使用，例如我没有仿真平台，需要删去仿真平台的依赖等。