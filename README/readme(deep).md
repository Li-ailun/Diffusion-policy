注意：
1,这个dp对深度信息的处理仅是把深度图当成2d图片来处理，其他的有把深度图转换成3d点云然后再给出末端相对于基座的坐标从而知道末端在点云中的坐标。
2,task.yaml中新增定义：两个深度数据，复制成三份变成3,96,96的通道，这样可以等价两个相机画面从而进入第一层卷积
3,zarr_dataset中新增限制（对巨大的深度信息进行归一化且截取有效范围内的深度信息）：MAX_DEPTH_MM = 1000.0 （只处理1m以内的）
                    但是有个问题：记录的深度数据一定这么准确吗？会不会计算出的距离目标距离就是2m呢？
                                   对于这个问题，该dp只要截取范围符合条件则影响不大，因为只是2d，要大都大，但另一个不可以，因为转换成3d点云后坐标会很浮夸。
                                   
4.2.5D 数据 (Depth Map 深度图)：
       它不再是“真3D数据”（Point Cloud/Voxel），而是变成了“2.5D 图像特征”。
             但是，对于 Diffusion Policy 这种以 ResNet 为视觉核心的算法来说，这恰恰是最高效的处理方式。      
        Diffusion Policy 本质上是一个**“视觉-动作 关联机”**，而不是一个“三维重建机”。

5.train_diffusion_unet_hybrid_workspace.yaml里：
        DiffusionUnetHybridImagePolicy 这个 Python 类会自动读取 shape_meta。
它会遍历 obs 下的所有键。如果发现有 type: rgb 的键（无论它叫 image 还是 depth），它都会自动为这个键实例化一个 ResNet 视觉编码器。
这就是为什么我们之前要把 Depth 伪装成 3 通道 RGB 的原因 —— 因为这个通用的 Policy 看到 rgb 类型就会用 ResNet 去处理，它根本不知道那是深度图。
             
  小结（该DP只处理rgb和动作）：
🅰️ type: rgb (高维视觉数据)                                                     🅱️ type: low_dim (低维状态数据)
代表什么：图片、画面、像素矩阵。                                                    代表什么：机器人的物理状态、关节角度、坐标数值。
形状特征：通常是 [C, H, W] (如 [3, 96, 96])。                                     形状特征：通常是 [N] (如 [8], [14], [20])。

处理路线：                                                                       处理路线：
数据会被送入 Visual Encoder (视觉骨干网络)，通常是 ResNet-18 或 ResNet-34。           不经过 ResNet（没必要用卷积处理一串数字）。
经过卷积层层压缩，变成一个特征向量（Feature Vector）。                                 数据会被直接 拼接 (Concatenate) 起来，或者经过简单的 MLP (全连接层) 进行投影。                             
                                                                                最终与视觉特征拼接在一起，喂给 Diffusion UNet。

包含对象：                                                                        包含对象：
RGB 彩色图                                                                         agent_pos (关节角度 + 夹爪)
Depth 深度图（通过伪装成 3 通道）                                                      ee_pose (末端位姿 XYZ + 四元数)
Segmentation Mask 分割掩码（如果是 3 通道伪彩）                                        gripper_width (夹爪宽度)
Eye-in-hand (手眼) 和 Third-person (第三人称) 视角的图像                                joint_velocity (关节速度)

