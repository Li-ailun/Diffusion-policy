话题（官方文档和自己定义）：
  一，用于订阅和录制：
       末端：'/motion_control/pose_ee_arm_left (position:xyz ; oriented:xyzw)
       颈部：head/joint_states (joint_yaw ; joint_pitch)
       夹爪：/hdas/feedback_gripper_left (0-100)
  二，用于发布指令：
       末端：/motion_target/target_pose_arm_left (position:xyz ; oriented:xyzw)
       颈部：head/cmd_pos (两个角度)
       夹爪：/motion_target/target_position_gripper_left （0-100）

  三，数值范围调整：
           对于夹爪量程：0-100
               它的数值比手臂大 100 倍！导致dp认为夹爪很重要，而有忽略手臂的趋势，至于变化更小的颈部甚至会完全忽略不计。
                      后果：
                        训练时，Loss 函数会发现：“哇，夹爪这边误差好大（比如差 10.0），手臂那边误差很小（差 0.01）”。
                        于是模型会拼命优化夹爪，而完全忽略手臂的动作。最后你会得到一个“只会开关夹爪，手臂却乱飞”的机器人。

           解决办法：
               输入除以 100，输出乘以 100等把量程控制在和手臂数值范围内。来修改convert_mcap_to_officialzarr.py和ros_agent.py和inference_node.py


下载源码：git clone https://github.com/real-stanford/diffusion_policy.git  然后安装环境即可（较麻烦）

1,使用conda环境：
  conda activate robodiff
  


2,用法：
  （DiffusionPolicy为总文件夹，下级目录为功能包data_process等 和 项目diffusion_policy(gitclone从这里开始)）
  （关于DP训练的操作请在~/DiffusionPolicy/diffusion_policy目录下）
  （把mcap转换成zarr请在~/DiffusionPolicy/目录下）



3,小功能：
  1./home/eren/DiffusionPolicy/mcap                #存放录制的mcap文件
  2./home/eren/DiffusionPolicy/date_process        #把mcap转换成zarr并且播放
  3./home/eren/DiffusionPolicy/zarr_data           #存放zarr文件，task/my_robot_taskA/B/C。。。





4,执行DP训练（初版指令）：
  HF_ENDPOINT=https://hf-mirror.com python train.py --config-name=train_diffusion_unet_hybrid_workspace task=my_robot_taskA            #开始训练目标zarr



5,执行成功后（由于train.py的更改已经没有选项。直接离线训练）显示选项（若要选3,则先export WANDB_MODE=offline   #强制 WandB 在离线模式下运行，不尝试连接任何服务器，也不读任何配置文件。）：
  wandb: (1) Create a W&B account                        #创建一个新账号WandB，会弹出一个链接，让你去官网注册。注册后你需要获取一个 API Key 填回终端。。WandB 是一个云端工具，用来在网页上画出训练的 Loss 曲线、监控显存占用、保存模型日志等。
  wandb: (2) Use an existing W&B account                 #已经有账号了，选这个，它会让你输入你的 API Key（一串很长的字符），把这次训练的数据同步到你的云端个人主页上。
  wandb: (3) Don't visualize my results                  #不上传数据到云端WandB，本地依然会有日志文件，模型照样会训练，权重照样会保存。

    若要选3,则先export WANDB_MODE=offline或者disabled      #强制 WandB 在离线模式下运行，不尝试连接任何服务器，也不读任何配置文件。
    同时 touch ~/.netrc                                  #报错说找不到 /home/eren/.netrc，那我们就给它造一个空的，防止它崩溃。 ##在 /home/eren/下ctrl+c可以看到隐藏的空的.netrc
    同时在cd ~/DiffusionPolicy/diffusion_policy下的train.py增加了禁用WandB的代码（彻底禁用 WandB，把wandb.init所有跟 WandB 有关的操作都变成空气）





6,增加代码来训练自己的zarr文件（适配目前需要，必不可少）：
  1./home/eren/DiffusionPolicy/diffusion_policy/diffusion_policy/dataset/zarr_dataset.py
  2./home/eren/DiffusionPolicy/diffusion_policy/diffusion_policy/env_runner/dummy_runner.py
  3./home/eren/DiffusionPolicy/diffusion_policy/diffusion_policy/config/task/my_robot_taskA/B/C。。。.yaml
  4,/home/eren/DiffusionPolicy/ros_agent.py
  5,/home/eren/DiffusionPolicy/diffusion_policy/inference_node.py



7,修改了官方代码（必不可少）（具体改动跟官网代码对比）：
  1,/home/eren/DiffusionPolicy/diffusion_policy/diffusion_policy/model/common/normalizer.py #只是多了几行代码，这个补丁确保了在图像不需要归一化时，代码不会因为找不到统计参数而崩溃。
  2，/home/eren/DiffusionPolicy/robomimic/robomimic/models/base_nets.py  #只是多创建CropRandomizer 类去补全旧版本git库的robomumic缺失的功能，可以查询最新版本补上官方代码
  3,/home/eren/DiffusionPolicy/diffusion_policy/train.py  #只是多了几行代码，增加了屏蔽Wand的功能，不联网使用Wand分析DP训练
  4,/home/eren/DiffusionPolicy/diffusion_policy/diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml  #修改了官方底座配置，方便我的zarr训练和保存




8,执行指令理解：python train.py --config-name=train_diffusion_unet_hybrid_workspace task=my_robot_taskA 
       哪天哪时执行指令：在data/outputs下生成哪天哪时的文件夹
       指令中my_robot_taskA 决定了指令寻找config/task/下的my_robot_taskA.yaml文件，然后my_robot_taskA.yaml里定义了zarr文件的具体路径还有其他具体任务配置，开始按照具体任务配置训练该路径下的zarr数据。
                  所以：如果任务配置（输入输出格式没有改动）  没有改动，则可以一直用my_robot_taskA.yaml，有新的任务配置再创建新的my_robot_taskBCDE.yaml文件。把my_robot_taskABCDEF.yaml里的zarr路径改成想要训练的zarr文件路径即可训练。



9,输出(Diffusion Policy 使用 Hydra 管理输出，默认会将所有训练结果保存在项目根目录下的 data/outputs 文件夹中。)：
  具体路径：~/DiffusionPolicy/diffusion_policy/data/outputs/yyyy-mm-dd/hh-mm-ss/checkpoints/    ##yyyy-mm-dd：今天的日期（例如 2025-11-27）。  ##hh-mm-ss：你启动训练命令的那一刻的时间（例如 20-16-57）。
  模型格式：.ckpt（这是一个 PyTorch Lightning Checkpoint 文件）
                       checkpoints 文件夹里（只有成功跑完至少一个 Epoch 并触发保存条件（目前是epoch每训练五十次输出一个ckpt）的训练，才会生成 checkpoints 文件夹。其他无checkpoints 文件夹的可以删去省空间）：
                                    latest.ckpt：
                                            说明：这是最新保存的模型。无论效果好坏，它总是指向最近一次保存的状态。
                                            用途：如果你想从中断的地方继续训练 (Resume)，就用这个。   
                                    epoch=010-train_loss=0.052.ckpt (示例名字)：  
                                            说明：这是根据我们修改后的配置，train_loss 最低（效果最好） 的模型。
                                            用途：推理/实机部署时，请用这个文件！ 因为它是表现最好的版本。

                       模型包含：模型权重 (Model Weights)：神经网络的参数。
                                    EMA 权重 (EMA Weights)：指数移动平均后的权重（推理时一定要用这个，比原始权重更平滑、效果更好）。
                                    优化器状态 (Optimizer State)：AdamW 的状态（用于断点续训）。
                                    训练步数 (Epoch/Step)：当前训练到了哪里。
 
即在/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.11.27中表示2025.11.27日有训练痕迹
即在这天的21.25.00执行了一次训练指令/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.11.27/21.25.00_train_diffusion_unet_hybrid_my_robot_taskABCED
即在/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.11.27/21.26.32_train_diffusion_unet_hybrid_my_robot_taskA/checkpoints目录下训练时间较长，产生了至多五个（每五十个epoch输出一个ckpt文件）
（目前代码要求只保留五个最好的结果）ckpt模型文件
  
    小结：不管生没生成ckpt模型文件都会创建2025.11.27类的文件夹，
         最终的模型权重在2025.11.27/21.26.32_train_diffusion_unet_hybrid_my_robot_taskA/checkpoints类的文件夹里找loss最小的模型导入inference_node.py中


10,接下来：
  当你觉得训练差不多了（比如 Loss 降到了 0.01 左右，或者不再下降了），你可以按 Ctrl + C 停止训练。然后，找到那个 loss 最低的 .ckpt 文件的绝对路径，把它填入我们之前写的 推理脚本 (inference_node.py) 中： 
  inference_node.py代码中修改这里指向你训练好的文件如下：
  CHECKPOINT_PATH = '/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025-11-27/20-16-57/checkpoints/epoch=050-train_loss=0.012.ckpt'
       上述指令作用：
            连接“训练阶段”与“部署阶段”的桥梁。它告诉推理代码去哪里读取机器人已经训练好的“大脑”。
            这个 .ckpt 文件包含了你花费时间训练出来的所有神经网络参数（权重和偏置）。
            没有这个文件，推理代码（inference_node.py）里的神经网络就是一个空壳（初始化的随机参数），机器人只会乱动。
            加载了这个文件，神经网络就拥有了你训练时的记忆和技能。
        导入的示例文件：
            文件名里的 epoch=050 表示这是训练到第 50 轮时的状态。
            train_loss=0.012 表示当时的误差只有 0.012（非常低，说明学得很好）。
            这行代码指定了使用这个特定时刻的表现最好的模型，而不是刚开始训练时那个傻傻的模型。



11.如何直到训练差不多（无WandB图表的情况下）：
   1,在终端进度条的后面，观察loss=   
               Loss 卡在 0.1 下不去，说明模型没学会。  
               Loss 到了 0.01以下表明模型ckpt以及收敛甚至精通
               Loss 到了 0.00x 且不动了，说明已经训练好了。
   2,发现 Loss 已经很低（例如 0.002）并且连续 10 个 Epoch 都没有明显下降 时
   3,loss=0.001：警惕！这通常意味着模型开始记录图像的噪点而不是动作的规律了，实机效果反而会变差（出现高频抖动）。
            小结：loss=0.005（loss再低可能过拟合）- （0.01可能最规矩）- 0.02（loss高一点可能泛化性更好） 之间结束训练

loss=0.01左右可以开始判断是否可用（看Validation Loss：）：
      看日志里的 val_loss（验证集 Loss）：
         （1）Train Loss ≈ 0.01
                 Val Loss ≈ 0.015 ~ 0.02
                          解读（理想状态）：模型学会了规律，且对没见过的数据也能预测得很准。
         （2）Train Loss = 0.01 (甚至 0.005)
                 Val Loss = 0.1 (甚至更高)
                          解读（过拟合）：模型是在“死记硬背”训练集，图像无作用，适合固定动作。


小结1！！！！：一直训练保留三类：
          第一类：train loss和al loss 近似相等且为0.02以下的；
          第二类：train loss为0.01以下，val loss没有超过train loss 五倍以上（会过拟合）
          第三类：最新保留的模型
      实机运行这三类ckpt，观察哪个模型泛化性好，哪个动作记得好

小结2！！！！：Train Loss 继续下降（甚至接近 0），但 Val Loss 不再下降，甚至开始反弹上升的情况停止训练，其他情况均有训练的价值，价值不同而已。

小结3！！！！：
        Val Loss / Train Loss 。当这个倍数超过 3 倍甚至达到 4 倍时（小结2的详细描述），Sim2Real（上真机）的效果通常会很差。机器人会变得非常“脆”，稍微一点干扰就会导致动作变形。



12,本地防止内存爆炸的训练指令(若仍不可以，就把.yaml里的内存模式切换成硬盘模式，默认硬盘模式吧，内存模式笔记本永远跑不动)：
   <!-- 
   HF_ENDPOINT=https://hf-mirror.com python train.py \
  --config-name=train_diffusion_unet_hybrid_workspace \
  task=my_robot_taskB \
  dataloader.num_workers=8 \
  val_dataloader.num_workers=0 
   -->
多个相机时：数据翻倍，所以num_workers=2/4才可以正常持续运行。

13,zarr的生成要求：
   对mcap里的目标输入图像和动作话题需要明确，把这些话题提取成zarr，交给DP训练出模型权重，导入inference_node.py中，inference_node.py内输入的图像（话题和图像格式必须一样）和发出的指令信息（话题可以不一样，但是指令格式和信息必须一样）必须和输入完全一样。
   因为模型权重ckpt只认zarr里的输入，输出的指令也是zarr一样的输出。（保证让ckpt输入的信息和输出的信息都是之前训练的一样的东西）（ckpt（或泛指模型权重）只负责对输入的图像和指令按照自己学习的规律发布指令，没有识别是不是适配自己输入输出的功能）


14.断点续训：
Diffusion Policy 的训练框架支持 “断点续训” (Resume Training)。
只要你的训练文件夹里生成了 checkpoints/latest.ckpt 文件（通常跑完第一个 Epoch 就会生成），你就可以从那里无缝接关，连优化器状态（Optimizer State）和 Epoch 计数都会恢复。
      找到你刚才断掉的那个文件夹（按时间找最新的）
      复制这个文件夹的绝对路径。：
        在latest.ckpt上一级目录checkpoints的上一级目录处右键复制路径：/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.11.27/21.26.32_train_diffusion_unet_hybrid_my_robot_taskABCD
        使用 Resume 命令启动
                    告诉 Hydra “不要创建新文件夹，直接用旧的那个文件夹” (hydra.run.dir=...)。
                    告诉代码 “开启续训模式” (training.resume=True)。

                                       指令 ：
                                             HF_ENDPOINT=https://hf-mirror.com python train.py \
                                             --config-name=train_diffusion_unet_hybrid_workspace \
                                             task=my_robot_taskD \
                                             hydra.run.dir='/home/eren/DiffusionPolicy/diffusion_policy/data/outputs/2025.12.21/19.57.16_train_diffusion_unet_hybrid_my_robot_taskF' \
                                             training.resume=True \
                                             dataloader.num_workers=4 \
                                             val_dataloader.num_workers=0
                                                      
                                                    修改训练集（Training）训练速度：（dataloader.num_workers=0/8 ）(8 明显变快)
                                                    修改验证集（Validation）训练速度：（val_dataloader.num_workers=0/8）(8 明显变快但不要用，不必要)
                                                    但是val_dataloader.num_workers=0才行，不然8+8=16内存cpu容易爆
                                                             num_workers负责帮助gpu并行分担小任务，只要不会让cpu满，就可以帮助gpu分担任务加快运行速度。
                                                    上面两个指令可以直接在my_robot_taskABCDE.yaml中修改

                                                     注意：
                                                         hydra.run.dir 后面必须填具体的那个时间戳文件夹路径（latest.ckpt上一级目录）。
                                                         training.resume=True 会让代码自动去该文件夹下的 checkpoints 里找 latest.ckpt 并加载。
                                                         task=my_robot_taskA \  为该次训练任务的名称
                                                                   结果：从上次中断的Epoch333（例如） 开始，且Loss按照之前的数值开始/。
                                                                        但是还会再生成五个结果最好的ckpt文件，所以继续运行的时候可以把之前的多个ckpt文件删除。







15.代码理解和瘦身（DiffusionPolicy/diffusion_policy目录下的）：
  不可删除：

     DiffusionPolicy/diffusion_policy目录下的：
       1.train.py(根目录)作用：训练的启动入口。你每次敲命令都是调用的它。（HF_ENDPOINT=https://hf-mirror.com python train.py --config-name=train_diffusion_unet_hybrid_workspace task=my_robot_taskA 等指令的最初形式）
       2.data：存放ckpt权重模型

     DiffusionPolicy/diffusion_policy/diffusion_policy/ (核心包文件夹)
       1,workspace/ (核心): 这里面定义了训练的主循环（Train Loop）。比如 train_diffusion_unet_hybrid_workspace.py 就是指挥模型何时加载数据、何时计算 Loss、何时保存模型的大管家。
       2.policy/ (核心): 定义了算法的逻辑。比如 diffusion_unet_hybrid_image_policy.py 负责把图像编码、运行扩散过程去噪、生成动作。
       3.model/ (核心): 定义了神经网络的结构（UNet, ResNet, Visual Encoder 等）。
       4.dataset/ (核心): 数据加载器。一定要保留，尤其是我们刚写进去的 zarr_dataset.py 就在这里。
       5.common/ (核心): 通用工具。比如 sampler (采样器), normalizer (归一化), pytorch_util 等。
       6.config/ (核心): 所有的 .yaml 配置文件。Hydra 极其依赖这个文件夹结构。

       根目录下的乱七八糟的 .py 文件（除了 train.py 和你自己的脚本）都可以删。

diffusion_policy 文件夹内部的东西，尽量别动。 即使有些（如 env）你不用，留着它们也不会影响训练速度，还能防止误删依赖导致报错。




专注你的三个核心文件：
     diffusion_policy/config/task/my_robot_taskA.yaml (配置)
     diffusion_policy/dataset/zarr_dataset.py (数据加载)
     inference_node.py (实机运行)
只要这三个在，其他的都是浮云。




  可以删除：根目录下的乱七八糟的 .py 文件（除了 train.py 和自己的data_process,inference_node等脚本）都可以删。
       
      第一批：根目录下的“演示脚本” (可以直接删)（想下载回来那就把官网里的那几个代码复制到这里，不必再次整个gitclone下载）
             这些是官方为了演示 PushT 任务写的脚本，和你自己的训练无关。

                 1.demo_pusht.py
                 2.demo_real_robot.py
                 3.eval_real_robot.py (这是官方的实机评估脚本，你用不了，因为你没那个硬件环境)
                 4.eval.py
                 5.image_pusht_diffusion_policy_cnn.yaml
                 6.ray_exec.py 和  7.ray_train_multirun.py (如果你不用 Ray 进行多机分布式训练，这俩没用)

      第二批：无关的资源文件夹 (可以直接删)
                 1.media/: 这里面放的是 Readme 里的演示动图和视频，占空间且没用。
                 2.tests/: 这是官方的单元测试代码，对你训练模型没影响。

  建议保留：
       库内部的模块 (建议保留，删除需谨慎)

       虽然以下模块你可能没直接用到，但我强烈建议你保留它们。 为什么？因为 Python 的模块之间有复杂的引用关系（Import）。有时候你虽然没用 PushT，但某个核心文件可能在开头写了一句 import diffusion_policy.env.pusht...，如果你把文件删了，程序一启动就会报 ImportError。

                  1.diffusion_policy/env/: 这里面是仿真环境（PushT, BlockPush）。（建议保留，占不了多少空间，删了容易报错）
                  2.diffusion_policy/real_world/: 这里是官方的硬件驱动（RealSense, Spacemouse）。（建议保留，以此为参考写你自己的推理代码）
                  3.diffusion_policy/gym_util/: Gym 环境的辅助工具。（建议保留）




16.项目结构：
📂 DiffusionPolicy/diffusion_policy/
├── 📂 data/                  <-- 你的数据和训练输出
│   └── 📂 outputs/
├── 📂 diffusion_policy/      <-- 核心源码包 (建议完整保留内部结构)
│   ├── 📂 config/            <-- 配置文件
│   ├── 📂 dataset/           <-- 包含你的 zarr_dataset.py
│   ├── 📂 model/
│   ├── 📂 policy/
│   ├── 📂 workspace/
│   ├── 📂 common/
│   └── ... (其他自带文件夹建议留着)
├── 📄 train.py               <-- 启动入口
├── 📄 inference_node.py      <-- 我们写的推理脚本
├── 📄 data_process 和 ros_agent    <-- 我们写的脚本（目前data_process和ros_agent位于DiffusionPolicy下）
├── 📄 conda_environment.yaml <-- 环境配置备份
└── 📄 setup.py               <-- 安装脚本



17.录制多组mcap文件后：
     操作：
        convert_mcap_to_officialzarr.py负责遍历所有mcap文件把他们的数据一个个读取出来，然后首尾拼接成一个大的zarr文件（但是知道整个文件是由一个个小文件连接成的，不会认为是一整个连续长动作）
                 具体区分方法：虽然数据拼在了一起，但脚本会在 meta/episode_ends 数组里记录每一段数据的结束位置（例如：第100帧是第一段结束，第250帧是第二段结束...）。这样训练代码就知道这是 11 段独立的演示，而不是一段超长的连续动作。
                       
                       注意！！！：训练过程中不要在重新生成zarr，会造成训练中断且不可以继续训练（虽然mcap文件一模一样，zarr内容没变，但是文件内部顺序变了！！！！）
      不需改动：
         只要一个mcap文件可以跑通，多少组mcap都可以跑通，代码内容不需要发生任何更改。（数据大于16g的时候要使用硬盘训练或者默认永远用硬盘训练）
         training.num_epochs（在train_diffusion_unet_hybrid_workspace.yaml 这个底座配置中预先设置的值。）官方预设值很大，如果epoch=100时就已经收敛了（loss=0.00x）直接中断即可。如果无人看守，可以把training.num_epochs改小一些。
      需要改动：
         数据结构变了的话： 
                  图像类型：compressed/raw 需要随之调整：
                                    convert_mcap_to_officialzarr.py里把compressed改成raw选项
                                    inference_node.py里把compressed改成raw选项
                  数据维度：例如位姿7维变成6维，需要改变：
                                     my_robot_taskABCDE。。。.yaml里把维数更改（具体怎么改问ai）
                                     convert_mcap_to_officialzarr.py里把维数更改（具体怎么改问ai）
         为了训练变快：在HF_ENDPOINT=https://hf-mirror.com python train.py   --config-name=train_diffusion_unet_hybrid_workspace   task=my_robot_taskA   dataloader.num_workers=0   val_dataloader.num_workers=0 基础上
                            dataloader.num_workers=8/16           ##不是必须，但强烈建议	必须增加。不改训练也能跑，但效率极低，浪费 GPU 资源。增加到 8 或 16（取决于你的 CPU 核心数）。  
                            
                            
                           修改训练集（Training）训练速度：（dataloader.num_workers=0/8 ）(8 明显变快)
                                                    修改验证集（Validation）训练速度：（val_dataloader.num_workers=0/8）(8 明显变快)
                                                    上面两个指令可以直接在my_robot_taskABCDE.yaml中修改


18.python版本冲突：
     ros_agent负责机器人和ros进行通信。
     inference_node负责接收ros_agent发过来的机器人图像和位姿然后把输出位姿发给ros_agent



19.Robomimic 的核心作用：
         Robomimic 是一个在机器人学习领域非常著名的、用于 模仿学习 (Imitation Learning, IL) 的开源框架。
         它本身并不是一个算法（比如它不是 Diffusion Policy），但它为各种模仿学习算法提供了一个统一的、标准的基石。
                 Robomimic 的目标是标准化模仿学习的实验和数据格式，它主要提供了以下三方面功能：
                          1.定义了一种固定的数据存储格式（通常是 HDF5 或 Zarr 格式），以便所有算法都能读取。     使用的 Zarr 文件结构 (data/obs/image, meta/episode_ends) 就是 Robomimic 定义的标准。
                          2.提供了一套稳定、高性能的 PyTorch 网络模块（如 ResNet 骨架、CNN 封装）。         Diffusion Policy）使用了 Robomimic 的 CNN 封装，比如 VisualCore 和我们手动添加的 CropRandomizer 类。
                          3.包含了一系列经典的模仿学习算法（如 BC, BC-RNN, BC-VAE 等）。    Diffusion Policy 并没有使用它的算法，但使用了它的底层工具。
                                  DP从Robomimic的应用：
                                         1.DP 的代码被编写为读取 Robomimic 格式的数据。因此，我们必须把你的 MCAP 数据转换成 Robomimic 标准的 Zarr 格式。（所以转换出的zarr格式是为了方便robomimic读取，DP配置的使用robomimic读取zarr）
                                         2.模型中的视觉编码器（ResNet 部分）继承并使用了 Robomimic 的 base_nets



20.图像话题数据为raw/compressed：
   dataprocess,rosagent,inferencenode三个代码需要更改内容：
                (1)ros_agent:
                       导入：from sensor_msgs.msg import CompressedImage
                       订阅：self.create_subscription(CompressedImage, ...)
                       话题：TOPIC_IMG = '/zed/zed_node/rgb/color/rect/image/compressed' (确保话题名也是 compressed)

                (2)inference_node:
                       IS_COMPRESSED_IMAGE = True   

                (3)convert_mcap_to_zarr:
                       TOPIC_IMG = '/zed/zed_node/rgb/color/rect/image/compressed'   # 图像话题 (Raw Image)
                       IS_COMPRESSED_IMAGE = True 
                     

21.DP分辨率小于相机分辨率的问题：
   只是缩放不是裁减画面
   但是缩放后像素点急剧缩小，如果变化区域在相机中的占比较小，那缩放后一个像素点可能就包含了目标区域导致模型不会趋向学习该区域。
                      解决办法：
                           目标区域占比较大，则不用修改
                           目标区域占比较小：可以在修改 zarr_dataset.py 中的 self.resize 定义：先裁减画面（保证目标区域不被裁减）再缩放画面。



22.增加数据纬度后的改动：
    较大改动：covert_mcap_to_officialzarr.py:需要把多个图像和多个pose对其转换成zarr
             my_robot_taskABCDE.yaml:改变任务数据描述（图像配置和动作纬度）

    较小改动：rosagent和inferencenode：增加订阅和发布的话题等改动（纬度由模型和配置决定，模型由zarr训练得出，所以这两个脚本只负责改动订阅和发布的东西）
    
    小结：模型不知道自己训练的东西名称种类是什么，只知道把任务配置（my_robot_taskABCDE.yaml）和zarr数据格式匹配成功后就可以开始训练了。
         zarr的格式包含了image和action的信息
                         data/obs/   这里存放模型在每一帧能“看到”或“感觉到”的信息（即模型的 Input）。
                              data/obs/image	眼睛	ResNet 视觉编码器   摄像头的 RGB 图像数据。  (N, 240, 320, 3)等    提供视觉感知能力，让模型知道物体在哪。
                              data/obs/agent_pos	身体感觉	状态编码器   机械臂当前的末端位姿（或关节角度）。   (N, 7)     提供本体感知（Proprioception），让模型知道“手”现在在哪里。这是闭环控制的关键。

                         data/action	大脑指令 (答案)	Diffusion 模型 (用于计算 Loss)    机器人的动作指令（通常是下一时刻的目标位姿）    (N, 7)等   这是模型训练的 Label (标签)。模型通过观察图像和当前状态，试图预测出这个值。

                         meta/episode_ends	章节目录	采样器 (Sampler)   一个整数列表，记录了每一段演示（Episode）在全局数组中的结束索引。   它告诉数据加载器（Sampler）哪里是一段完整轨迹的终点。如果没有它，Sampler 可能会错误地把第一段的结尾和第二段的开头连起来训练，导致模型学到瞬移的错误动作。
         所以模型把zarr提供的图像和数据进行对其然后开始训练图像和数据寻找图像对应下一时刻数据的规律得出ckpt模型权重。
 

23.图像画质：
   1,covert_mcap_to_officialzarr.py先降低画质320,240（也可以不缩放，不必需）到zarr，zarr_dataset.py最后降低画质96,96训练zarr出来ckpt。
           目的：便于训练（受限于GPU）
   2,inference_node.py是直接订阅图像然后DP模型训练出的ckpt再把图像缩放到96,96
            1,2的结果对画面几乎无影响，因为最终都是96,96比相机画面和320,240都小即可，
   3,只要裁减和缩放的最终效果相同即可保证看到的画面是一致的+调整好raw/compressed的问题：两者都正确即可排除画面的问题。
       小结：压缩与原始：
                （1）数据大小：raw和conmpressed相差极大，图片大小没变，但是画质仅降低一点，因为只是对图像描述的详细或者概括
                （2）分辨率：96,96等：是缩放不是裁减，图片的大小确实变小了，画面内容不变只是变模糊，长宽的像素点变少。
                （3）只要不是裁减，亚不压缩，分辨率该不该都不会影响图片内容。



24.随着任务不同需要进行的调整：
        图像：raw/compressed
        相机个数和机械臂等部位的增加：
        执行速度：inferencenode的DDIM
        

25.新理解：对于ckpt的使用：必须先订阅当前图像和相关动作的话题，输入给ckpt，输出下一刻相关动作指令。而不是订阅当前图像然后输出指令。

26.接口一致时（数据纬度）：rosagent和inferencenode是通用的，稍加改动即可。

27.如何让移动相机可行？
  既然您的代码中已经包含了 head_joint (Yaw, Pitch)，说明已经走在正确的道路上了。
  要让移动相机方案成功，必须满足以下 两个条件之一：
      方案 A：把头部当成“手臂的一部分” (Eye-in-Hand 逻辑)这是最推荐的做法，也是您目前代码正在做的。
          输入端 (Observation)：必须把 头部关节角度 (Head Joint Angles) 加入到 agent_pos （输入）中。输入 = 图像 + 机械臂位姿(7) + 头部角度(2)
                     原理：网络会学会利用 头部角度 作为补偿参数。它会隐式地学习：“当头部 Yaw=0.5 时，像素 (u,v)对应坐标 A；
                                                                        当头部 Yaw=0.6 时，像素 (u,v)对应坐标 B。”
                                                                                    要求：您的 ros_agent.py 和 inference_pose.py 必须严格保证这 9 维数据的同步性和准确性。
      方案 B：主动视觉 (Active Perception)如果您不仅希望头动，还希望模型学会控制头动（例如：模型觉得看不清物体，自己决定转头去看）。
          输出端 (Action)：必须把 头部关节动作 加入到 action （输出）中。
                     输出 = 机械臂动作(7) + 头部动作(2)
                     训练数据：您录制数据时，操作员必须表现出“为了看清物体而转头”的行为逻辑，而不仅仅是随机晃动。

  <!-- 
  小结：不光这个问题，对于数据，只要有变化的数据，都必须对他们进行输入和输出的数据录制。
                     最终成为：若干图像到所有动作的映射。 
                     -->

28.数据录制时画面问题：
      相机没有问题的情况下最先应该怀疑图像太大，不应该使用raw，应该改成使用compressed再使用check_visualize_zarr播放来确认图像是否可用（无卡顿，帧率正常，无画面割裂）。
                （1）/zed/zed_node/rgb/color/rect/image/compressed
                （2）当（1）仍无法解决时（笔记本可以流畅画面，机器人上乱码）：  
                            多次打开后应该可以恢复正常，zed2相机就是在第二次打开之后恢复正常。
                            所以先不管，多次使用画面仍无法正常显示再想解决办法。

                      小结a：用check_visualize_zarr判断画面是否可用，因为供DP训练的zarr的图像就是这个。
                      小结b：相机的画面必须先经过笔记本或者机器人的cpu/usb带宽等处理好图像再发布出去供rosbag录制画面或者rqt订阅画面，当cpu/usb带宽等处理不过来时会发生画面割裂等无法完整显示画面。
29.数据录制：
        （1）目前需求（zed2相机+realsense相机+二自由度颈部+末端+夹爪）（录制的是用于反馈的话题，不录制发布指令的话题）：
            ros2 bag record -s mcap -o my_recording1 \
              /zed/zed_node/rgb/color/rect/image/compressed \
              /camera/camera/color/image_rect_raw/compressed \
              /motion_control/pose_ee_arm_left \
              /head/joint_states \
              /hdas/feedback_gripper_left

30,check_visualize_zarr.py播放出来的画面是混乱的“
            （1）先ros2 bag play /home/eren/DiffusionPolicy/mcap/my_recording10_0.mcap  +  ros2 run rqt_image_view rqt_image_view检查录制的画面是否一样的混乱：
                      若一样的混乱，则源头录制彻底失败。ZED 相机发出的数据就是坏的，或者写入硬盘时损坏了。

31,convert_mcap_to_officialzarr的注意：
            生成的zarr结果给ai看一下是否可用，是否有时间戳没对齐等问题，图片和动作的数据数量是否正常等。

32,颈部关节数据录制的问题（已经解决，以后需要注意）：
   关键问题：
rosbag为什么能录制到/head/joint_states呢？因为逻辑是把VR的角度记录了下来然后把VR数据发送出来。这样录确实解决了录制问题。
   但是等我们训练好需要舵机主动发送角度的时候是不可以的，因为根本没有从电机获取角度，是获取的VR的，但是训练后不需要打开VR，所以机器人无法运动。
   所以我们必须直接从电机获取角度发送出来，因此改进head_driver功能：从舵机中读取角度然后通过head/joint_states发送给ros_agent读取，然后把ros_agent通过head/cmd_pos发出的角度转换成0-4095控制舵机。
     数据录制的时候用control_head_fusion的head/joint_states即可

33，实机执行的问题（已经解决，以后需要注意）：
         <!-- （1），第九维即机器人pitch训练效果不好。基本固定在-8度不变，而录制时在20度左右：
                  原因：DP训练时发现第九维几乎不变，把前八维猜对就决定了动作，所以第九维几乎要放弃了，事实确实如此。
                              解决办法：
                                 （a）把第九维数据乘十等训练，再除十等实机。
                                 （b）在代码里增加第九维权重 -->
          错了！！！！！！：是head_driver又加了-30度的补偿，本来发出来的是20度，加了-30度补偿输出给电机执行了-10度！！！取消补偿即可！！！
数据录制和实机执行的VR脚本都有角度补偿，记得逻辑要正确！！！
          其中VR数据录制的就是补偿后的。为了防止补偿后仍有问题，所以在实机执行的VR脚本中也加入了补偿


34,纬度+多个相机的问题：
    （1）相机不会增加纬度，纬度（状态）指输出，相机（观测）不是纬度。
        多个相机需要确认谁是主相机，以主相机的时钟为准。
    （2）两个相机的分辨率：
        分辨率不同没关系，最终DP都会压缩成96*96然后开始训练。
          但是，两个相机的初始画面的分辨率不应该太高，分辨率过高想要读取画面太占内存，应该在ROS驱动层（相机的launch启动文件里把相机启动分辨率调低）让相机画面分辨率适中。
              以后都用compressed，用raw代码需要对两个相机的img = np_arr.reshape各自进行硬编码。



35,一个画面的可以训练，两个画面的无法训练，请找出解决办法：
    修改/home/eren/DiffusionPolicy/diffusion_policy/diffusion_policy/dataset/zarr_dataset.py里的定义
                新增脚本：/home/eren/DiffusionPolicy/diffusion_policy/debug_dataset.py：用来检查DP加载zarr数据时，可以识别到的内容。是否可以识别到zarr文件的全部数据
                小结：加相机需要修改补充zarr_dataset.py里的定义,让DP加载zarr数据时可以读取全部输入（所有相机和数据信息）


36.模型仅记忆动作忽视视觉（记住动作即可完成任务）：
          录数据时：动作基本固定，训练时模型记住动作即可完成任务，于是忽视视觉。

   模型依靠视觉执行动作（需要依赖图像里的变量才可以启动任务）：
          录数据时：任务起点过程不是固定的，必须依赖视觉才行
                 例如：    
                    起点固定、待抓取物体位置随机、放置物体终点固定


37.DP训练的数据类型（动作，图像，深度图，雷达）：
        using obs modality: low_dim with keys: ['agent_pos']            ：Low_dim (低维状态)：关节角度、速度。
        using obs modality: rgb with keys: ['image_second', 'image']    ：RGB (彩色图像)：主相机、副相机等单个或多个相机。
        using obs modality: depth with keys: []                         ：Depth (深度图)：立体视觉。
        using obs modality: scan with keys: []                          ：Scan (雷达)：导航雷达。


38.
这组数据录制得非常标准且质量很高！这就是典型的 双目视觉（Dual-Camera）+ 主动视觉（Active Vision） 抓取任务。
在 Diffusion Policy (DP) 的训练流程中，这 6 张图片（以及它们组成的时间序列）会经历一个严密的流水线处理。
为了让你完全理解模型是怎么“看懂”这些画面的，我把整个过程拆解为 4 个步骤：
第一步：预处理 (Preprocessing) —— “把食材切好”
DP 不会直接吃进这 640x480 的原始大图，它需要标准化的数据。
Resize (缩放)：
你录制的原始画面可能是长方形的。
DP 的数据加载器（zarr_dataset.py）会先把它们强制缩放成正方形，通常是 96x96 或 84x84 像素 。
这就是为什么之前代码里有 T.Resize((96, 96))。
Normalization (归一化)：
原始像素值是 0-255 的整数。
模型会把它们除以 255.0，变成 0.0 到 1.0 的浮点数。
这也是为了让神经网络算得更快、更稳。
时序堆叠 (Observation Horizon)：
DP 不是只看“这一瞬间”。配置文件里通常有 n_obs_steps=2。
模型会把你当前这一帧和上一帧叠在一起。
输入形状：(Batch, 2, 3, 96, 96) -> (批次, 2帧, RGB通道, 高, 宽)。
第二步：特征提取 (Visual Encoding) —— “视网膜的工作”
这是最核心的一步。经过预处理的图片被送入 视觉编码器 (Vision Encoder)。在 DP 中，通常使用 ResNet-18 或 ResNet-34（去掉最后的全连接层）。
针对你的双目设置，模型有“两只眼睛”的处理逻辑：
双流网络 (Two-Stream / Shared Backbone)：
左图（Head Cam） -> 经过 ResNet -> 提取出一个特征向量（比如 512维）。
右图（Fixed Cam） -> 经过 ResNet -> 提取出另一个特征向量（512维）。
注：通常这两个 ResNet 共享权重，或者各自独立训练。但在 DP 默认配置里，通常是共享 Backbone 提取特征。
它看到了什么？
低层特征：ResNet 的前几层会识别边缘、颜色。它会极其敏锐地捕捉到橙色（球）、黑色/银色（机械臂）、白色（夹爪）。
高层特征：ResNet 的后几层会理解“语义”。它会提取出：“夹爪张开了”、“橙色球在画面中心”、“夹爪靠近了球”这样的抽象信息。
第三步：多模态融合 (Fusion) —— “大脑的整合”
现在，模型手头有两堆数据：
视觉特征：来自两张图的 512+512 = 1024 维向量。
本体感觉 (agent_pos)：你录制的 Arm XYZ、Head Y/P、Gripper 状态（比如 10维）。
DP 会做一个 拼接 (Concatenation) 操作：
它把 [头部图像特征 + 固定图像特征 + 关节角度] 全部拼成一个超长的 “全局上下文向量” (Global Context Vector)。
🌟 关键点：主动视觉的奥秘 你的 Head Y/P 数据在这里起到了决定性作用。 模型会学习到：
当 Head Pitch = 30度时，左边图像里的球在下方。
当 Head Pitch = 0度时，左边图像里的球在中间。
结论：模型把“关节角度”作为解码“头部图像”的密钥。这就是为什么你的动头设计能工作！
第四步：去噪生成动作 (Conditional Denoising) —— “根据看到的，想象手该怎么动”
这是 Diffusion Policy 的魔法时刻。
条件输入：刚才那个“全局上下文向量”被作为 条件 (Condition)。
噪声预测：
模型随机生成一个全是噪声的动作轨迹（比如 16 步全是乱码）。
U-Net 网络看着你的图片特征（条件），一步步把噪声去掉。
它在想：“既然我看到了（条件）橙色球在左边，而且夹爪是张开的，那么这个乱码轨迹应该被修正为‘向左移动并合拢夹爪’。”
输出：经过 K 次去噪，模型输出预测的未来 16 步动作 (action)。
总结：DP 眼中的你的数据
当你把这些图片喂进去训练时，DP 并不是在“记忆图片”，而是在建立 映射关系：
Head Cam 告诉它：物体相对于机械臂末端的精细位置（这就叫 Eye-in-Hand 的优势，对准抓取非常准）。
Side Cam 告诉它：物体在桌子上的大致方位，以及机械臂整体有没有去撞墙（全局视野）。
Head Y/P 告诉它：现在的视野是歪的还是正的。
你的数据录制得非常好，橙色小球在白色背景下对比度极高，这会让视觉编码器（ResNet）学得非常快（Loss 会降得很顺利）。
你可以放心地用这组数据开始训练了！ 🚀


39.推理函数（rosagent和inferencenode）的改进（根据官方real_world目录下的函数改进）：
（1）进程间通信 (IPC)。直接通过内存文件传输数据，绕过网络层。
（2）引入官方precise_sleep + time.monotonic()。
（3）ros_agent 里增加了 低通滤波 (Low Pass Filter) 逻辑。

官方real_world里的有些函数可以引用到rosagent，有些不可以，因为是DP对应的conda（robodiff）下，而rosagent运行在本机系统的ros2上，环境不兼容无法引入函数。

40.频率：
（1）
特性,                         推理频率 (Inference Frequency),                    执行频率 (Execution Frequency)
角色,                         大脑 / 指挥官 🧠,                                  肌肉 / 士兵 💪
任务,                         看图 -> 思考 -> 决定未来去哪 (Target),               接收命令 -> 微调 -> 驱动电机转动
特点,                         计算量大，比较慢 (GPU 在跑),                         必须非常快，非常平滑 (电机在跑)
你的数值,                      10 Hz (每 0.1 秒想一次),                           100 Hz (每 0.01 秒动一次)
如果不匹配,                    太快算不过来，太慢反应迟钝,                           太慢机器人会抖动 (Jitter)

（2）
在代码里哪里看？
A. 推理频率 (10Hz) -> 在 inference_node.py
这是你的 AI 模型每秒钟运行多少次。
位置：inference_node.py 开头的配置区域。
CONTROL_RATE = 10.0  # <--- 就是这里！10.0 表示 10Hz
控制逻辑： 在 run() 函数里，dt = 1.0 / CONTROL_RATE 算出来是 0.1秒。 然后 precise_sleep 会强迫循环每 0.1秒跑一次。这就是推理频率。
（3）执行频率 (100Hz) -> 在 ros_agent.py
这是你的 ROS 节点每秒钟往底层硬件发送多少次控制信号。
位置：ros_agent.py 的 __init__ 函数底部。
# 定时器
# 0.01 表示 0.01秒执行一次，即 1/0.01 = 100Hz
self.timer = self.create_timer(0.01, self.zmq_loop) 
控制逻辑： ROS 的定时器会以 100Hz 的频率疯狂调用 zmq_loop。 在这个 Loop 里，你刚才加的 插值算法 (Alpha平滑) 就在这里工作。

（4）
它们是如何配合的？(魔法所在)
这就解释了为什么要加插值代码。
0.0秒：inference_node (10Hz) 醒来，算出目标是 位置A，发给 ros_agent。
0.01秒：ros_agent (100Hz) 醒来，发现目标是 A，当前在 O。它不直接跳到 A，而是往 A 挪了 20% (alpha=0.2)。
0.02秒：ros_agent 又醒来，又往 A 挪了 20%。
...
0.09秒：ros_agent 已经非常接近 A 了。
0.1秒：inference_node 又醒来，算出新目标 位置B，发给 ros_agent。
循环继续...
总结：
10Hz 是你做决策的节奏（受限于 GPU 速度和模型大小）。
100Hz 是你执行动作的节奏（为了让机械臂动起来像丝绸一样顺滑）。
你需要改吗？
一般不需要改。10Hz 推理 + 100Hz 执行 是 Diffusion Policy 最经典的黄金组合。
如果你觉得机器人反应太慢，可以尝试把 CONTROL_RATE 改成 15Hz 或 20Hz（前提是你的显卡算得过来，不超时）。
如果你觉得动作不够细腻，可以把 create_timer(0.01) 改成 0.002 (500Hz)，同时调小 alpha。


（5）推理速度：
两个代码如何“配合”决定最终表现？
这里有一个 “硬限制” 和 “软配合” 的关系：
硬限制 (Hard Limit)：由 GPU 决定。
如果你的显卡跑一次 DDIM=15 的推理需要 120ms。
那么无论你怎么优化 ros_agent，你的系统最高只能跑 8Hz。
你在 inference_node.py 里设 CONTROL_RATE = 10.0 也没用，程序会一直报 ⚠️ 警告: 循环超时。
软配合 (Soft Coordination)：由 precise_sleep 决定。
假设你的显卡很强，推理只需要 30ms。
你设了 CONTROL_RATE = 10.0 (目标 100ms 一次)。
inference_node 会：狂奔 30ms (推理) + 睡大觉 70ms (等待)。
ros_agent 会：在这 100ms 期间，利用插值算法，把这一个动作拆成 10 份，平滑地喂给机器人。
四、 总结：如何调整速度？
如果你觉得现在的速度（10Hz）不满意，或者想知道还能不能更快：
想更流畅（不仅是快）：
调整 ros_agent.py 里的 alpha（平滑系数）。
不需要动模型。
想提高控制频率（比如上 20Hz）：
首先看显卡吃得消吗？(在 run 里打印 t_end - t_now 看看剩余时间)。
如果显卡吃不消：减小 DDIM_STEPS (比如从 15 降到 10)。这不需要重新训练模型！
如果还不行：只能重新训练，换一个更小的骨干网络（比如把 ResNet50 换成 ResNet18），这才会用到新的 .ckpt。
一句话总结： ros_agent 保障平滑，inference_node 里的 GPU 和 DDIM步数 决定极速。你的 .ckpt 是发动机引擎，但 DDIM_STEPS 是油门，你可以踩深点也可以踩浅点。


40,rosagent不可以使用不处理话题但是在zmq把缺失话题进行补位的逻辑：
          虽然这么做在rosagent和inferencenode之间可行，但是转换脚本不可以，转换脚本的索引根据话题配置进行改变，zmq的索引固定会造成位置错乱。