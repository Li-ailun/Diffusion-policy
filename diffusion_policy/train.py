# 核心：这是训练的启动入口，绝对核心。
"""
Usage:
Training:
python train.py --config-name=train_diffusion_lowdim_workspace
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf
import pathlib
from diffusion_policy.workspace.base_workspace import BaseWorkspace





# ====================以上为官方代码不要动===============
# === 强行屏蔽 WandB (加强版) ===
import os
os.environ["WANDB_MODE"] = "disabled"
import wandb

# 1. 造一个万能的 Mock 对象，不管调用什么属性或方法，都返回它自己
# 这样 wandb.config.update() 就会变成 mock.update() -> pass
class MockWandb:
    def __init__(self, *args, **kwargs): pass
    def __getattr__(self, item): return self
    def __call__(self, *args, **kwargs): return self
    def __setitem__(self, key, value): pass
    def __getitem__(self, key): return self

# 2. 替换 wandb 的核心功能
wandb.init = lambda *args, **kwargs: MockWandb()
wandb.config = MockWandb()
wandb.run = MockWandb()
wandb.log = lambda *args, **kwargs: None
# ====================以下为官方代码不要动===============





# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'diffusion_policy','config'))
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
