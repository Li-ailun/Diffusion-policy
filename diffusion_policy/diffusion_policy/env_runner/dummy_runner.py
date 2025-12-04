from diffusion_policy.env_runner.base_image_runner import BaseImageRunner

class DummyRunner(BaseImageRunner):
    def __init__(self, output_dir=None, **kwargs):
        # 只要继承了这个类，Assertion 就能通过
        super().__init__(output_dir)

    def run(self, policy):
        # 依然啥都不干，只返回空字典
        return {}
