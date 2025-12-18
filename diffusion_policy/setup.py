# 它把 diffusion_policy 文件夹变成了一个 Python 包。没有它，你在代码里写 import diffusion_policy 会报错。
from setuptools import setup, find_packages

setup(
  name = 'diffusion_policy',
  packages = find_packages(),
)
