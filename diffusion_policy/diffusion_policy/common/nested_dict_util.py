# 这个脚本里定义了如何遍历、展平、映射这种结构的函数。你的 BaseImageDataset（数据加载）和 BaseWorkspace（训练逻辑）在处理 Batch 数据时，几乎每一步都在调用它。删了它，数据流直接断裂。

# nested_dict_util.py (嵌套字典工具)
# 状态：🛡️ 必须保留

# 原因：

# 你的数据结构是典型的嵌套字典：

# Python

# data = {
#     'obs': {
#         'image': [...],
#         'image_second': [...],
#         'agent_pos': [...]
#     },
#     'action': [...]
# }


import functools

def nested_dict_map(f, x):
    """
    Map f over all leaf of nested dict x
    """

    if not isinstance(x, dict):
        return f(x)
    y = dict()
    for key, value in x.items():
        y[key] = nested_dict_map(f, value)
    return y

def nested_dict_reduce(f, x):
    """
    Map f over all values of nested dict x, and reduce to a single value
    """
    if not isinstance(x, dict):
        return x

    reduced_values = list()
    for value in x.values():
        reduced_values.append(nested_dict_reduce(f, value))
    y = functools.reduce(f, reduced_values)
    return y


def nested_dict_check(f, x):
    bool_dict = nested_dict_map(f, x)
    result = nested_dict_reduce(lambda x, y: x and y, bool_dict)
    return result
