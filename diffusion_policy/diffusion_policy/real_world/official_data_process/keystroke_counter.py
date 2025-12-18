# 这段代码定义了一个名为 KeystrokeCounter 的类，它的主要作用是 实时监听并统计键盘按键事件。

# 由于它继承自 pynput.keyboard.Listener 并使用了线程锁 (Lock)，它是一个 线程安全 的工具，非常适合在主循环（如机器人控制循环或数据录制循环）中非阻塞地获取键盘输入。

# 以下是代码的详细功能拆解：

from pynput.keyboard import Key, KeyCode, Listener
from collections import defaultdict
from threading import Lock

class KeystrokeCounter(Listener):
    def __init__(self):
        self.key_count_map = defaultdict(lambda:0)
        self.key_press_list = list()
        self.lock = Lock()
        super().__init__(on_press=self.on_press, on_release=self.on_release)
    
    def on_press(self, key):
        with self.lock:
            self.key_count_map[key] += 1
            self.key_press_list.append(key)
    
    def on_release(self, key):
        pass
    
    def clear(self):
        with self.lock:
            self.key_count_map = defaultdict(lambda:0)
            self.key_press_list = list()
    
    def __getitem__(self, key):
        with self.lock:
            return self.key_count_map[key]
    
    def get_press_events(self):
        with self.lock:
            events = list(self.key_press_list)
            self.key_press_list = list()
            return events

if __name__ == '__main__':
    import time
    with KeystrokeCounter() as counter:
        try:
            while True:
                print('Space:', counter[Key.space])
                print('q:', counter[KeyCode(char='q')])
                time.sleep(1/60)
        except KeyboardInterrupt:
            events = counter.get_press_events()
            print(events)
