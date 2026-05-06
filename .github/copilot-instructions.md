# Copilot 项目指令

## Python 环境

本项目使用 conda 虚拟环境 `my_torch` (Python 3.9.23)。

**在终端中运行任何 Python 命令时，必须使用完整路径：**

```
d:\Anaconda3\envs\my_torch\python.exe
```

示例：
```powershell
d:\Anaconda3\envs\my_torch\python.exe train.py
d:\Anaconda3\envs\my_torch\python.exe -m pip install xxx
d:\Anaconda3\envs\my_torch\python.exe crc.py
```

**禁止**直接使用 `python` 或 `python3`，否则会调用全局环境导致缺少依赖。
