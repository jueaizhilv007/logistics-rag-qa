# trae里的三套Python环境
## 起因：Python 解释器版本混乱导致 IDE 跳转失效

### 问题描述
- 在 Trae 中点击 pydantic 的 `ConfigDict` 无法跳转到第三方库源码。
- 终端执行 `python3 --version` 显示的版本与预期不符：期望 3.11，实际先后出现过 3.12.4、3.13.14。
- 在 Trae 右下角切换 Python 解释器版本后，终端里的 `python3` 版本并没有跟着变。
- 进入项目目录时 pyenv 报错：`pyenv: version '3.11' is not installed (set by .../.python-version)`。

### 排查方向
按以下顺序逐项确认环境状态：

1. `which python3` + `python3 --version`：确认当前终端实际调用的解释器路径与版本。

2. `pyenv version` / `pyenv versions`：确认 pyenv 当前激活版本及已安装版本列表。

3. `cat .python-version`：确认项目级版本绑定文件的内容。

4. `echo $VIRTUAL_ENV`：确认是否有虚拟环境处于激活状态。

5. `echo $PATH | tr ':' '\n'`：确认 PATH 中各 Python 来源的优先级顺序。

6. `cat .venv/pyvenv.cfg`：确认项目虚拟环境的创建来源与基础解释器。

7. `source .venv/bin/activate` 后执行 `python3 -c "import sys; print(sys.prefix); print(sys.base_prefix)"`：确认虚拟环境真实的 Python 版本与基础解释器路径。

### 问题产生原因
1. 本机同时存在三套互相独立的 Python 管理体系，彼此不可见：
   - uv：自管 Python 3.11.16（`~/.local/share/uv/python/`），项目的 `.venv` 由它创建；
   - pyenv：只装了 3.12.4（`~/.pyenv/versions/`），看不到 uv 安装的 3.11；
   - python.org 官方安装包：3.13.14（`/Library/Frameworks/Python.framework/`）。

2. 项目根目录的 `.python-version` 写的是 `3.11`，但 pyenv 要求精确版本号且 3.11 并未通过 pyenv 安装，导致 shim 解析失败，回退到 PATH 中优先级最高的 python.org 3.13。

3. Trae 右下角的解释器选择只影响 IDE 的跳转、补全和运行按钮，不影响终端 shell 的 `python3` 解析，两者是独立的两套机制。

4. 曾经存在 `PYENV_VERSION` 环境变量，其优先级高于 `.python-version`，会强制锁定版本。

### 最终处理方案
放弃用 pyenv 管理本项目，统一改用 uv 创建的 `.venv`（Python 3.11.16）：

1. 终端使用前先激活虚拟环境：`source .venv/bin/activate`，激活后 `python3` 即为 3.11.16。

2. Trae 绑定虚拟环境解释器：`Cmd + Shift + P` → `Python: Select Interpreter` → 列表无该项时选择 `Enter interpreter path...`，手动输入项目对应的python完整路径。

3. 删除项目根目录的 `.python-version`（`rm .python-version`），避免 pyenv 每次进目录报错并回退到 3.13。

4. 若列表中仍找不到解释器，先执行 `Reload Window` 让 Trae 重新扫描；并用 `ls -la .venv/bin/python` 确认解释器文件真实存在。