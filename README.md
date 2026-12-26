# MuJoCo Visual Servo Tracking · 视觉伺服与抓放

一台 Panda 机械臂追踪运动中的杯子，目标是让末端保持 **10 cm** 的固定偏移。相机每秒只送来 12 帧图像，控制器每秒要做 120 次决定。相机断流时，机械臂该继续跟，还是停下来等？

![八字轨迹的 RGB-D 实测画面、断流与重获状态，以及与同频真值对照的误差曲线](mujoco/media/recovery.gif)

上图来自一次 6 秒的 MuJoCo 闭环实验。左侧是控制器收到的仿真相机画面，绿色框标记检测对象。右侧是末端相对于期望偏移点的三维误差，纵轴按 `log(1 + 毫米数)` 显示。蓝线是同频采样的真值对照，绿线是 RGB-D 结果。

相机在第 3 秒起连续丢失 9 帧。控制器先短时预测，最后一次有效观测超过 250 ms 后保持关节位置并清空目标速度。第 3.75 秒图像恢复，**176 ms 后重新锁定**，**416 ms 后误差回到 10 mm 以内并持续 250 ms**。这两个时间都从图像恢复算起。

[抓放实录 MP4](mujoco/media/placement.mp4) · [逐控制步实验数据](mujoco/media/paired.json) · [历史 Hybrid 演示](mujoco/media/visual-servo-dashboard.mp4) · [模型与许可说明](mujoco/ASSETS.md) · [MATLAB 实验](matlab/report.md)

## 快速运行

在仓库根目录执行。建议 Python 3.12，基础跟踪与抓放无需下载神经网络权重。

```bash
git clone --recurse-submodules https://github.com/MengyangGao/visual_servo_tracking.git
cd visual_servo_tracking
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e 'mujoco[test,dev]'

# macOS 需要 mjpython。Linux 图形会话将 mjpython 换为 python。
mjpython -m mujoco_servo --robot panda --target cup --trajectory figure-eight \
  --detector color --servo-mode pbvs --camera-fps 12
```

拖动鼠标观察场景。方向键移动目标，`,` 和 `.` 让目标下降和上升，Space 或 Backspace 清除偏移。无人值守时使用 `--headless --no-realtime --scripted-target`。Linux 无窗口渲染需要可用的 EGL 环境和 `MUJOCO_GL=egl`。仅跑真值对照不依赖图形环境。

已有仓库缺少模型时运行 `git submodule update --init --recursive`。若本机已有对应版本的 Menagerie，可在启动前设置 `MUJOCO_MENAGERIE_PATH` 指向其根目录。也支持 `conda env create -f environment.yml` 和 `conda activate visual_servo`。

## 闭环实验

在相同目标轨迹、物理时钟、观测时刻和断流窗口下，分别运行三种反馈路径。每次运行独立重置物理场景。程序逐步核对目标位置和采样时间，发现差异立即终止。

| 路径 | 实际输入 | 速度估计 |
| --- | --- | --- |
| 同频真值 | 12 Hz 采样目标中心，经相同延迟队列和丢帧逻辑 | 按采样间隔更新 |
| RGB-D | 424 × 320 颜色分割、深度反投影、已知几何修正 | 按采样间隔更新 |
| RGB-D 固定增益 | 与上一行相同的相机参数和物理场景 | 每帧固定更新 35% |

![三种反馈路径在 12 个场景中的末端跟踪 RMS 误差，单位毫米，条形使用统一尺度](mujoco/media/paired.png)

| 条件 | 同频真值 | RGB-D | RGB-D 固定增益 |
| --- | ---: | ---: | ---: |
| 正常输入 | 2.35 mm | **2.66 mm** | 3.46 mm |
| 注入 80 ms 观测延迟 | 4.14 mm | **4.42 mm** | 5.52 mm |
| RGB 与深度噪声 | 2.35 mm | **2.65 mm** | 3.46 mm |
| 中途断流 750 ms | 16.93 mm | **16.94 mm** | 17.56 mm |

**计分方法。** 每个格子是圆、八字和航点三条轨迹各自 RMS 的等权均值。每次运行 720 个控制步，略过最初 1.5 秒，保留后续全部 540 个控制步，包括丢失和保持期间。RGB 各通道的噪声标准差为 6 个量化级，深度噪声标准差为 2 mm。四种条件分别施加。固定种子 7，共 36 次仿真，没有多种子置信区间。表中延迟为注入的仿真延迟，未测实时吞吐。

**控制方法。** 以两次有效观测的采集时间差 Δt 计算目标速度，将速度限制在 0.35 m/s 内。滤波权重 `α = 1 − 0.65^(24 Δt)` 在 24 Hz 下还原原有的 0.35，低帧率下减少滞后。PBVS 用位姿误差反馈叠加目标速度前馈，再通过阻尼雅可比逆解和关节约束下发控制量。过时和乱序观测会被拒绝。丢失时退出局部搜索，重获需要三次不同采样时刻的位置相互一致。

**失败边界。** 航点轨迹断流时，RGB-D 峰值误差达到 96.19 mm，恢复精度需要 866 ms。真值对照同样受到断流影响。全局重新搜索时，同色干扰物仍可能造成目标混淆。结果只覆盖上述仿真条件。

### 复跑实验与生成图表

```bash
mjpython -m mujoco_servo.paired --output mujoco/outputs/paired.json \
  --frames mujoco/outputs/paired-frames

# 生成 PNG 和 GIF，需要 ffmpeg
python mujoco/scripts/paired_media.py mujoco/outputs/paired.json \
  mujoco/outputs/paired-frames mujoco/outputs
```

只测一个条件可用 `--trajectories figure-eight --conditions outage`。本页结果来自 Apple Silicon、Python 3.12.14、MuJoCo 4.2.0、OpenCV 5.1.0 和 NumPy 2.5.5。可用 `python -m pip install -c mujoco/replay-constraints.txt -e 'mujoco[test,dev]'` 对齐主要依赖。Mac OpenGL 在本次运行提示深度精度受限，跨平台渲染结果可能有差异。

## 从跟踪到抓放

[![Panda 放置物块后重新确认位置，可点击观看实录](mujoco/media/placement.png)](mujoco/media/placement.mp4)

抓取时检查双指接触、法向力与相对滑移。搬运过程中，夹爪可能遮住物块，策略使用已有抓取目标和物理接触反馈继续搬运。退爪后，必须收到三次独立、有效、误差不超过 35 mm 的位置观测才能通过视觉验收，超时返回失败。

本次固定场景中，机械臂将物块抬升 120 mm，途中失去一次视觉锁定并重新捕获，最终放置误差 **8.84 mm**。[查看运行摘要](mujoco/media/placement.json)。面板中的 `EE TO COMMAND` 表示末端相对当前控制指令的误差，最终放置误差由物体位置另行判定。

```bash
mjpython -m mujoco_servo --headless --no-realtime --scripted-target \
  --robot panda --target grasp-cube --trajectory static \
  --detector color --servo-mode pbvs --task grasp --steps 1800

mjpython -m mujoco_servo --headless --no-realtime --scripted-target \
  --robot panda --target grasp-cube --trajectory static \
  --detector color --servo-mode pbvs --task pick-place --steps 3200 \
  --camera-fps 6 --record mujoco/outputs/placement.mp4

# 将本地录制转换为适合网页播放的 H.264
ffmpeg -i mujoco/outputs/placement.mp4 -an -c:v libx264 -crf 18 \
  -pix_fmt yuv420p -movflags +faststart mujoco/outputs/placement-web.mp4
```

**信息边界。** 颜色与语义检测器只接收相机观测、目标描述与提示词。实验使用已标定的仿真相机、仿真深度、关节状态和已知尺寸。抓放还使用工作台几何、仿真接触力、滑移与合爪距离检查。简单抓取会引用仿真物体朝向。真值用于轨迹评分、最终放置判定及明确标记的对照组。本项目仅用于仿真研究，未验证硬件安全性。

## 继续探索

- **控制器**　`--servo-mode ibvs` 使用图像特征，`pbvs` 使用三维位置，`hybrid` 按目标距离调整两者权重。执行器支持位置、速度、力矩和阻抗控制。
- **开放词汇检测**　额外安装 `python -m pip install -e 'mujoco[semantic]'` 后，用 `--detector semantic --prompt "red cup"` 启用 Grounding DINO 与 SAM。语义模型未参与上表测试。
- **机器人**　Panda 支持双指抓放。FR3、UR、Lite6、xArm7、Kinova、KUKA、Sawyer 与固定基座 Unitree G1 上肢有独立的跟踪模型。自定义 MJCF、mesh、夹爪和抓取点见 [ASSETS.md](mujoco/ASSETS.md)。
- **控制回归**　`oracle` 每个控制步提供真值，`sampled-oracle` 以相机时钟提供真值。前者用于快速控制回归，后者用于同频对照。两者都不能代表图像识别结果。

```bash
python -m pytest -q mujoco/tests
ruff check mujoco
ruff format --check mujoco/src mujoco/scripts mujoco/tests
python -m mujoco_servo.benchmark --robots panda --actuator-modes position --enforce
```

完整参数见 `mujoco-servo --help`。GitHub Actions 配置了 Python 3.10–3.13 的测试、覆盖率、wheel 构建与安装检查。
