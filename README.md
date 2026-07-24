# ROS 2 MediaPipe 手部控制

本包从摄像头或 ROS 图像话题读取画面，通过 MediaPipe 提取手部关键点，
将关键点转换为 20 个关节目标，并通过 Modbus TCP 驱动 DG5F 灵巧手。

Python 环境需要安装 MediaPipe：

```bash
python3 -m pip install mediapipe
```

## 节点

- `mediapipe_node.py`：采集图像并发布手部关键点。
- `position_to_angles`：将 21 个关键点转换为 20 个关节角。
- `hand_driver`：发布关节状态并向 DG5F 写入目标值；默认 `dry_run=true`。

两个 C++ 节点以只读方式加载项目内的 Tesollo URDF，从中取得20个关节的名称、
弧度限位和速度上限。安装后默认读取：

```text
<demo package share>/urdf/dg5f_right.urdf
```

默认的 `adaptive_analytical` 模式面向普通 RGB 相机和 CPU：

- 先建立不受画面平移、尺度和旋转影响的手掌坐标；
- 从项目内 URDF 读取五条运动链和关节限位；
- 使用 Huber 损失、手写解析梯度和 NLopt SLSQP；
- 捏合时提高指尖位置/方向损失，张开或抓握时提高全手姿态损失；
- 首帧从 URDF 中性位开始，后续以上一帧结果热启动并进行速度正则化；
- 求解异常时保持上一帧，默认模式不调用原有几何角度算法。

目标函数为：

```text
min_q  L(q) + norm_delta * ||q - q_prev||²
s.t.   q_min <= q <= q_max
```

`single_camera_2d` 仅作为显式选择的兼容模式保留，不参与默认优化流程；
`mediapipe_world` 则使用 MediaPipe world landmarks。

## 构建和启动

```bash
colcon build --packages-select demo
source install/setup.bash
ros2 launch demo hand_tracking.launch.xml
```

默认直接读取 `/dev/video0`。订阅 ROS 图像话题时：

```bash
ros2 launch demo hand_tracking.launch.xml \
  use_camera_topic:=true image_topic:=/camera/image_raw
```

确认输出正确后，显式设置 `dry_run:=false` 才会连接并控制硬件。

CPU 占用偏高时，可把单帧最大优化次数从 50 降到 20–30：

```bash
ros2 launch demo hand_tracking.launch.xml \
  optimizer_maximum_evaluations:=30 optimizer_norm_delta:=0.06
```

`optimizer_norm_delta` 越大，动作越平滑，但快速动作的跟随会更慢。默认捏合阈值为
2 cm 和 4 cm，最大 TipDirVec 混合权重为 0.7。

切回轻量单目几何模式：

```bash
ros2 launch demo hand_tracking.launch.xml retarget_mode:=single_camera_2d
```

切回原来的 MediaPipe world landmarks：

```bash
ros2 launch demo hand_tracking.launch.xml retarget_mode:=mediapipe_world
```

单目模式可通过 `relative_depth_scale` 调整相对深度权重；数值越小越依赖稳定的
二维结果，默认值为 `0.35`。

当前项目内置右手 URDF。若使用左手，应先将对应 URDF 放入本项目 `urdf/`
目录，再同时设置 `hand_type:=left` 和 `urdf_path`。
