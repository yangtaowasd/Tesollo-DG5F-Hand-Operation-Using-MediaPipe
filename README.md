# ROS 2 MediaPipe 手部控制

本包从摄像头或 ROS 图像话题读取画面，通过 MediaPipe 同时提取左、右手关键点，
将关键点转换为 20 个关节目标，并通过 Modbus TCP 驱动 DG5F 灵巧手。

Python 环境需要安装 MediaPipe：

```bash
python3 -m pip install mediapipe
```

## 节点

- `mediapipe_node.py`：采集图像，稳定手部关键点，并在调试画面绘制掌心坐标系。
- `position_to_angles`：将 21 个关键点转换为 20 个关节角。
- `hand_driver`：发布关节状态并向 DG5F 写入目标值；默认 `dry_run=true`。

两个 C++ 节点以只读方式加载项目内的 Tesollo URDF，从中取得20个关节的名称、
弧度限位和速度上限。安装后默认读取：

```text
<demo package share>/urdf/dg5f_right.urdf
```

默认的 `adaptive_analytical` 模式面向普通 RGB 相机和 CPU：

- 使用横向、前向和法向三个正交基建立完整 3D 手掌坐标，消除整手倾斜；
- 从项目内 URDF 读取五条运动链和关节限位；
- 使用 Huber 损失、手写解析梯度和 NLopt SLSQP；
- 捏合时提高指尖位置/方向损失，张开或抓握时提高全手姿态损失；
- 默认禁止 PIP/DIP 向后弯曲，避免遮挡误差产生反向关节解；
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

### Gazebo 双手模拟

项目已内置 Tesollo DG5F 的标准左手、右手 Xacro 与网格，以及双手
`ros2_control` 配置。启动 Gazebo 图形模拟：

```bash
ros2 launch demo dg5f_both_gazebo.launch.py
```

同时让两只模拟手循环张开、握合：

```bash
ros2 launch demo dg5f_both_gazebo.launch.py demo_motion:=true
```

无图形界面的服务器模式适合测试和远程运行：

```bash
ros2 launch demo dg5f_both_gazebo.launch.py headless:=true demo_motion:=true
```

使用摄像头识别结果实时控制 Gazebo 左右手：

```bash
ros2 launch demo dg5f_hand_control_gazebo.launch.py
```

该整合启动会分别从 `/left_hand_image_landmarks` 和
`/right_hand_image_landmarks` 求解左右手关节，再由桥接节点合并成 40 关节轨迹。
它不会启动 `hand_driver`，因此不会连接真实 DG5F。订阅 ROS 相机时可使用：

```bash
ros2 launch demo dg5f_hand_control_gazebo.launch.py \
  use_camera_topic:=true image_topic:=/camera/image_raw
```

模拟使用 `/joint_trajectory_controller/joint_trajectory` 接收左右手共 40 个关节
目标，不会连接或写入真实 DG5F 硬件。导入的模型资源来自 Tesollo
`dg5f_ros2`，按 BSD-3-Clause 许可证保留在 `third_party/dg5f/LICENSE`。

默认直接读取 `/dev/video0`。订阅 ROS 图像话题时：

```bash
ros2 launch demo hand_tracking.launch.xml \
  use_camera_topic:=true image_topic:=/camera/image_raw
```

默认同时识别一只左手和一只右手。聚合话题 `/hand_world_landmarks` 和
`/hand_image_landmarks` 按固定的“左手、右手”顺序发布；以下独立话题各自只包含
一只手，避免某只手暂时离开画面时索引发生变化：

- `/left_hand_world_landmarks`
- `/left_hand_image_landmarks`
- `/right_hand_world_landmarks`
- `/right_hand_image_landmarks`

当前 DG5F 驱动仍使用项目内的右手 URDF，因此 launch 默认从右手独立话题生成
关节目标；左右手都会正常识别和显示。使用左手机械手和对应 URDF 时，可将
`retarget_world_landmarks_topic`、`retarget_image_landmarks_topic` 分别改为上述
左手话题。

调试图像 `/mediapipe/debug_image` 和 OpenCV 预览窗口会显示掌心坐标系：红色
X 轴由小指侧指向食指侧，绿色 Y 轴由手腕指向中指，蓝色 Z 轴为掌面法向。
正对镜头时 Z 轴用圆点/叉号表示朝向。画面还会显示 MediaPipe 的左右手分类和
置信度。

默认开启自适应关键点平滑：静止时抑制抖动，快速移动时自动增大当前帧权重。
当某根手指与其他手指的二维轮廓重叠达到 45%，并且该手指相对掌心发生异常
跳变或骨长突变时，系统会暂时使用上一条可信轨迹随掌心运动，避免关键点吸附到
前景手指。遮挡持续较久时只会缓慢靠近新测量，解除遮挡后自动恢复。调试画面会
在指尖显示 `I:60%` 形式的遮挡比例；橙红色粗体表示该手指当前正在受保护。

可按场景调节识别阈值和平滑强度：

```bash
ros2 launch demo hand_tracking.launch.xml \
  min_hand_detection_confidence:=0.6 \
  min_hand_presence_confidence:=0.6 \
  min_tracking_confidence:=0.6 \
  landmark_smoothing_alpha:=0.5 \
  occlusion_threshold:=0.45 \
  max_finger_jump_ratio:=0.16
```

`landmark_smoothing_alpha` 越小越稳定、延迟越明显；设为 `1.0` 等价于不平滑。
`occlusion_threshold` 是 0–1 的重叠比例，调低会更积极地保护遮挡指；
`max_finger_jump_ratio` 是相对掌宽的单帧跳变阈值，调低会更严格。
也可以用 `enable_landmark_smoothing:=false` 或
`draw_palm_coordinate_system:=false` 单独关闭对应功能。

## DG5F 实机运行

实机采用两级保护：`dry_run:=false` 只建立 Modbus TCP 连接并读取关节状态，
不会启动电机控制；随后必须人工调用 `/hand_driver/set_control` 才会写入目标。
通信中断后驱动会自动撤销软件解锁，重连后不会自行恢复运动。

首次上实机前，请让机械手悬空、清空工作区，并确保实体急停或断电手段就在手边。
先以只读状态启动（右手默认 IP 为 `169.254.186.72`）：

```bash
ros2 launch demo hand_tracking.launch.xml \
  dry_run:=false auto_start_control:=false \
  hand_ip:=169.254.186.72 max_command_velocity:=0.35
```

此时机械手不应运动。另开终端确认驱动持续发布 20 个实机关节：

```bash
ros2 topic echo /joint_states --once
```

确认识别姿态、左右手类型和关节方向都正确后，保持被跟踪的人手处于机械手当前
姿态附近，再人工解锁：

```bash
ros2 service call /hand_driver/set_control \
  std_srvs/srv/SetBool "{data: true}"
```

驱动会以解锁瞬间的实机位置作为限速起点，并等待一帧新的视觉目标。首次联调建议
保持 `max_command_velocity:=0.35`（约 20°/s）；确认无误后再逐步增加。

软件停机命令为：

```bash
ros2 service call /hand_driver/set_control \
  std_srvs/srv/SetBool "{data: false}"
```

该命令不能替代实体急停。正常退出节点时驱动也会发送停止控制命令；网络已经中断时，
软件无法保证停机，必须使用设备侧急停或断电。不要在首次实机联调时设置
`auto_start_control:=true`。

CPU 占用偏高时，可把单帧最大优化次数从 50 降到 20–30：

```bash
ros2 launch demo hand_tracking.launch.xml \
  optimizer_maximum_evaluations:=30 optimizer_norm_delta:=0.06
```

`optimizer_norm_delta` 越大，动作越平滑，但快速动作的跟随会更慢。默认捏合阈值为
2 cm 和 4 cm，最大指尖位置混合权重为 0.7。`maximum_hyperextension`
是允许的最大反向弯曲角（弧度），默认 `0.0`，即完全禁止向后弯曲。例如允许
最多 5° 可设置为 `maximum_hyperextension:=0.0872665`。

自适应优化模式将每根手指表示为三段单位向量：
`MCP→PIP`、`PIP→DIP`、`DIP→TIP`。人手向量转换到机械手坐标系后，
与 URDF 正向运动学计算的对应骨段向量进行优化：

```text
loss = direction_weight * full_hand_weight / 3
       * sum(Huber(unit(robot_segment) - unit(human_segment)))
     + pinch_mix * position_weight
       * Huber(robot_tip - human_tip)
     + norm_delta * ||q - q_previous||^2
```

向量项始终约束 5 根手指的 15 段指骨；指尖位置项只在捏合接近时
逐渐增强，用来让指尖真正靠拢。可以通过
`optimizer_direction_weight`、`optimizer_full_hand_weight` 和
`optimizer_position_weight` 调节两类误差的比例。

相机端先对深度加权，再由 `腕部→中指 MCP` 和 `小拇指 MCP→食指 MCP`
建立三维正交掌心坐标系。机器人掌心坐标系则由左右手 URDF 中的食指、中指和
小拇指 MCP 位置建立，
不再假设模型基座与固定 X/Y/Z 轴完全重合。拇指和小拇指先计算各自的局部关节角，
再通过对应 URDF 运动链的正向运动学生成基座坐标中的目标骨向量；小拇指会单独
处理掌部杯状、侧摆和两个屈曲关节。对应先验强度可用
`thumb_specialization_weight` 和 `pinky_specialization_weight` 调节，默认均为
`4.0`。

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

Gazebo 整合启动会分别读取 `urdf/dg5f_left.urdf` 和
`urdf/dg5f_right.urdf`，并按两个模型各自的关节方向求解。
