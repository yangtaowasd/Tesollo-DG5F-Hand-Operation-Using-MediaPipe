未完成

# DG5F MediaPipe 控制

ROS 2 Humble 下的 DG5F 灵巧手控制包。摄像头画面经 MediaPipe 生成手部关键点，
再转换为 20 个关节目标。项目保留两种运行方式，但只使用一个启动入口：

- `mode:=hardware`：连接 DG5F 实机，默认 `dry_run:=true`。
- `mode:=gazebo`：控制 Gazebo 中的左右两只 DG5F，不会连接实机。

## 安装与构建

先安装 `package.xml` 声明的 ROS 依赖和 MediaPipe：

```bash
cd /home/techshare/demo_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
python3 -m pip install mediapipe
colcon build --packages-select demo
source install/setup.bash
```

`colcon build` 只编译工作空间，不会替你安装系统依赖。若提示
`package 'ros_gz_sim' not found`，请先执行上面的 `rosdep install`。

## Gazebo

摄像头实时控制左右手：

```bash
ros2 launch demo demo.launch.py mode:=gazebo
```

不使用摄像头，只循环演示张开和握合：

```bash
ros2 launch demo demo.launch.py mode:=gazebo demo_motion:=true
```

无界面运行：

```bash
ros2 launch demo demo.launch.py mode:=gazebo headless:=true
```

订阅 ROS 相机话题：

```bash
ros2 launch demo demo.launch.py mode:=gazebo \
  use_camera_topic:=true image_topic:=/camera/image_raw
```

模拟模式读取左右手独立关键点话题，生成 40 关节轨迹并发布到：

```text
/joint_trajectory_controller/joint_trajectory
```

## 实机

默认启动是纯演练模式，不建立 Modbus 连接：

```bash
ros2 launch demo demo.launch.py mode:=hardware
```

首次上实机前，确保机械手悬空、工作区清空，并把实体急停或断电手段放在手边。
下面的命令只连接并读取实机关节，不会启用运动控制：

```bash
ros2 launch demo demo.launch.py mode:=hardware \
  dry_run:=false hand_ip:=169.254.186.72 max_command_velocity:=0.35
```

另开终端检查关节状态：

```bash
ros2 topic echo /joint_states --once
```

确认识别姿态、左右手类型和关节方向正确后，再人工启用控制：

```bash
ros2 service call /hand_driver/set_control \
  std_srvs/srv/SetBool "{data: true}"
```

软件停止：

```bash
ros2 service call /hand_driver/set_control \
  std_srvs/srv/SetBool "{data: false}"
```

软件服务不能代替实体急停。通信中断会撤销软件解锁，重连后不会自动恢复运动。

## 常用参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `mode` | `hardware` | `hardware` 或 `gazebo` |
| `dry_run` | `true` | 实机演练；`false` 仅连接，仍需服务解锁 |
| `hand_ip` | `169.254.186.72` | DG5F 地址 |
| `max_command_velocity` | `0.35` | 实机关节最大速度，rad/s |
| `camera_id` | `0` | OpenCV 相机编号 |
| `use_camera_topic` | `false` | 改为订阅 ROS 图像 |
| `show_gui` | `true` | 显示 MediaPipe 调试画面 |
| `retarget_mode` | `adaptive_analytical` | 关节重定向算法 |
| `headless` | `false` | Gazebo 无界面模式 |
| `demo_motion` | `false` | Gazebo 内置开合演示 |

查看全部参数：

```bash
ros2 launch demo demo.launch.py --show-args
```

CPU 占用较高时可降低单帧优化次数：

```bash
ros2 launch demo demo.launch.py mode:=hardware \
  optimizer_maximum_evaluations:=30
```

## 关键话题

```text
/left_hand_world_landmarks
/left_hand_image_landmarks
/right_hand_world_landmarks
/right_hand_image_landmarks
/mediapipe/debug_image
/target_joint
/joint_states
```

默认实机入口控制右手。左手机械手需要同时设置 `hand_type:=left`、左手 URDF 和
左手关键点话题。

## 精简后的结构

```text
launch/demo.launch.py       模拟与实机统一入口
src/mediapipe_node.py       图像采集与 MediaPipe
src/position_to_angles.cpp  关键点到关节角
src/hand_driver.cpp         DG5F 实机驱动与安全解锁
src/dg5f_gazebo.py          Gazebo 轨迹桥接与开合演示
urdf/                       实机求解与 Gazebo 模型
config/                     Gazebo world 和控制器配置
assets/runtime_assets.tar.gz  网格与 MediaPipe 模型归档
```

112 个静态网格和 MediaPipe 模型集中在一个归档中，构建时自动解包到安装目录。
模型资源来自 Tesollo `dg5f_ros2`，许可证见 `third_party/dg5f/LICENSE`。
