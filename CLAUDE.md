# CLAUDE.md

このリポジトリで作業する Claude Code 向けのガイドです。回答は日本語で書いてください。

## 概要

GELLO・3D Systems Touch などの入力装置でロボットを遠隔操作し、エピソードを記録して、
ACT / CompACT（ACT に力・トルクの入力を足したもの）で模倣学習・実行する **ROS 2（Humble）** パッケージです。
もとは ROS1（catkin）でした。移植の記録は `ROS2_MIGRATION_LOG.md` にあります。

主な利用先は [quantumbeam/onolab_ros2](https://github.com/quantumbeam/onolab_ros2) の FR3（ペストル + Leptrino 構成）です。
onolab_ros2 は `ros2_ws/src/third_party.repos` でこのリポジトリを SHA 固定して `vcs import` で取得します。
使い方・注意点の詳しい説明は、onolab_ros2 の `ros2_ws/src/onolab_robot_bringup/README.md`
「Touch（ハプティクスデバイス）でのFR3遠隔操作と模倣学習（`gello_ros`）」の節にあります。

## ブランチ

- `humble`: ROS 2 版の統合先。onolab_ros2 向けの変更はここにマージする。
- `ros1`: ROS1 版（GitHub の既定ブランチ。ROS 2 の作業には使わない）。
- 作業はブランチを切って PR にする。

## ビルド

- ビルドタイプは **`ament_cmake`**（`package.xml`）。Python は `CMakeLists.txt` の
  `ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})` と
  `install(PROGRAMS scripts/... DESTINATION lib/${PROJECT_NAME})` で入れる。
  - `setup.py` は ROS1 からの名残で、ビルドには使われない。ament_python に切り替えないこと
    （onolab_ros2 はコンテナ内の venv `/home/ros/venv` の Python を前提にしている）。
  - 新しいスクリプトを `ros2 run` / launch から使うときは、`CMakeLists.txt` の `install(PROGRAMS ...)` に足す。
- onolab_ros2 のコンテナ内で、ワークスペース（`/home/ros/onolab_ros2/ros2_ws`）から:

```bash
colcon build --packages-select gello_ros
source install/setup.bash
```

- **`requirements.txt` を丸ごと入れない。** `numpy<2` などで onolab_ros2 の venv と衝突する。
- 実行時に `touch_common` / `touch_msgs` / `touch_description`（3DSystems_Touch_ROS_Drivers）、
  `leptrino_force_torque`、`onolab_robot_description` などを使う（`package.xml` の `exec_depend`）。

## テスト

ハードウェア不要の pytest を `CMakeLists.txt` の `ament_add_pytest_test` で登録している（lint は使っていない）。

```bash
colcon test --packages-select gello_ros && colcon test-result --verbose
```

| テスト | 対象 |
| --- | --- |
| `test_pose_command_guard` | 指令ガード（速度・追従誤差の上限） |
| `test_touch_force_frame` | Touch に返す力の座標変換 |
| `test_freshness` | センサ値・入力の鮮度判定 |
| `test_stop_transitions` | 停止・再開の状態遷移 |
| `test_deadline_call` | 方策推論の期限 |
| `test_save_episode` / `test_mixed_length_episodes` | エピソード保存と長さの違うエピソードでの学習 |

テストを足したら `CMakeLists.txt` にも登録する。

## 構成

| 場所 | 内容 |
| --- | --- |
| `scripts/run_agent_component.py` | メインのノード。`agent_type` と `controller_type` で入力と指令先を選ぶ |
| `src/gello_ros/env.py` | `RobotEnv`。観測の取得と指令の送信 |
| `src/gello_ros/agents/` | `touch_agent.py`（Touch。bilateral の力覚もここ）、`gello_agent.py`、`act_agent.py`、`comp_act_agent.py` ほか |
| `src/gello_ros/robots/ros_*_control_robot.py` | controller ごとの指令の送り方 |
| `src/gello_ros/robots/pose_command_guard.py` | 指令ガード（現在は `ros_cartesian_impedance_control_robot.py` だけが使う） |
| `src/gello_ros/freshness.py` | 入力の鮮度判定 |
| `src/gello_ros/deadline_call.py` | 方策推論を期限付きで呼ぶ |
| `src/gello_ros/data_utils/save_episode.py` | エピソードを HDF5 で保存 |
| `scripts/train.py` | ACT / CompACT の学習 |
| `config/` | `common.yaml`（共通）、`franka_fr3.yaml` / `ur5e.yaml`（ロボット別）、`touch.yaml` / `gello.yaml`（入力装置別） |

### 主なパラメータ

- `agent_type`: `touch` / `gello` / `act` / `comp_act` / `policy` / `dummy`
- `controller_type`: `cartesian_impedance_controller`（FR3 の既定） / `cartesian_compliance_controller` /
  `cartesian_motion_controller` / `joint_trajectory_controller` / `dummy_controller`
- `teleoperation_mode`（`common.yaml`）: `unilateral`（既定、力覚なし） / `bilateral`（Touch に力を返す）。
  bilateral は実機の Touch で未確認のため、既定を変えない。
- `touch_max_force`（N）、`force_scale_to_touch`（倍率）: Touch に返す力の上限と倍率。
- `policy_inference_timeout_ms`（200 ms、暫定）、`policy_warmup_timeout_s`（60 s）: 方策推論の期限。
  超えたら計測姿勢を保持して終了する。

## 起動（FR3、onolab_ros2 のコンテナ内）

```bash
# 1. ロボット（onolab_ros2 側）
ros2 launch onolab_robot_bringup franka_fr3_bringup_with_pestle.launch.py use_fake_hardware:=true
# 2A. Touch・Leptrino・カメラ・エージェントをまとめて起動
ros2 launch gello_ros run_agent_and_cam_franka.launch.py agent_type:=touch camera_name:=bottom skip_initial_move:=true
# 2B. 別々に起動
ros2 launch gello_ros run_touch_franka.launch.py
ros2 launch gello_ros run_agent_franka.launch.py agent_type:=touch
```

UR5e 用には `run_agent_ur5e.launch.py` / `run_touch_ur5e.launch.py` がある。

学習は `GELLO_DATASET_DIR=<エピソードのフォルダ> ros2 run gello_ros train.py`
（出力先は `GELLO_CHECKPOINT_DIR`、エポック数は `GELLO_NUM_EPOCHS` で変えられる）。

## 安全に関わるルール

- **実機を動かすコマンドは、ユーザーの明示的な指示なしに実行しない。** 確認は onolab_ros2 側の
  `use_fake_hardware:=true` で行う。
- 指令ガードの上限（`franka_fr3.yaml` の `max_linear_speed_m_per_s` など）、`touch_max_force`、
  `force_scale_to_touch`、ホーム姿勢、停止処理を変えるときは、変更前後の値・理由・検証状況（模擬HWのみ / 実機確認済み）を
  コミットメッセージか PR に残す。
- 止める処理（ボタンを離した、入力が途切れた、終了した）では、速度の上限を掛けずに計測姿勢を目標にし、
  Touch の力を最初に 0 にする。この順序を崩さない。
- 物理量のパラメータ名には単位を入れる（例: `max_tracking_error_m`、`joint_state_timeout_ms`）。
- `robot_home_pose_with_touch` と Touch の配置（静的TF `base→touch_base`）は、以前の設定の値のままで、
  今の作業台で安全かは確認していない。

## ハードウェアのメモ

- GELLO（Dynamixel）は FTDI の USB シリアル。ボーレートは 2M（4M は不安定）。
  オフセットは `scripts/gello_get_offset.py` で求める（例は `README.md`）。
- Touch ドライバ（`touch_state`）は、`force_feedback` が `force_timeout_ms`（100 ms）届かないと力を 0 にし、
  合力を `max_force_n`（3.3 N）以下に抑える。
