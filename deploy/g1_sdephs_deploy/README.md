# Unitree G1 SD-EPHS 部署

适用于 29 关节 G1、PR 模式和 `g1_sdephs_w05_sgm005` 导出模型。上电前阅读 [安全设计](SAFETY_DESIGN.md)。首次接管须吊装，独立硬件急停由专人值守。

## 1. 本机 SIL

在仓库根目录执行。关闭实机目标后无需 Unitree SDK2、CUDA 或 TensorRT。

```sh
cmake -S deploy/g1_sdephs_deploy -B deploy/g1_sdephs_deploy/build -DBUILD_REAL_ROBOT=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build deploy/g1_sdephs_deploy/build -j 2
ctest --test-dir deploy/g1_sdephs_deploy/build -V
python scripts/deploy/eval_mujoco_sil.py --test-fsm
```

Windows 使用 MinGW 时在首次配置命令中加 `-G "MinGW Makefiles" -DCMAKE_CXX_COMPILER=g++`。MuJoCo 测试使用项目 Python 环境、CPU TorchScript 和新建的 `build/g1_sdephs_sil.dll` 或 `.so`。确认 1,650 步最大绝对误差小于 `1e-4 rad`，且从准备到急停、阻尼的六项检查全部通过。

## 2. 复制文件并在 G1 上构建

将整个 `deploy/g1_sdephs_deploy/` 复制到 G1 的 `~/Documents/g1_sdephs_deploy/`，保留 `assets/sdephs_student.bin`，跳过本机的 `build*/` 和 `logs/`。将以下两个文件一起复制到目标目录下的 `policy/`，保留原文件名和相邻位置。

- `outputs/training/g1_sdephs_w05_sgm005/exported/policy.onnx`
- `outputs/training/g1_sdephs_w05_sgm005/exported/policy.onnx.data`

在目标 G1 上安装 Unitree SDK2、CUDA、TensorRT 和 `trtexec`，用本机 GPU 生成 FP32 engine。更换模型、设备或 TensorRT 版本后重新生成。

```bash
cd ~/Documents/g1_sdephs_deploy
trtexec --onnx=policy/policy.onnx --saveEngine=policy/policy_fp32.engine --noTF32
cmake -S . -B build-g1 -DCMAKE_BUILD_TYPE=Release -DBUILD_REAL_ROBOT=ON
cmake --build build-g1 -j 2
ctest --test-dir build-g1 -V
```

SDK 默认目录为 `/home/unitree/Documents/unitree_sdk2/install/lib/cmake/unitree_sdk2`。路径不同时配置 `-DUNITREE_SDK2_DIR=/实际路径/lib/cmake/unitree_sdk2`。确认 engine 的静态 FP32 输入为 `obs[1,129]`，输出为 `actions[1,29]`。

## 3. 只读检查

以下命令在 G1 部署目录执行。用实际连接机器人 DDS 的网卡名替换 `eth0`。检查按键前先确认当前运动服务对遥控器的响应，确保机器人受支撑。

```bash
./build-g1/sdephs_comm_policy_test eth0 policy/policy_fp32.engine assets/sdephs_student.bin logs/comm.csv
```

程序只订阅 `rt/lowstate`，以 50 Hz 零命令离线推理，保持 `last_action` 和虚拟力矩为零。确认 `mode_pr=0`、`tick` 递增、`crc_errors=0`、无 `BLOCKED`，检查 `planner_ms`（含观测构造）和 `trt_ms`。逐个检查 START、A、SELECT、B 和四个摇杆轴，确认前推 `ly>0`、右摇杆左推 `rx<0`。按 Ctrl+C 退出。

## 4. 吊装接管，再系绳落地

```bash
./build-g1/sdephs_robot_deploy eth0 policy/policy_fp32.engine assets/sdephs_student.bin --enable-sdephs-control --max-vx 1.0 --effort-source virtual_pd logs/hoisted.csv
```

1. 吊装并清空关节活动范围。摇杆回中，确认 `WAIT_ARM`，按 START。等待 5 s 至 `HOLD_DEFAULT`，核对 29 关节方向和默认姿态。
2. 按 A，保持摇杆回中完成 1 s 混合。确认 `control_hz` 稳定接近 500，再小幅前推、转向和回中。吊装下验证 SELECT、B、重新 START 和 A。
3. 确认运行稳定后，使用防跌落系绳，在平整空场由专人保护落地。先验证低速直行、停车和转向。异常时立即停止，排查后从吊装检查重新开始。
4. 逐级提高 `--max-vx` 上限 **1.0 → 1.5 → 2.0 m/s**。每级检查跟踪、振荡、温升和日志，支撑稳定后退出，换用新日志文件并重新启动。上限为命令值，实际速度需单独核实。

两个程序的末尾 `log_path` 均可省略，默认写入 `logs/<程序名>.csv`，同名文件会覆盖。实机默认 `--max-vx 1.0`，允许 `(0, 2.0]`。默认 `--effort-source virtual_pd`，切换到 `tau_est` 后应重新完成吊装验证。
