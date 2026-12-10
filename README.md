# SwiftCap

> 项目仍在开发中。

SwiftCap 从同一时刻拍摄的 16 张多视角人脸照片重建三维人脸，输出包含双耳和眼球前部的 FLAME 网格（3,637 个顶点）以及 1024 × 1024 的漫反射贴图。

## 环境配置

在 Linux 上准备 Conda、支持 BF16 的 NVIDIA GPU 和 CUDA Toolkit。以下命令在仓库根目录执行，`CUDA_HOME` 指向本机的 CUDA Toolkit。

```bash
conda env create -f environment.yml
conda activate SwiftCap
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3
```

环境使用 Python 3.11 和 PyTorch 2.3.1（CUDA 12.1）。首次训练时，LPIPS 会从 Torch Hub 缓存读取或下载 VGG16 权重。

## 训练

训练直接读取预处理好的缓存，无需安装 `ThirdParty/` 中的模型。数据集需单独准备，每帧放在 `data/train/<身份>/<帧号>/`，各输入和相机按相同的 16 个视角排序。

| 内容 | 每帧所需文件 |
| --- | --- |
| 512 × 512 多视角输入 | `input_rgb.npy`、`input_xyz.npy`、`input_cameraRay.npy`、`input_parse.npy`、`input_mask.npy`、`input_uv.npy` |
| FLAME 几何真值（米） | `target_xyz.npy`、`target_vertices.npy` |
| 投影参数 | `flame_to_world_mm.npy`、`cameras.json`（含 `crop_intrinsics` 和 `world_to_camera_mm`） |

默认使用四卡 DDP，每张卡每步处理一帧。学习率、训练轮数和损失权重在 [TrainConfig](src/training/train.py) 中设置。

```bash
# 从头训练
torchrun --standalone --nproc-per-node=4 -m src.training.train

# 从上一个完整轮次恢复
torchrun --standalone --nproc-per-node=4 -m src.training.train --resume checkpoints/resenc-16views/latest.pt
```

每轮结束后更新 `checkpoints/resenc-16views/latest.pt`。使用 `tensorboard --logdir logs` 查看训练曲线。
