# SwiftCap

> 本项目仍在开发中。

SwiftCap 从同一时刻的多视角 RGB 照片重建人脸，在 FLAME UV 空间输出几何和漫反射贴图。

## 环境配置

在仓库根目录运行以下命令。环境使用 Python 3.11 和 CUDA 12.1 版 PyTorch，也支持 CPU 推理。

```bash
conda env create -f environment.yml
conda activate SwitfCap
python -m pip install --no-deps --no-build-isolation -e .
```

将本地源码和权重放在对应的 `ThirdParty/` 目录下。

| 源码目录 | 权重与资产（相对各源码目录） |
| --- | --- |
| `vggt/` | `model.pt` |
| `RealDenseFace/` | `weights/realdenseface/vitb.pth`、`weights/flame/flame_assets.npz` |
| `OpenDelight/` | `pretrained/mae/mae_visualize_vit_base.pth`、`pretrained/opendelight/base_delight_network.pth`、`pretrained/opendelight/unet_enhancer.pth` |


## 结果示例

| FLAME 对齐彩色点云 | 去光照 | RDF UV 采样 |
| --- | --- | --- |
| ![FLAME 对齐彩色点云](results/XIK500-094990/02_priors/point_clouds/canonical_camera/rgb/401175.png) | ![去光照](results/XIK500-094990/02_priors/diffuse/401175.png) | ![RDF UV 采样](results/XIK500-094990/02_priors/rdf_sampled_original/401175.png) |
