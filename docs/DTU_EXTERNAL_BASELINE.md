# GoMVS 的 DTU 单扫描对照

以 GoMVS 的公开 DTU 权重在 `scan4` 试跑。该扫描属于 22 个正式测试扫描，单扫描试跑用于检查读图、相机、深度单位和融合接口。融合阈值沿用此前由 `scan5`、`scan17` 验证结果冻结的设置。

## 准备输入

- GoMVS 官方仓库提供 [DTU 测试图像、参考图像法线和 DTU 权重链接](https://github.com/Wuuu3511/GoMVS)。测试图像目录下应有 `scan4/cams` 和 `scan4/images` 或 `scan4/images_post`，法线根目录下应有 `scan4/000000_normal.npy` 等文件。
- 使用 GoMVS 自己的 Python 环境运行其推理脚本。用已有的论文评测环境运行本仓库的准备和评分脚本。
- 评分需要此前导出的 View5 深度缓存、验证阈值记录、已评分的测试点云 CSV 和同一份 DTU 评测器。输入路径都使用绝对路径。

在服务器的论文代码仓库内，把以下环境变量设为实际路径，再运行命令。这里的 `DTU_TRAIN` 指现有的 DTU Yao 版训练数据根目录，包含 `Cameras`、`Depths` 和 `Rectified`。

| 变量 | 实际路径所指内容 |
| --- | --- |
| `GOMVS_REPO` | GoMVS 官方仓库 |
| `GOMVS_PYTHON` | GoMVS 环境的 Python 可执行文件 |
| `GOMVS_DTU` | GoMVS 官方 DTU 测试图像与相机根目录 |
| `GOMVS_NORMALS` | GoMVS 官方 DTU 测试法线根目录 |
| `GOMVS_CKPT` | GoMVS 官方 DTU 检查点 |
| `DTU_TRAIN` | 论文评测使用的 DTU Yao 根目录 |
| `DTU_EVALUATOR` | 此前评分用的 `DTUeval-python/eval.py` |
| `DTU_EVAL_ROOT` | 包含 `ObsMask` 和 `Points` 的评测数据根目录 |

`GOMVS_DTU` 和 `GOMVS_NORMALS` 都填写各自 `scan4` 的上一级目录。在运行命令的同一个终端设置这两个变量。`prepare` 检查文件与相机参数，推理阶段使用 3 号 GPU。

## 推理与评分

```bash
case_dir="$PWD/outputs/first_batch_existing_weights/dtu_external/GoMVS/scan4"
python tools/run_paper_dtu_external.py prepare \
  "${GOMVS_DTU:?set GOMVS_DTU}" "${GOMVS_NORMALS:?set GOMVS_NORMALS}" && (
  cd "${GOMVS_REPO:?set GOMVS_REPO}" || exit
  git rev-parse HEAD > "$case_dir/gomvs_commit.txt" || exit
  sha256sum "${GOMVS_CKPT:?set GOMVS_CKPT}" > "$case_dir/gomvs_checkpoint.sha256" || exit
  CUDA_VISIBLE_DEVICES=3 "${GOMVS_PYTHON:?set GOMVS_PYTHON}" test.py \
    --dataset general_eval --testpath "$case_dir/gomvs_input" \
    --normalpath "$GOMVS_NORMALS" --testlist "$case_dir/scans.txt" \
    --loadckpt "$GOMVS_CKPT" --outdir "$case_dir/gomvs_output" \
    --batch_size 1 --num_view 5 --numdepth 192 --ndepths 48,32,8 \
    --depth_inter_r 4.0,1.0,0.5 --interval_scale 1.06 --filter_method dynamic
) > "$case_dir/gomvs_inference.log" 2>&1
```

当前 GoMVS 官方 `test.py` 在 `dynamic` 分支跳过内部融合。推理成功并生成全部参考深度图后，再用论文的共同融合流程评分。 [官方脚本](https://github.com/Wuuu3511/GoMVS/blob/main/test.py)

```bash
DTU_TRAIN=${DTU_TRAIN:-/home/disk_10T/lzh_data/dtu_training/mvs_training/dtu}
DTU_EVALUATOR=${DTU_EVALUATOR:-"$PWD/outputs/DTUeval-python/eval.py"}
DTU_EVAL_ROOT=${DTU_EVAL_ROOT:-"$PWD/outputs/dtu_eval_data"}
case_dir="$PWD/outputs/first_batch_existing_weights/dtu_external/GoMVS/scan4"
python tools/run_paper_dtu_external.py score \
  "$DTU_TRAIN" "$case_dir/gomvs_output" \
  --evaluator "$DTU_EVALUATOR" --dtu_eval_root "$DTU_EVAL_ROOT"
```

默认使用 CPU 融合。若要在 3 号 GPU 上融合，在评分命令的 `python` 前加 `CUDA_VISIBLE_DEVICES=3`，并在命令末尾加 `--fusion-device cuda`。参考图区域统计和 DTU 点云距离评分仍由 CPU 执行。评分协议会记录 GoMVS 融合使用的设备。正式批跑切换设备前，可另存一次 `scan4` 结果，比较 CPU 和 GPU 的点数、Accuracy、Completeness 和 Overall。

## 结果与口径

- `depth_regions.csv` 给出四组配置在全图、大重投影位移、至少一源遮挡及其交集上的 MAE、P95 和超过 8 mm 的像素比例。深度误差在预先确定的 GT 区域内按各组共同有效像素比较。`reference_coverage.csv` 同时报出原有 GT 像素数、共同像素数和 GoMVS 原始深度分辨率。
- `pointcloud_per_scan.csv` 报告三组已有结果和 GoMVS 的 Accuracy、Completeness、Overall 与点保留率。GoMVS 的深度以导出的相机内参重采样到现有模型的融合网格，使用相同的参考视图、四个源视图、过滤阈值与评分器。
- GoMVS 保留官方法线输入、图像预处理和候选预算。两套测试图像的光照和像素内容尚需核对，报告中应写成同评测与融合口径。推理日志中的时间没有用于资源比较，正式效率结果需要在相同 GPU 上同步计时。
