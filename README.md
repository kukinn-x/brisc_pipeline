# BRISC 2025 轴位四分类：本地运行说明（Group 19）

## 数据情况（已核对 archive.zip 的文件目录）
- 结构：`brisc2025/classification_task/{train,test}/{glioma,meningioma,no_tumor,pituitary}/`
- 平面写在文件名里：`brisc2025_train_00001_gl_ax_t1.jpg`，其中 `ax` 表示轴位。脚本按文件名筛选。
- 轴位共 1993 张（train + test）。去重后的数量以 01 的输出为准。
- 没有病人 ID，只能做切片级划分。这一点要写进报告的 limitation。
- `segmentation_task/*/masks/` 里有肿瘤掩码，文件名与分类图片一致，no_tumor 类没有掩码。01 会把掩码路径写进 splits.csv 的 `mask_path` 列，Grad-CAM（Q.3）可以直接用来算重叠度。

## 1. 环境（Windows PowerShell）
```powershell
# 先解压：右键 archive.zip -> 全部解压缩 -> C:\Users\wzy\Downloads\archive
cd <brisc_pipeline 解压后的文件夹>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 有 NVIDIA 显卡：到 pytorch.org 选 CUDA 版本复制安装命令；没有显卡：
pip install torch torchvision
pip install scikit-learn pandas matplotlib pillow
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. 任务 1：EDA + 划分 + 多数类基线
```powershell
python 01_eda_split_baseline.py --data_dir "C:\Users\wzy\Downloads\archive" --out outputs
# 可选：用数据集自带的 test 作为留出集
python 01_eda_split_baseline.py --data_dir "C:\Users\wzy\Downloads\archive" --out outputs_official --holdout official
```
输出：`outputs/splits.csv`、类别分布图、样本图、图像统计、`dummy_metrics.json`。

## 3. 单模型基线 + 调参（任务 1 基线 / 任务 2 调参）
```powershell
python run_grid.py --splits outputs/splits.csv --quick   # 先试跑，每个模型 2 个 epoch，确认能跑通
python run_grid.py --splits outputs/splits.csv           # 完整网格：3 模型 x lr{1e-3,3e-4} x 增强{开,关} = 12 组
```
- 每组 5 折，`runs/<tag>/` 下保存 oof.csv、holdout.csv、metrics.json。中断后重跑会跳过已完成的组。
- 只用 CPU 时很慢。可以加 `--img_size 160` 降低开销，报告里写明。
- 单独跑某一组：`python 02_train_cv.py --splits outputs/splits.csv --arch efficientnet_b0 --lr 3e-4 --aug 1 --tag eff_test`

## 4. 任务 2：选参 + 软投票集成 + 消融 + 误差分析
```powershell
python 03_ensemble_eval.py --summarize_tuning runs        # 按 CV macro-F1 选每个模型最优组
python 03_ensemble_eval.py --runs mnv3=runs/<最优tag> eff=runs/<最优tag> shuf=runs/<最优tag> --out results
```
`results/` 下的文件及交接对象：
- `results_table.csv`：单模型、软投票、硬投票（消融）的 CV 与留出集指标。回答 Q.1，交给 LEUNG 做表。
- `q1_bootstrap.json`：集成比最佳单模型的 macro-F1 差值及 95% CI。
- `confusion_*.csv`、`class_pairs_*.csv`、`per_class_ensemble_*.csv`：回答 Q.2，交给 XU。
- `ensemble_*_probs.csv`：每张切片的预测结果，交给 XU 选 Grad-CAM 样例（对的 / 错的）。

## 规则
- 选参只看 `cv_oof`，`holdout` 只在最终报告时看一次。
- 早停用训练折内部 10% 的验证集，不使用被评估的那一折。
- “加权准确率”：脚本同时给出 accuracy 和 balanced_acc，组里需要统一口径。
- 若 Windows 下 DataLoader 报错，保持默认 `--workers 0`。
