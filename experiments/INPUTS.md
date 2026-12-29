# 可选输入与出处

在 [optional.json](optional.json) 中按脚本查找 `inputs` 组，再看 [inputs.json](inputs.json) 中该组需要的本地名称和 SHA-256。按上游的许可和访问条件自行取得对应版本，保存时保留原始字节。请将文件放在指定的本地数据根目录下，不要提交至仓库。例如 `cbp` 组在默认路径读取 `.work/inputs/shared/datasets/cbp/sample_int_trace.gz`。

| 输入组 | 对应材料与改名 |
|---|---|
| octopus | [Octopus-CXL-Pod](https://github.com/yuhong-zhong/Octopus-CXL-Pod/tree/a27416fbaacad82c084951d9d026a47f38cda46d/mpd_topo) 的 `octopus_6island_96server.csv` 保存为 `oct.csv` |
| spec、top500 | [SPEC 35592](https://www.spec.org/cpu2017/results/res2023q2/cpu2017-20230409-35592.csv) 保存为 `spec.csv`。[TOP500](https://www.top500.org/lists/top500/2024/11/) 和 [HPCG](https://www.top500.org/lists/hpcg/2024/11/) 的 2024 年 11 月原始页面分别为 `top.html` 和 `cg.html`。网页更新后原字节可能已不可得 |
| warmup | [OOPSLA 2017 归档](https://archive.org/download/softdev_warmup_experiment_artefacts/v0.8/warmup/openbsd1_i7_4790/main/warmup_results_0_8_openbsd1_i7_4790.json.bz2) 保存为 `warmup.json.bz2` |
| cavity、longley、roof | [NIST 矩阵与右端向量](https://math.nist.gov/pub/MatrixMarket2/SPARSKIT/drivcav_old/) 使用 `cavity05.mtx.gz` 与 `cavity05_rhs1.mtx.gz`。[Longley](https://itl.nist.gov/div898/strd/lls/data/Longley.shtml) 的 ASCII 原件保存为 `nist-longley.dat`。[BCSSTK14](https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/bcsstruc2/bcsstk14.mtx.gz) 保持原名 |
| cbp | [CBP 2025](https://github.com/ramisheikh/cbp2025/tree/607496629452740887dc1b90a46834cc90dda1e0) 的整数样本 `sample_int_trace.gz`，保留压缩文件 |
| resnet | [PyTorch Hub 示例图片](https://raw.githubusercontent.com/pytorch/hub/3b54eaafd931b0c0f3ee2df391bb4be7ba6f1ca3/images/dog.jpg) 和 [ResNet-18 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth)，保持原名 |
| smol、tokenizer | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) 的 `config.json`、`tokenizer.json`、`model.safetensors` 依次为 `smol-config.json`、`smol-tokenizer.json`、`smol.safetensors`。`trace_merges.py` 只需第二个文件 |
| zeus | [Zeus NSDI 2023](https://github.com/ml-energy/zeus/tree/9604d1346215f820fb04983cb3df2468f9c873e4/examples/research_reproducibility/zeus_nsdi23/trace) 的训练汇总和 V100 功率汇总，保持原名 |
| io500、ranks、ior、aurora | [IO500 SC23 Aurora 第 688 号提交](https://github.com/IO500/submission-data/tree/f610b34751780cc00af19525c8785b8e81c99f83/Argonne%20National%20Laboratory/Aurora/DAOS/2023/submission-688/results/2023.11.07-03.43.32)，按组选择汇总、IOR 读写统计和逐进程 CSV |
| mooncake、azure | [Mooncake FAST 2025](https://github.com/kvcache-ai/Mooncake/tree/b1092393761008e57985660bc202ee4f01edd161/FAST25-release/traces) 的三个 JSONL 文件名加前缀 `moon-FAST25-release_traces_`。[Azure 2023](https://github.com/Azure/AzurePublicDataset/tree/790921015d50dd6aae7f7e47f39ba0e235ad6b08/data) 中两个 CSV 去掉 `AzureLLMInferenceTrace_` 前缀 |
| tiny | [MLPerf Tiny v1.2](https://github.com/mlcommons/tiny_results_v1.2/tree/cadb362343f559d459e7cdb8748685ba76b9eb23/closed/STMicroelectronics) 的 `systems/NUCLEO_L4R5ZI.json` 改为 `system.json`，另取该板 KWS 的 accuracy、energy、performance 三个目录中各自的 `results.txt`，按所在目录改名 |
| materials | [GNoME 稳定材料](https://storage.googleapis.com/gdm_materials_discovery/gnome_data/stable_materials_summary.csv?generation=1733766213874196)、[外部材料](https://storage.googleapis.com/gdm_materials_discovery/external_data/external_materials_summary.csv?generation=1725385572723387)、[MP 快照](https://storage.googleapis.com/gdm_materials_discovery/external_data/mp_snapshot_summary.csv?generation=1725385573052977) 依次保存为 `stable.csv`、`external.csv`、`mp.csv`。脚本从三份原表抽取 Cu-Zn 子集 |

## 可选软件

清单中标为 `python` 的项目使用标准库。标为 `scientific` 的项目按需配置。下表列出对应参照或脚本的直接依赖版本，未对全部组合做重新安装测试。深度学习任务可用 CPython 3.12 和相应 CPU 构建。

| 脚本 | 直接依赖 |
|---|---|
| `check_vm_times`、`check_cavity_gmres`、`longley_expert_driver` | NumPy 2.1.2、SciPy 1.15.3 |
| `longley_fit` | NumPy 2.1.2 |
| `cxl-overlap-audit` | PyMuPDF 1.28.2 |
| `check_burgers` | NumPy 2.1.2、SciPy 1.15.3、scikit-fem 11.0.0 |
| 第 05 章其余可选项 | torch 2.5.1、torchvision 0.20.1、Pillow 11.0.0 |
| 第 06 章模型任务 | torch 2.5.1、transformers 4.46.3、tokenizers 0.20.3、safetensors 0.5.2 |
