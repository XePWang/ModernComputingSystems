# 《现代计算系统》随书实验

选取 72 个入口，按章号和主题组织。默认的 [25 项](replays.json) 只用 Python 标准库。[另 47 项](optional.json) 单独运行，可根据所读章节选装依赖、准备输入。实验可以独立于排版工程运行。各项使用的原理、图表出处及实验条件见相应章节。

## 立即复算

在包含 `experiments/` 的目录运行。建议 CPython 3.12 或更高版本，保留标准库的 SQLite 模块。请保留断言，勿使用 `-O`。

```sh
python -B -X utf8 experiments/replay.py --list
python -B -X utf8 experiments/replay.py --match 'cg_exact|store_buffering'
python -B -X utf8 experiments/replay.py --jobs 2
```

| 章 | 可直接复算的内容 |
|---|---|
| 01、02、04 | 基准换算、共轭梯度、离散化与 GMRES 轨迹、存储缓冲和栅栏 |
| 05、06、07、08 | 自动微分、ResNet-18 结构与采样曲线、MLA 与 Mamba 的数值分解、前缀接受界、训练开销与 FINN 归一化 |
| 10、11、12 | SGEMM 配对计时、双核同时空闲区间、Cholesky 任务图的工期下界 |
| 13 | 集合通信树验证、MPICH 分块、NPB IS 流量割、NCCL 双树 |
| 15、16、17 | 纠删码分块、检查点重分片、回滚、一致性与 SQLite WAL、资源分配和专家放置 |
| 跨章 | 工作量、能耗、存储及频域计算的公式复核 |

`--match` 按脚本相对路径做正则筛选。`--cwd script` 把各子进程的工作目录切换到脚本处。控制台给出本轮目录 `.work/experiments/logs-*/`。其中 `summary.json` 汇总状态，分项的 `output.txt` 记录输出。另写结果文件的脚本使用 `.work/experiments/章名/问题/脚本名/`，同一项目请勿同时启动两轮。源码、输入与参照 JSON 不会被覆盖。

- `verified` 表示逐字段比较了 JSON。浮点相对容差为 1e-10，绝对容差为 1e-12。个别明确标出的环境字段在 `status.json` 另列。
- `executed` 表示脚本运行成功。脚本中已有的断言仍会执行，入口未另行判定全部控制台输出。
- `mismatch` 表示输出与参照不符。`error` 表示执行出错。这两种状态会使整批返回非零退出码。

## 观测值与复算范围

第 02、05–08、10–13、15、17 章的部分脚本从数值观测或计算证书开始，重算推导、约束或统计量。例如，第 11 章只保留相对时间和空闲标记，第 12 章由 [StarPU 任务图](https://starpu.gitlabpages.inria.fr/market.html) 提取前驱编号及持续时间，第 13 章使用 [ForestColl](https://github.com/liangyuRain/ForestColl/tree/d7bd6a94e443e218aa26f319cbe22c70fe16921f) 对应的 MI250 拓扑参数和生成树证书检查连通性、链路负载和割容量。第 15 章按已记录的文件大小和读取区间枚举分片界限，另从头执行 SQLite 事务，检查写前日志的帧校验和以及截断后可见的行。SQLite 的版本和编译选项可能影响页布局。

复算这些观测值不需要重新训练模型或重做硬件测量。这里不分发上游模型权重、图片、论文、数据库、原始日志或第三方实现。保留的图片相关数字记录只供核验计算，画图入口 `plot_margin_path.py` 输出 TikZ 源码。

## 自选实验

从 [输入说明](INPUTS.md) 中选择项目，在本地准备获准使用的数据。`--data` 指向 [输入清单](inputs.json) 所列相对路径的共同根目录，默认是仓库根的 `.work/inputs/`。启动前按筛选结果检查文件是否齐全及 SHA-256 是否匹配。入口不负责下载，也不会搜索其他目录补齐缺失输入。

```sh
python -B -X utf8 experiments/replay.py --optional --list
python -B -X utf8 experiments/replay.py --optional --match 'cbp_trace' --data .work/inputs
python -B -X utf8 experiments/replay.py --optional --match 'check_burgers'
```

最后一项只需 NumPy、SciPy 和 scikit-fem，网格和初值由程序生成。其余可选项的环境见 [输入说明](INPUTS.md)。如果科学计算依赖安装在另一个环境中，可通过 `--scientific` 传入该环境的 Python 可执行文件绝对路径。已启用离线模式，Python 审计钩子会拒绝网络连接及越界文件写入。请仅运行可信的脚本和解释器。

## 核验记录

在 Windows x64、CPython 3.14.7、SQLite 3.53.2 环境下，从根目录和各脚本目录各运行一次默认清单。每轮 25 项均通过，其中 5 项逐字段对照，20 项执行成功。

可选清单另用本地已有输入测试 38 项，8 项逐字段对照通过，28 项执行成功，2 项有差异。第 05 章测试使用 CPython 3.12.13、PyTorch 2.5.1 CPU、TorchVision 0.20.1 CPU、Pillow 11.3.0。参照使用 Pillow 11.0.0。`check_norm.py` 只有版本字段不同，`check_block.py` 另有三个输入梯度的绝对差约 1.16×10⁻¹⁰。保留原参照及阈值。

本次未复跑的 9 项为 `check_vm_times`、`check_cavity_gmres`、`longley_expert_driver`、`check_burgers`、`check_attention_vjp`、`check_prefix`、`check_prefix_native`、`check_pretrained`、`check_phase_hull`。上游链接来自书中对应版本，在线可用性未经此次离线测试核实。
