# 现代计算系统：方法、演进与协同设计

*Modern Computing Systems: Methods, Evolution, and Co-Design* · [XePWang](https://github.com/XePWang)

本仓库先行提供随书研究材料。部分原图的网络再发布条件尚待逐项核实，六版整书、对应的完整 LaTeX 书稿及正式标签暂未发布。公开材料单独编排，可独立使用。

## 复算

[实验说明与输入出处](experiments/README.md) · [自备数据清单](experiments/INPUTS.md)

在仓库根目录运行以下命令。默认的 25 项只使用 Python 标准库，不下载数据。另有 47 项需要选装依赖或准备指定输入。各项的验证方式和已知差异详见实验说明。

```sh
python -B -X utf8 experiments/replay.py --list
python -B -X utf8 experiments/replay.py --jobs 2
```

## 许可明确的论文图表

[六篇论文的 21 份图表与逐件著录](licensed/README.md)保留原刊图号，标注作者和 DOI。原图依各自的 CC BY 4.0 许可提供。保留原图的署名和许可，并不授予使用本书整部汇编的额外权限。

## 书稿沿革

| 作者版本 | 页数 | 内容变化 |
|---|---:|---|
| Ver1.0 | 377 | 总论与四篇十六个专题章 |
| Ver2.0 | 608 | 新增学习模型篇和科学计算工作流，形成五篇二十一章 |
| Ver3.0 | 712 | 扩展理论推导，增补各章、各篇小结 |
| Ver3.1 | 712 | 重整源文件、图源与书目，分离排版模块 |
| Ver3.2 | 726 | 收录《本书序》，修订术语和图版著录 |
| Ver4.0 | 834 | 增补经典模型、图解与实验 |

## 使用条件

本项目采用[自定义源码可用许可](LICENSE)，并非标准 MIT、MITNC 或 OSI 认可的开源协议。作者授予的使用权限禁止把整本书及其衍生物交给 Claude，范围包括但不限于汇编、编排、解说、代码和原创图表。禁止通过第三方工具或代理间接调用，个人使用和内部研究同样适用。

研究讨论与勘误请通过 [Issues](https://github.com/XePWang/ModernComputingSystems/issues) 提交，注明版本、图号或复算命令。
