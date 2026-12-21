# AlgaeProbe Studio (`dsh-plugin-algaeprobe`)

**面向实验组的跨平台（Windows / macOS）微藻微流控环境反演、局部异常热力图与载药递送设计插件（基于 DeepSeek Harness）**

- **轻薄本零显卡友好**：模型权重仅 **`7.97 MB`**（143 万参数），默认安装纯 CPU 精简版 PyTorch（避开数 GB 的 CUDA 驱动），单视野反演耗时 **`< 0.15 秒`**，20 s 有效递送量曲线与 48 组反向参数寻优采用张量 Batch 向量化并行，纯 CPU 耗时仅 **`~2.2 秒`**；超过 10 分钟无操作自动释放内存（平时 `0%` CPU 占用）。
- **双模式无缝协同**：
  1. **页面零代码可视化点选**：在 DeepSeek Harness 会话顶栏打开 **`🧪 微藻工作台`** 标签页（或点击右下角悬浮按钮），直接拖入显微镜视频（`.mp4/.avi/.tif`）或标准轨迹（`TrackMate CSV/XML`），填粒径和负载量，一键输出运动分析图、5×5 局部环境空间异常分布图、带 **90% 保形可信区间**的反演表、有效载荷递送量倒 U 型峰值曲线及反向参数推荐报告。
  2. **DeepSeek 对话批量处理**：插件自动向 DeepSeek Harness 注册 6 个批量工具（`algae_*`），在聊天框用自然语言即可一次性分析整个实验文件夹的几十个视频/CSV 并导出对比总表。
  3. **独立双击运行兜底**：即使电脑未安装 DeepSeek Harness，双击 `start_windows.bat`（Windows）或 `start_mac.command`（Mac）也能直接在浏览器打开同款可视化工作台。

---

## 一、 快速安装（Windows & macOS 通用）

### 方式 A：作为 DeepSeek Harness (`dsh`) 插件使用（推荐）
- **Windows**：双击运行 `install_dsh_windows.bat`
- **macOS**：双击运行 `install_dsh_mac.command`（或终端执行 `npm run setup:python && npm run install:dsh`）

安装完成后启动：
```bash
dsh web
```
在打开的页面中：
- 点击顶栏 **`🧪 微藻工作台`**（或右下角 **`🧪 微藻工作台 (AlgaeProbe)`** 按钮）进入可视化交互页面；
- 或直接在聊天框对 DeepSeek 说：
  > `帮我把 D:\实验数据\20261221_雨生红球藻挂药组 下面所有视频按 control.mp4 做同批校准，批量反演局部微环境并生成对比汇总表。`

### 方式 B：无 `dsh` 环境独立双击启动
- **Windows**：双击 `start_windows.bat`
- **macOS**：双击 `start_mac.command`
程序将自动在浏览器打开 `http://127.0.0.1:18765`。

---

## 二、 核心功能与科学边界说明

| 功能模块 | 输入参数 | 输出结果与科学边界 |
| :--- | :--- | :--- |
| **1. 视频自动追迹 & 四模态分解** | `.mp4/.avi/.tif` 视频或 `TrackMate CSV/XML`、比例尺 (`µm/px`)、帧率 | 纯 CPU 背景差分提取亚像素质心轨迹；输出直行、急转、贴壁滑行、受阻停滞四模态占比与相图。 |
| **2. 微环境反演 & 5×5 空间异常图** | 轨迹/视频 + 可选**同批室温对照** + 可选已知宽度 $W$ | 输出高度 $H$、宽度 $W$、剪切率 $\dot{\gamma}$、对照锚定温度 $T_{\mathrm{env}}$ 及 **90% 保形可信范围**；自动定位局部卡死或高剪切异常网格（无同批对照时自动拒绝盲猜温度并改报活力偏移指数）。 |
| **3. 有效载荷递送量预测** | 藻体裸粒径 $d_{\mathrm{cell}}$、投加数 $N_{\mathrm{inj}}$、挂药扫描上限、芯片结构 | 并行推演 20 s 物理输运过程，绘制 $D_{\mathrm{eff}}(m) = N_{\mathrm{inj}} \cdot m \cdot \hat{P}_{\mathrm{arr}}(m)$ 倒 U 型权衡曲线，定位最优单藻负载 $m^*$（注：仅预测微流控物理输运到达剂量，不含体内药代动力学）。 |
| **4. 目标环境反向推荐微藻参数** | 目标通道 $(H, W, \dot{\gamma}, T)$、光导引模式、可选等效黏度倍率 | 48 组三维网格帕累托寻优，直接给出建议最大裸藻粒径、最低基础游速与推荐挂药量。 |
| **5. 新批次雨生红球藻快速校准** | 新批次对照视频/轨迹（16–48 条）+ 可选实测 `负载-游速` 点 | 1–2 秒完成 6,141 参数耦合 LoRA 微调与挂药阻尼拟合，保存为批次档案供后续一键复用。 |

---

## 三、 注册的 DeepSeek Agent 工具清单

1. `algae_extract_video_tracks`：显微镜视频自动质心检测与轨迹追踪导出 CSV
2. `algae_calibrate_batch`：新批次雨生红球藻 / 衣藻耦合 LoRA 快速校准
3. `algae_probe_environment`：单样品运动学分析、微环境反演（含 90% 保形区间）与 5×5 局部空间异常检测
4. `algae_predict_cargo_delivery`：20 s 微流控有效载荷递送量倒 U 型峰值寻优
5. `algae_recommend_swimmer_params`：目标微环境反向推荐微藻粒径、游速与挂药参数
6. `algae_batch_analyze_folder`：整文件夹批量分析并导出 `algaeprobe_batch_summary.csv` 与 `algaeprobe_batch_report.md`
