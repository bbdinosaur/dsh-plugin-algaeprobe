# AlgaeProbe Studio (`dsh-plugin-algaeprobe`)

**面向实验组的跨平台（Windows / macOS）微藻微流控环境反演、局部异常热力图与载药递送设计软件及 DeepSeek Harness 插件**

- **GitHub 线上仓库**：https://github.com/bbdinosaur/dsh-plugin-algaeprobe （实验组免 Git 一键下载压缩包：[点击下载 main.zip](https://github.com/bbdinosaur/dsh-plugin-algaeprobe/archive/refs/heads/main.zip)）

- **普通无显卡笔记本友好（纯 CPU 极速推理）**：模型权重仅 **`7.97 MB`**（143 万参数），自动安装纯 CPU 精简版 PyTorch（约 150–210 MB，避开数 GB 的 CUDA 显卡包）。单样品轨迹反演耗时 **`< 0.1 秒`**，1080p/4K 显微镜 `.mp4` 视频自动追迹耗时 **`0.7–1.9 秒`**，20 s 有效递送量倒 U 曲线与 48 组三维反向参数推荐耗时 **`~2.2 秒`**；闲置 10 分钟自动释放内存（平时 `0%` CPU 占用）。
- **开箱自带 10 组真实顶刊显微视频与实验演示包（`demo_data/`）**：无需实验组先准备数据，打开软件下拉框即可一键体验 **3 段真实显微镜 `.mp4` 实拍视频**（*eLife* 2021、*ScienceDB* 2026）、**真实 Fiji TrackMate `.xml`**、**顶刊微流控实测轨迹 `.csv`**（*PNAS* 2021、*JRSI* 2015、*Func. Ecol.* 2022）及 **20 µm 雨生红球藻全流程教学沙盒**。
- **三种零门槛使用方式**：
  1. **DeepSeek 页面可视化点选**：在 `dsh web` 顶栏打开 **`🧪 微藻工作台`** 标签页（或点击右下角悬浮按钮），零代码完成视频上传、微环境反演、5×5 空间异常定位、有效递送量寻优与反向参数推荐。
  2. **DeepSeek 对话批量处理**：插件自动向 DeepSeek 注册 6 个原生工具（`algae_*`），在聊天框用中文吩咐一句话即可批量跑完整个实验文件夹并导出 CSV 总表与 Markdown 报告。
  3. **无 `dsh` 独立双击软件模式**：即使实验组电脑未安装 DeepSeek Harness，双击 `start_windows.bat`（Windows）或 `start_mac.command`（macOS）即可直接在浏览器弹出同款完整可视化工作台。

---

## 一、 快速安装与启动（Windows & macOS 通用）

> 前置环境：电脑装有 **Python 3.10+**（独立双击模式仅需 Python；若挂载到 DeepSeek Harness 还需已安装 **Node.js 20+** 与 **`dsh`**，无需安装 `pnpm`）。

先获取仓库（命令行克隆，或直接下载上方 `main.zip` 解压）：
```bash
git clone https://github.com/bbdinosaur/dsh-plugin-algaeprobe.git
cd dsh-plugin-algaeprobe
```

### 方式 A：装入 DeepSeek Harness (`dsh`) 页面 + 对话批处理同时使用（推荐）
- **Windows**：双击运行 `install_dsh_windows.bat`
- **macOS**：双击运行 `install_dsh_mac.command`（或在终端执行 `npm run setup:python && npm run install:dsh`）

安装后启动 DeepSeek Harness：
```bash
dsh web
```
- **可视化界面**：点击会话顶栏 **`🧪 微藻工作台`** 标签页，或点击页面右下角 **`🧪 微藻工作台 (AlgaeProbe)`** 悬浮按钮；
- **AI 批量分析**：直接在 DeepSeek 聊天框输入自然语言指令（见下方第三节现成演示提示词）。

### 方式 B：普通电脑独立可视化软件模式（无需安装 `dsh`）
- **Windows**：双击 `start_windows.bat`
- **macOS**：双击 `start_mac.command`

首次双击会自动配置轻量纯 CPU 环境并自动打开浏览器访问 `http://127.0.0.1:18765`。

---

## 二、 随仓自带的现成演示数据集清单（`demo_data/`）

仓库内 `demo_data/` 目录已内置 **10 组**整理好且经过物理单位校验的演示数据（单文件全部 `< 9 MB`，总大小约 `18 MB`，详见 `demo_data/README.md`）。在软件左上角 **“内置实测显微视频 / 顶刊实验 / 雨生红球藻演示集”** 下拉框中点选任意一项即可一键加载并自动分析：

| 下拉框序号与名称 | 文件路径 (`demo_data/...`) | 数据来源与性质 | 真实物理真值 (Ground Truth) | 纯 CPU 实测输出参考 |
| :--- | :--- | :--- | :--- | :--- |
| **1. [实测 CSV · JRSI 2015]** 莱茵衣藻微流控剪切流道 | `real_microfluidics_csv/barry2015_jrsi_channel_W370_shear2p5.csv` | Barry et al., *JRSI* 2015 **真实湿实验** | 开放直通道宽 **$W = 370.0\,\mu\text{m}$**，剪切率 **$\dot{\gamma} = 2.50\,\text{s}^{-1}$** | 自动识别开放流道（对长度 $D_{\text{maj}}$ 弃权），反演 **$W = 371.6\,\mu\text{m},\;\dot{\gamma} = 2.49\,\text{s}^{-1}$**（`70 ms`） |
| **2. [雨生红球藻沙盒 · 20 µm]** 局部台阶受阻芯片 + 对照 | `haematococcus_sandbox/01_haematococcus_step_chip_right_stall.csv` | `20 µm` 游动期雨生红球藻 **物理仿真沙盒** | 右侧 $x > 30\,\mu\text{m}$ 存在局部浅台阶挤压受阻区，配 `22°C` 同批对照 | **5×5 空间异常热力图**自动框出右侧局部降速/卡死异常区，用于演示红球藻校准与材料设计全套流程 |
| **3. [实拍视频 MP4 · ScienceDB 2026]** 微流控荧光流道视频 | `videos/zhang2026_microfluidic_fluorescence_30fps.mp4` | Zhang et al., *ScienceDB* 2026 **实拍 4K 荧光视频** | `2448×2048`, `30 fps` 微流控通道荧光微藻流动游动视频 | 纯 CPU **~1.8 秒**自动提取 25 段轨迹、生成绿色追踪叠加预览图并检出微流控流动剪切（$\dot{\gamma} \approx 0.50\,\text{s}^{-1}$） |
| **4. [实拍视频 MP4 · eLife 2021]** 10 µm 窄缝强挤压视频 | `videos/mondal2021_elife_squeezed_H10um.mp4` | Mondal et al., *eLife* 2021 **实拍相差显微视频** | 平行板垂直高度 **$H = 10.0\,\mu\text{m}$**（藻体被上下壁面挤压受阻） | 纯 CPU **~0.75 秒**从原始 `.mp4` 视频自动追迹并反演出三维高度 **$H = 10.37\,\mu\text{m}$** |
| **5. [实拍视频 MP4 · eLife 2021]** 30 µm 微腔自由游动视频 | `videos/mondal2021_elife_free_H30um.mp4` | Mondal et al., *eLife* 2021 **实拍相差显微视频** | 平行板垂直高度 **$H = 30.0\,\mu\text{m}$**（体相无挤压自由游动） | 纯 CPU 自动提取百余段轨迹，识别为体相无挤压饱和区（**$H = 33.86\,\mu\text{m}$**） |
| **6. [实测 XML · Zenodo 2026]** Fiji TrackMate 原生轨迹 | `trackmate_xml/bosc2026_chlamydomonas_trackmate.xml` | Bosc et al., *Zenodo* 2026 **实测 TrackMate XML** | ImageJ / Fiji TrackMate 导出的原始像素坐标 XML（`10 fps`, `1.5625 µm/px`） | 演示实验组常用 Fiji TrackMate `.xml` 文件零格式转换直接读取分析（`61 ms`） |
| **7. [实测 CSV · eLife 2021]** 窄缝受限标定轨迹 ($H=10\,\mu\text{m}$) | `real_microfluidics_csv/mondal2021_H10um_tight_squeeze.csv` | Mondal et al., *eLife* 2021 **真实湿实验** | 垂直高度 **$H = 10.0\,\mu\text{m}$**，无侧壁，无流 | 反演 **$H = 9.97\,\mu\text{m}$**（90% 保形区间 `[8.36, 11.59] µm`，`62 ms`） |
| **8. [实测 CSV · eLife 2021]** 自由微腔标定轨迹 ($H=30\,\mu\text{m}$) | `real_microfluidics_csv/mondal2021_H30um_free_chamber.csv` | Mondal et al., *eLife* 2021 **真实湿实验** | 垂直高度 **$H = 30.0\,\mu\text{m}$**，自由高速游动（`~99 µm/s`） | 反演 **$H = 29.70\,\mu\text{m}$**（`75 ms`） |
| **9. [实测 CSV · PNAS 2021]** 封闭椭圆微腔碰壁滑行 | `real_microfluidics_csv/cammann2021_pnas_ellipse_315x126um.csv` | Cammann et al., *PNAS* 2021 **真实湿实验** | 封闭椭圆微腔 **$D_{\text{maj}} = 314.7\,\mu\text{m},\; W = 125.7\,\mu\text{m}$** | 盲测几何反演 **$D_{\text{maj}} = 335.8\,\mu\text{m},\; W = 120.6\,\mu\text{m}$**（`58 ms`） |
| **10. [实测 CSV · Func.Ecol. 2022]** 37.5°C 热休克 + 对照测温 | `batch_thermal_experiment/03_sample_heatshock_37p5C.csv` | Meier et al., *Func. Ecol.* 2022 **真实湿实验** | 急性热休克 **$T = 37.5^\circ\text{C}$**（配同批 `25°C` 对照孔） | 自动通过同批对照解锁温度门控，反演 **$T = 35.39^\circ\text{C}$**（无对照时严格拒绝盲猜温度） |

---

## 三、 给实验组现场演示的 3 分钟推荐流程

1. **第一步：演示“直接拖入真实显微镜 `.mp4` 视频测三维高度”（约 30 秒）**
   - 在左上角示例下拉框依次切换 **第 4 项（*eLife* 10 µm 窄缝挤压实拍视频）** 与 **第 5 项（*eLife* 30 µm 自由游动实拍视频）**（或 **第 3 项 ScienceDB 微流控荧光视频**）。
   - 页面在 1 秒内直接展示视频首帧 + 自动追踪出的彩色质心轨迹叠加图、四模态占比，以及从俯视二维画面反演出的垂直通道高度（`10.37 µm` vs `33.86 µm`）与 90% 可信区间。
2. **第二步：演示“局部哪个区域存在异常 + 雨生红球藻挂药材料设计”（约 90 秒）**
   - 在左上角下拉框选择 **第 2 项（雨生红球藻 20 µm 局部受限台阶芯片沙盒）**，查看 **5×5 局部空间分布与异常定位图** 如何自动标红右侧挤压受阻区。
   - 点击上方 **`💊 有效载荷递送量预测`** 标签页 → 点击 **`推演有效载荷递送量曲线`**，2 秒内画出“单藻挂药越多带药越多，但超过临界值后沉降与挤压卡死导致到达率暴跌”的 **倒 U 型最优挂药峰值曲线**。
   - 点击上方 **`🎯 反向推荐微藻参数`** 标签页 → 输入目标通道最窄高度（如 `22 µm`）、宽度与黏度倍率，2 秒内给出中文实验方案建议（最大安全裸藻粒径、最低基础游速、最优单藻挂药量 `pg/cell` 及帕累托表）。
   - 点击上方 **`⚡ 新批次红球藻快速校准`** 标签页 → 填入实测 `挂药量:游速` 标定点（如 `0:58, 40:44, 90:22`），1 秒完成新批次 LoRA 校准并保存为永久批次档案。
3. **第三步：演示“让 DeepSeek 一句话批量处理整个实验文件夹”（约 40 秒）**
   - 回到 `dsh web` 聊天对话框，直接复制粘贴以下任意一句发送给 DeepSeek：
     > **批量处理真实变温实验目录示例**：
     > `请调用微藻批量分析工具，帮我分析本插件目录下 demo_data/batch_thermal_experiment 文件夹里的全部实验轨迹文件（莱茵衣藻预设，以 00_control_25C_room_temp.csv 作为同批对照），汇总各样品的游速、运动模态、反演温度和异常诊断。`
   - 或测试雨生红球藻整批文件夹 + 反向参数设计：
     > `请帮我批量分析 demo_data/haematococcus_sandbox 文件夹里的所有雨生红球藻数据；另外如果我们的微流控芯片最窄处高度只有 24 µm、宽 120 µm、剪切率 0.5 s⁻¹，请调用反向推荐工具告诉我这批雨生红球藻的粒径上限和最优单藻挂药量。`

---

## 四、 核心功能模块与科学边界说明

| 功能模块 | 输入参数 | 输出结果与严格科学边界 |
| :--- | :--- | :--- |
| **1. 视频自动追迹 & 四模态分解** | `.mp4/.avi/.mov/.tif` 视频或 `TrackMate CSV/XML`、比例尺 (`µm/px`)、帧率 (`FPS`) | 纯 CPU 中值背景差分 + 卡尔曼/匈牙利追踪提取质心轨迹；输出直行、急转、近壁滑行、受阻停滞四模态占比与 `(速度, 角速度)` 相图。 |
| **2. 微环境反演 & 5×5 空间异常图** | 轨迹/视频 + 可选**同批室温对照** + 可选已知宽度 $W$ | 输出高度 $H$、宽度 $W$、剪切率 $\dot{\gamma}$、对照锚定温度 $T_{\mathrm{env}}$ 及 **90% 保形可信区间**；无同批室温对照时严格拒绝盲猜绝对温度（防止把挂药降速或藻株老化误判成温度异常），改报未锚定活力偏移指数。 |
| **3. 有效载荷递送量预测** | 裸藻粒径 $d_{\mathrm{cell}}$、投加数 $N_{\mathrm{inj}}$、挂药扫描上限、芯片几何与光导引 | 并行推演 20 s 输运过程，绘制 $D_{\mathrm{eff}}(m) = N_{\mathrm{inj}} \cdot m \cdot \hat{P}_{\mathrm{arr}}(m)$ 倒 U 型权衡曲线并给出最优单藻负载 $m^*$（**明确边界**：仅预测微流控物理输运到达剂量，不含胞内药物释放与体内药代动力学）。 |
| **4. 目标环境反向推荐微藻参数** | 目标通道 $(H, W, \dot{\gamma}, T)$、光导引模式、定性介质黏度倍率 $\mu/\mu_w$ | 48 组三维参数帕累托寻优，输出最大安全裸藻粒径、最低自由游速与推荐挂药量（**明确边界**：黏度倍率用于牛顿流体等效阻力敏感性预筛；复杂生物黏液的非牛顿黏弹性需配合实测对照视频校准）。 |
| **5. 新批次雨生红球藻快速校准** | 新批次对照视频/轨迹（8–48 条）+ 可选玻片实测 `挂药量:游速` 点 | CPU 上 ~1 秒完成 6,141 参数耦合 LoRA 微调与经验挂药曲线拟合（$R^2$ 实时显示），保存为本地档案供页面与 DeepSeek 批处理共享复用。 |

### 注册的 6 个 DeepSeek Agent 原生工具
1. `algae_extract_video_tracks`：显微镜视频纯 CPU 自动质心检测与轨迹追踪导出 CSV
2. `algae_calibrate_batch`：新批次雨生红球藻 / 莱茵衣藻 6,141 参数耦合 LoRA 快速校准
3. `algae_probe_environment`：单样品四模态分析、微环境反演（含 90% 保形区间）与 5×5 空间异常检测
4. `algae_predict_cargo_delivery`：20 s 微流控物理输运有效载荷递送量倒 U 型峰值寻优
5. `algae_recommend_swimmer_params`：目标微流控环境反向推荐微藻粒径、游速与挂药参数
6. `algae_batch_analyze_folder`：整文件夹视频/轨迹批量分析并自动导出 `algaeprobe_batch_summary.csv` 与 `algaeprobe_batch_report.md`

---

## 五、 分发给实验组与后续版本同步指南

- **直接发给实验组**：把线上仓库链接 https://github.com/bbdinosaur/dsh-plugin-algaeprobe 发给实验组即可。不熟悉 Git 的实验人员可直接点击页面右上角绿色 **`Code -> Download ZIP`**（或直链 https://github.com/bbdinosaur/dsh-plugin-algaeprobe/archive/refs/heads/main.zip ）下载解压，Windows 双击 `start_windows.bat` / `install_dsh_windows.bat`，Mac 双击 `start_mac.command` / `install_dsh_mac.command`，即可直接用内置的 10 组实拍视频和实验数据上手体验。
- **后续更新推送**：全部单文件均 `< 9 MB`（总体积 ~26 MB，无需配置 Git LFS），修改后直接 `git push` 即可同步到线上仓库。
