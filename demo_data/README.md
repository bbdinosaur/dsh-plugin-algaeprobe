# `demo_data/` 随仓内置演示数据包说明

本目录随仓库内置了 **真实公开发表的微流控显微视频、Fiji TrackMate 原生 XML、顶刊标定轨迹 CSV、多工况变温批量实验文件夹** 以及 **20 µm 雨生红球藻物理仿真沙盒**（全部单文件 `< 9 MB`，总体积约 `18 MB`，可直接随 GitHub 仓库克隆或打包分发，无需额外下载大文件）。

所有数据已自动接入软件左侧边栏顶部的 **“内置实测显微视频 / 顶刊实验 / 雨生红球藻演示集”** 下拉框，点击 **`▶ 加载示例`** 即可一键填入对应比例尺（`µm/px`）、帧率（`FPS`）与同批对照并自动输出分析结果。

---

## 目录结构与实验真值对照表

| 子目录 / 文件 | 类型 | 数据来源（开源许可） | 实验物理真值 (Ground Truth) | 推荐演示亮点 |
| :--- | :--- | :--- | :--- | :--- |
| `videos/zhang2026_microfluidic_fluorescence_30fps.mp4` | **实拍视频** (`.mp4`) | Zhang et al., 2026, ScienceDB (`10.57760/sciencedb.019y6`, CC-BY 4.0) | 30 fps 微流控直通道荧光显微视频 (`0.22 µm/px`)，含定向背景流动 | 演示 `2448×2048` 4K 荧光视频在普通无显卡笔记本 CPU 上 **~1.8 秒**自动去背景追迹、输出绿色轨迹叠加预览图并检测微流控流场剪切 |
| `videos/mondal2021_elife_squeezed_H10um.mp4` | **实拍视频** (`.mp4`) | Mondal et al., 2021, *eLife* `10:e67663` (CC-BY 4.0) | 垂直受限平行板高度 **$H = 10.0\,\mu\text{m}$**（藻体被上下壁面挤压受阻打转） | 与下一条 `H=30 µm` 实拍视频对比：直接从二维俯视视频自动追迹并反演出三维高度 **$H \approx 10.4\,\mu\text{m}$** |
| `videos/mondal2021_elife_free_H30um.mp4` | **实拍视频** (`.mp4`) | Mondal et al., 2021, *eLife* `10:e67663` (CC-BY 4.0) | 垂直高度 **$H = 30.0\,\mu\text{m}$**（体相无挤压自由高速游动） | 纯 CPU 自动追迹并识别为体相无挤压饱和区（**$H \approx 33.9\,\mu\text{m}$**） |
| `trackmate_xml/bosc2026_chlamydomonas_trackmate.xml` | **实测轨迹** (`.xml`) | Bosc et al., 2026, Zenodo `19678887` (CC-BY 4.0，截取前 28 条完整轨迹) | Fiji / ImageJ TrackMate 原生 XML（`10.0 fps`, `1.5625 µm/px`，开放玻片无流） | 向习惯使用 ImageJ / Fiji TrackMate 的实验人员演示原生 `.xml` 零转换直接导入 |
| `real_microfluidics_csv/barry2015_jrsi_channel_W370_shear2p5.csv` (+ `noflow_control.csv`) | **实测轨迹** (`.csv`) | Barry et al., 2015, *J. R. Soc. Interface* (Zenodo `5003858`) | 开放微流控直通道宽 **$W = 370.0\,\mu\text{m}$**，泊肃叶剪切率 **$\dot{\gamma} = 2.50\,\text{s}^{-1}$** | 盲测几何与流场反演精度展示：自动对开放流道长度 $D_{\text{maj}}$ 弃权，并精准反演出 **$W \approx 371.6\,\mu\text{m},\;\dot{\gamma} \approx 2.49\,\text{s}^{-1}$** |
| `real_microfluidics_csv/mondal2021_H10um_tight_squeeze.csv` & `mondal2021_H30um_free_chamber.csv` | **实测轨迹** (`.csv`) | Mondal et al., 2021, *eLife* `10:e67663` Fig. 2 标定轨迹 | 垂直高度真值分别为 **$H = 10.0\,\mu\text{m}$** 与 **$H = 30.0\,\mu\text{m}$** | 盲测高度反演分别为 **$9.97\,\mu\text{m}$**（90% CI `[8.36, 11.59]`）与 **$29.70\,\mu\text{m}$** |
| `real_microfluidics_csv/cammann2021_pnas_ellipse_315x126um.csv` | **实测轨迹** (`.csv`) | Cammann et al., 2021, *PNAS* (Zenodo `5497768`, Chamber E) | 封闭椭圆微流控腔室 **$D_{\text{maj}} = 314.7\,\mu\text{m},\; W = 125.7\,\mu\text{m}$**，无流 | 盲测反演封闭微腔长短轴（**$335.8 \times 120.6\,\mu\text{m}$**）及近壁滑行散射模态 |
| `batch_thermal_experiment/`（含 `00_control_25C` + `12.5°C / 25°C / 37.5°C` 共 4 个文件） | **实测批量目录** (`.csv` × 4) | Meier et al., 2022, *Functional Ecology* (Zenodo `7232031`) | 同批次 `25°C` 驯化莱茵衣藻在 `12.5°C`、`25.0°C`、`37.5°C`（急性热休克）下的实测轨迹 | 专门用于演示 **DeepSeek 对话框一句话批量分析整个文件夹** 及 **同批对照解锁绝对温度反演** |
| `haematococcus_sandbox/`（含 `00_control` + `01_step_chip` + `02_loaded_60pg` 共 3 个文件） | **物理仿真沙盒** (`.csv` × 3) | 基于 `20 µm` 游动期雨生红球藻（*H. pluvialis*）生物力学参数生成 | `01_step_chip` 右侧（$x > 30\,\mu\text{m}$）设浅台阶挤压卡死区；`02_loaded_60pg` 模拟高挂药降速 | 专门用于演示实验组关注的 **雨生红球藻 1 秒新批次 LoRA 校准 + 5×5 空间卡死异常定位 + 倒 U 型挂药递送寻优**（注：明确标注为仿真教学沙盒，待实验组实拍雨生红球藻视频后可直接替换接入） |
