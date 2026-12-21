---
name: algaeprobe-wetlab
description: Analyze microalgae microscopy videos (.mp4/.avi/.tif) and TrackMate trajectories (.csv/.xml), invert local microfluidic environments with 90% conformal confidence intervals and 5x5 spatial anomaly heatmaps, calibrate new Haematococcus pluvialis or Chlamydomonas batches, predict 20s effective payload delivery trade-off curves, reverse-recommend swimmer/material parameters, and batch-process entire experiment folders.
---

# AlgaeProbe Wet-Lab Microalgae Analysis & Delivery Design Skill

Use the `algae_*` tool family whenever the user asks to analyze microalgae swimming videos or trajectories, diagnose microfluidic channel anomalies, calibrate a new batch (such as *Haematococcus pluvialis* 雨生红球藻 or *Chlamydomonas reinhardtii* 莱茵衣藻), predict drug/nanoparticle payload delivery, or recommend microalgae size/loading parameters for a target environment.

## Available Tools & Workflow

1. **`algae_extract_video_tracks`**: Extract swimming trajectories (`TRACK_ID, FRAME, POSITION_T, POSITION_X, POSITION_Y`) automatically from `.mp4`, `.avi`, `.mov`, or multi-page `.tif` microscopy videos using pure-CPU background subtraction.
2. **`algae_calibrate_batch`**: Rapidly calibrate a new biological batch (e.g., *Haematococcus pluvialis*, 15–30 µm) using 8–48 control tracks via the 6,141-parameter coupled LoRA adapter (`~1 s` on CPU) and optionally fit empirical `(cargo_load_pg, free_speed_um_s)` measurements.
3. **`algae_probe_environment`**: Run full single-sample kinematic mode decomposition (Run / Tumble / Wall-Gliding / Stall), invert microenvironment parameters (`H, D_maj, W, shear, T_env`) with 90% Split-Conformal intervals and First-Principles Physical Observability (`O_k >= 0.35`), and compute a `5x5` spatial anomaly heatmap.
   - **Important scientific rule**: Absolute temperature `T_env` is observable (`O_T >= 0.35`) ONLY when a same-batch room-temperature control file (`control_file_path`) is supplied; otherwise report the unanchored vigor shift index.
4. **`algae_predict_cargo_delivery`**: Compute the 20 s physical transport Effective Payload Delivery curve `D_eff(m_cargo) = N_inj * m_cargo * P_arrival(m_cargo)` across payload levels to locate the inverted-U optimal cargo load `m_cargo*` and safe loading window. Always note that `D_eff` measures physical microfluidic arrival dose, not intracellular release pharmacokinetics.
5. **`algae_recommend_swimmer_params`**: Given target microfluidic channel constraints (`target_height_um`, `target_width_um`, `target_shear_s_inv`, `target_temperature_c`, `optical_mode`), evaluate a 48-point 3D design grid to recommend maximum safe cell diameter, minimum required base speed, and optimal cargo load per cell.
6. **`algae_batch_analyze_folder`**: Scan an entire experiment directory of videos and CSV/XML track files, auto-pair control recordings, and generate `algaeprobe_batch_summary.csv` and `algaeprobe_batch_report.md`.

Remind the user that all interactive charts and spatial anomaly heatmaps can also be viewed and exported directly in the **🧪 微藻工作台 (AlgaeProbe Studio)** tab inside DeepSeek Harness.
