window.__ModuleLoader__.load({
  id: "dsh-plugin-algaeprobe",
  factory: (require) => {
    const module = { exports: {} };
    const exports = module.exports;
    Object.defineProperty(exports, Symbol.toStringTag, { value: "Module" });

    const React = require("react");
    const h = React.createElement;
    const { useState, useEffect, useCallback } = React;

    const MODE_COLORS = ["#1B4965", "#C85A32", "#2A9D8F", "#D98B2B"];

    async function callStudioApi(subPath, options = {}) {
      // Try same-origin DSH host proxy `/api/algaeprobe/...` first; fall back to local Python sidecar `127.0.0.1:18765/api/...`
      const endpoints = [`/api/algaeprobe${subPath}`, `http://127.0.0.1:18765/api${subPath}`];
      let lastErr = null;
      for (const url of endpoints) {
        try {
          const res = await fetch(url, options);
          const text = await res.text();
          let data;
          try {
            data = JSON.parse(text);
          } catch {
            continue;
          }
          if (!res.ok) {
            throw new Error(data.detail || `HTTP ${res.status}`);
          }
          return data;
        } catch (err) {
          lastErr = err;
        }
      }
      throw lastErr || new Error("无法连接 AlgaeProbe 本地推理引擎");
    }

    const S = {
      root: {
        display: "flex",
        flexDirection: "column",
        height: "100%",
        width: "100%",
        overflow: "auto",
        background: "#F8FAFC",
        color: "#0F172A",
        fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif',
        fontSize: "13px",
      },
      header: {
        background: "#1B4965",
        color: "#FFFFFF",
        padding: "10px 16px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        flexWrap: "wrap",
        gap: "8px",
      },
      body: {
        display: "grid",
        gridTemplateColumns: "310px 1fr",
        flex: 1,
        minHeight: 0,
      },
      sidebar: {
        background: "#FFFFFF",
        borderRight: "1px solid #E2E8F0",
        padding: "14px",
        display: "flex",
        flexDirection: "column",
        gap: "12px",
        overflowY: "auto",
      },
      main: {
        padding: "14px 18px",
        display: "flex",
        flexDirection: "column",
        gap: "14px",
        overflowY: "auto",
      },
      card: {
        background: "#FFFFFF",
        border: "1px solid #E2E8F0",
        borderRadius: "9px",
        padding: "13px 15px",
        boxShadow: "0 1px 2px rgba(15,23,42,0.03)",
      },
      input: {
        width: "100%",
        padding: "5px 8px",
        border: "1px solid #CBD5E1",
        borderRadius: "6px",
        fontSize: "12.5px",
        background: "#FFFFFF",
        color: "#0F172A",
      },
      label: {
        display: "block",
        fontSize: "11.5px",
        color: "#475569",
        fontWeight: 600,
        marginBottom: "3px",
      },
      btnPrimary: {
        padding: "7px 12px",
        borderRadius: "6px",
        border: "none",
        background: "#1B4965",
        color: "#FFFFFF",
        fontWeight: 600,
        fontSize: "12.5px",
        cursor: "pointer",
      },
      btnOutline: {
        padding: "6px 10px",
        borderRadius: "6px",
        border: "1px solid #CBD5E1",
        background: "#FFFFFF",
        color: "#0F172A",
        fontWeight: 500,
        fontSize: "12px",
        cursor: "pointer",
      },
      kpiGrid: {
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(138px, 1fr))",
        gap: "9px",
      },
      kpi: {
        background: "#F8FAFC",
        border: "1px solid #E2E8F0",
        borderRadius: "8px",
        padding: "8px 11px",
      },
      grid2: {
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))",
        gap: "12px",
      },
    };

    function TrajectorySvg({ trajectories, bounds }) {
      const [x0, y0, x1, y1] = bounds || [-150, -150, 150, 150];
      const W = 400, H = 250, pad = 24;
      const sx = (x) => pad + ((x - x0) / Math.max(x1 - x0, 1e-3)) * (W - 2 * pad);
      const sy = (y) => H - pad - ((y - y0) / Math.max(y1 - y0, 1e-3)) * (H - 2 * pad);
      return h(
        "svg",
        { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto" } },
        h("rect", { x: pad, y: pad, width: W - 2 * pad, height: H - 2 * pad, fill: "#F8FAFC", stroke: "#CBD5E1" }),
        (trajectories || []).map((tr) => {
          const d = tr.xy.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
          const last = tr.xy[tr.xy.length - 1] || [0, 0];
          const col = MODE_COLORS[tr.dominant_mode] || "#1B4965";
          return h(
            "g",
            { key: tr.id },
            h("path", { d, fill: "none", stroke: col, strokeWidth: 1.6, opacity: 0.85 }),
            h("circle", { cx: sx(last[0]), cy: sy(last[1]), r: 2.5, fill: col })
          );
        }),
        h("text", { x: pad, y: H - 5, fontSize: 10, fill: "#64748B" }, `x: [${x0}, ${x1}] µm`),
        h("text", { x: W - pad, y: H - 5, fontSize: 10, fill: "#64748B", textAnchor: "end" }, `y: [${y0}, ${y1}] µm`)
      );
    }

    function SpatialHeatmapSvg({ spatialMap, field }) {
      if (!spatialMap || !spatialMap[field]) return null;
      const mat = spatialMap[field];
      const G = spatialMap.grid_size || mat.length;
      const flat = mat.flat();
      const mn = Math.min(...flat);
      const mx = Math.max(...flat, mn + 1e-4);
      const W = 400, H = 250, pad = 24;
      const cw = (W - 2 * pad) / G;
      const ch = (H - 2 * pad) / G;
      const [x0, y0, x1, y1] = spatialMap.bounds_xy_um;
      const rects = [];
      for (let r = 0; r < G; r++) {
        for (let c = 0; c < G; c++) {
          const val = mat[r][c];
          const t = (val - mn) / (mx - mn);
          const warn = field === "stall_fraction" || field === "shear_s_inv";
          const fill = warn
            ? `rgb(${Math.round(241 - 41 * t)}, ${Math.round(245 - 155 * t)}, ${Math.round(249 - 199 * t)})`
            : `rgb(${Math.round(240 - 213 * t)}, ${Math.round(249 - 176 * t)}, ${Math.round(255 - 154 * t)})`;
          const x = pad + c * cw;
          const y = H - pad - (r + 1) * ch;
          rects.push(
            h("rect", { key: `r_${r}_${c}`, x, y, width: cw, height: ch, fill, stroke: "#FFFFFF", strokeWidth: 1.5 }),
            h(
              "text",
              {
                key: `t_${r}_${c}`,
                x: x + cw / 2,
                y: y + ch / 2 + 4,
                fontSize: 10.5,
                fontWeight: 600,
                fill: t > 0.62 ? "#FFFFFF" : "#0F172A",
                textAnchor: "middle",
              },
              Number(val).toFixed(field === "stall_fraction" ? 2 : 1)
            )
          );
        }
      }
      return h(
        "svg",
        { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto" } },
        ...rects,
        h("text", { x: pad, y: H - 5, fontSize: 10, fill: "#64748B" }, `x: ${x0} → ${x1} µm`),
        h("text", { x: W - pad, y: H - 5, fontSize: 10, fill: "#64748B", textAnchor: "end" }, `y: ${y0} → ${y1} µm`)
      );
    }

    function DeliveryCurveSvg({ curve, optimalLoad }) {
      if (!curve || curve.length === 0) return null;
      const W = 520, H = 225, padL = 44, padR = 44, padT = 18, padB = 32;
      const maxM = Math.max(...curve.map((c) => c.cargo_load_pg), 1);
      const maxD = Math.max(...curve.map((c) => c.effective_delivery_ng), 0.01);
      const sx = (m) => padL + (m / maxM) * (W - padL - padR);
      const syD = (d) => H - padB - (d / maxD) * (H - padT - padB);
      const syA = (a) => H - padB - (a / 100.0) * (H - padT - padB);
      const pD = curve.map((c, i) => `${i === 0 ? "M" : "L"}${sx(c.cargo_load_pg).toFixed(1)},${syD(c.effective_delivery_ng).toFixed(1)}`).join(" ");
      const pA = curve.map((c, i) => `${i === 0 ? "M" : "L"}${sx(c.cargo_load_pg).toFixed(1)},${syA(c.arrival_rate_pct).toFixed(1)}`).join(" ");
      const pT = curve.map((c, i) => `${i === 0 ? "M" : "L"}${sx(c.cargo_load_pg).toFixed(1)},${syA(c.persistent_trap_pct).toFixed(1)}`).join(" ");

      return h(
        "svg",
        { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto" } },
        h("rect", { x: padL, y: padT, width: W - padL - padR, height: H - padT - padB, fill: "#F8FAFC", stroke: "#CBD5E1" }),
        h("line", { x1: sx(optimalLoad), y1: padT, x2: sx(optimalLoad), y2: H - padB, stroke: "#2A9D8F", strokeDasharray: "4,3", strokeWidth: 1.5 }),
        h("path", { d: pA, fill: "none", stroke: "#1B4965", strokeWidth: 2 }),
        h("path", { d: pT, fill: "none", stroke: "#D98B2B", strokeWidth: 1.5, strokeDasharray: "3,3" }),
        h("path", { d: pD, fill: "none", stroke: "#C85A32", strokeWidth: 2.5 }),
        curve.map((c, idx) =>
          h("circle", { key: idx, cx: sx(c.cargo_load_pg), cy: syD(c.effective_delivery_ng), r: 3.3, fill: "#C85A32" })
        ),
        h("text", { x: W / 2, y: H - 6, fontSize: 10.5, fill: "#334155", textAnchor: "middle" }, `单藻负载量 m_cargo (0 → ${maxM} pg/cell)`),
        h("text", { x: 12, y: H / 2, fontSize: 10, fill: "#C85A32", fontWeight: 600, transform: `rotate(-90 12 ${H / 2})`, textAnchor: "middle" }, `有效递送量 D_eff (0→${maxD.toFixed(1)} ng)`),
        h("text", { x: W - 10, y: H / 2, fontSize: 10, fill: "#1B4965", fontWeight: 600, transform: `rotate(90 ${W - 10} ${H / 2})`, textAnchor: "middle" }, "到达率(蓝) / 卡死率(橙) %")
      );
    }

    function AlgaeProbeStudioWorkspace({ onClose }) {
      const [activeTab, setActiveTab] = useState("probe");
      const [presetsInfo, setPresetsInfo] = useState(null);
      const [statusMsg, setStatusMsg] = useState("正在连接本地 CPU 引擎...");
      const [busy, setBusy] = useState(false);

      // Shared sidebar inputs
      const [filePath, setFilePath] = useState("");
      const [ctrlFilePath, setCtrlFilePath] = useState("");
      const [species, setSpecies] = useState("haematococcus_motile");
      const [profileId, setProfileId] = useState("default_pretrained");
      const [cellDiam, setCellDiam] = useState(20.0);
      const [cargoLoad, setCargoLoad] = useState(25.0);
      const [pixelSize, setPixelSize] = useState(1.0);
      const [fps, setFps] = useState(20.0);
      const [knownWidth, setKnownWidth] = useState("");

      // Tab 1 state
      const [probeRes, setProbeRes] = useState(null);
      const [heatField, setHeatField] = useState("stall_fraction");

      // Tab 2 state
      const [delChip, setDelChip] = useState("straight_stenosis");
      const [delH, setDelH] = useState(32.0);
      const [delHSten, setDelHSten] = useState(22.0);
      const [delOpt, setDelOpt] = useState("zone_relay");
      const [delNInj, setDelNInj] = useState(10000);
      const [delMaxLoad, setDelMaxLoad] = useState(140.0);
      const [delVisc, setDelVisc] = useState(1.0);
      const [deliveryRes, setDeliveryRes] = useState(null);

      // Tab 3 state
      const [recH, setRecH] = useState(22.0);
      const [recW, setRecW] = useState(120.0);
      const [recShear, setRecShear] = useState(0.5);
      const [recTemp, setRecTemp] = useState(22.0);
      const [recVisc, setRecVisc] = useState(1.0);
      const [recOpt, setRecOpt] = useState("zone_relay");
      const [recRes, setRecRes] = useState(null);

      // Tab 4 state
      const [calName, setCalName] = useState("雨生红球藻_新批次A");
      const [calH, setCalH] = useState("");
      const [calT, setCalT] = useState(22.0);
      const [calCargoPts, setCalCargoPts] = useState("");
      const [calMsg, setCalMsg] = useState("");

      const refreshPresets = useCallback(async () => {
        try {
          const info = await callStudioApi("/presets");
          setPresetsInfo(info);
          setStatusMsg(`本地 CPU 引擎就绪 · 当前档案: ${info.active_profile_id}`);
          return info;
        } catch (err) {
          setStatusMsg(`引擎连接等待中: ${err.message}`);
          return null;
        }
      }, []);

      useEffect(() => {
        refreshPresets();
      }, [refreshPresets]);

      const applySpeciesDefaults = (sp) => {
        setSpecies(sp);
        const cfg = {
          haematococcus_motile: { d: 20.0, m: 25.0, maxM: 140, h: 34, hs: 23 },
          chlamydomonas_wt: { d: 10.0, m: 12.0, maxM: 60, h: 24, hs: 13 },
          pyramimonas_octopus: { d: 13.5, m: 18.0, maxM: 90, h: 28, hs: 17 },
          custom: { d: 12.0, m: 15.0, maxM: 80, h: 25, hs: 15 },
        }[sp] || { d: 12.0, m: 15.0, maxM: 80, h: 25, hs: 15 };
        setCellDiam(cfg.d);
        setCargoLoad(cfg.m);
        setDelMaxLoad(cfg.maxM);
        setDelH(cfg.h);
        setDelHSten(cfg.hs);
        setRecH(cfg.hs);
      };

      const handleUpload = async (fileObj, isCtrl) => {
        if (!fileObj) return;
        setStatusMsg(`正在上传 ${fileObj.name}...`);
        const fd = new FormData();
        fd.append("file", fileObj);
        try {
          const res = await callStudioApi("/upload", { method: "POST", body: fd });
          if (isCtrl) setCtrlFilePath(res.saved_path);
          else setFilePath(res.saved_path);
          setStatusMsg(`已加载文件: ${res.file_name}`);
        } catch (err) {
          alert("上传失败: " + err.message);
        }
      };

      const [demoIdx, setDemoIdx] = useState(0);

      const runProbeWith = async (fpOverride, ctrlOverride, spOverride, dOverride, fpsOverride, pxOverride) => {
        const fp = (fpOverride ?? filePath).trim();
        if (!fp) {
          alert("请先点击上方内置示例或上传显微镜视频 (.mp4/.avi/.tif) / 标准轨迹 (.csv/.xml)！");
          return;
        }
        setActiveTab("probe");
        setBusy(true);
        try {
          const res = await callStudioApi("/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              file_path: fp,
              control_file_path: ((ctrlOverride ?? ctrlFilePath) || "").trim() || null,
              profile_id: profileId,
              species_preset: spOverride ?? species,
              fps: Number(fpsOverride ?? fps) || 20.0,
              pixel_size_um: Number(pxOverride ?? pixelSize) || 1.0,
              cell_diam_um: Number(dOverride ?? cellDiam) || 10.0,
              cargo_load_pg: Number(cargoLoad) || 0.0,
              known_width_um: knownWidth ? Number(knownWidth) : null,
              grid_size: 5,
            }),
          });
          setProbeRes(res);
          refreshPresets();
        } catch (err) {
          alert("分析失败: " + err.message);
        } finally {
          setBusy(false);
        }
      };

      const loadDemo = async (idx) => {
        const info = presetsInfo || (await refreshPresets());
        if (!info || !info.demo_datasets || !info.demo_datasets[idx]) return;
        const d = info.demo_datasets[idx];
        setDemoIdx(idx);
        setFilePath(d.file_path);
        setCtrlFilePath(d.control_file_path || "");
        applySpeciesDefaults(d.species_preset);
        setFps(d.fps);
        setPixelSize(d.pixel_size_um);
        const dCell = d.species_preset === "haematococcus_motile" ? 20.0 : 10.0;
        await runProbeWith(d.file_path, d.control_file_path || "", d.species_preset, dCell, d.fps, d.pixel_size_um);
      };

      const runDelivery = async () => {
        setActiveTab("delivery");
        setBusy(true);
        try {
          const res = await callStudioApi("/delivery", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              species_preset: species,
              profile_id: profileId,
              source_file_path: ctrlFilePath.trim() || filePath.trim() || null,
              cell_diam_um: Number(cellDiam) || 20.0,
              injected_cell_count: Number(delNInj) || 10000,
              max_cargo_load_pg: Number(delMaxLoad) || 120.0,
              chip_template: delChip,
              channel_height_um: Number(delH) || 32.0,
              stenosis_height_um: Number(delHSten) || 22.0,
              optical_mode: delOpt,
              viscosity_ratio: Number(delVisc) || 1.0,
            }),
          });
          setDeliveryRes(res);
          refreshPresets();
        } catch (err) {
          alert("递送推演失败: " + err.message);
        } finally {
          setBusy(false);
        }
      };

      const runRecommend = async () => {
        setActiveTab("recommend");
        setBusy(true);
        try {
          const res = await callStudioApi("/recommend", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              target_height_um: Number(recH) || 22.0,
              target_width_um: Number(recW) || 120.0,
              target_shear_s_inv: Number(recShear) || 0.5,
              target_temperature_c: Number(recTemp) || 22.0,
              viscosity_ratio: Number(recVisc) || 1.0,
              optical_mode: recOpt,
              species_preset: species,
            }),
          });
          setRecRes(res);
          refreshPresets();
        } catch (err) {
          alert("反向推荐失败: " + err.message);
        } finally {
          setBusy(false);
        }
      };

      const runCalibrate = async () => {
        const fp = ctrlFilePath.trim() || filePath.trim();
        if (!fp) {
          alert("请先在左侧加载新批次对照视频或轨迹文件！");
          return;
        }
        setBusy(true);
        setCalMsg("正在运行 6,141 参数耦合 LoRA 校准...");
        let empPts = null;
        if (calCargoPts.trim()) {
          empPts = calCargoPts
            .split(",")
            .map((s) => s.trim().split(":").map(Number))
            .filter((p) => p.length === 2 && !isNaN(p[0]) && !isNaN(p[1]));
        }
        try {
          const res = await callStudioApi("/calibrate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              profile_name: calName.trim() || "NewBatch",
              file_path: fp,
              species_preset: species,
              fps: Number(fps) || 20.0,
              pixel_size_um: Number(pixelSize) || 1.0,
              cell_diam_um: Number(cellDiam) || 20.0,
              known_height_um: calH ? Number(calH) : null,
              known_temperature_c: Number(calT) || 22.0,
              empirical_cargo_points: empPts,
            }),
          });
          await refreshPresets();
          setProfileId(res.profile_id);
          setCalMsg(`校准成功！已激活档案 ${res.profile_id}（实测基准均速 ${res.measured_base_speed_um_s} µm/s，耗时 ${res.elapsed_ms} ms）`);
        } catch (err) {
          setCalMsg("校准失败: " + err.message);
        } finally {
          setBusy(false);
        }
      };

      const exportCsv = () => {
        if (!probeRes) return;
        const rows = [["变量", "点估计", "单位", "90%可信下界", "90%可信上界", "可辨识度O_k", "是否可辨识", "诊断说明"]];
        for (const r of probeRes.environment_probing) {
          rows.push([r.label_zh, r.mean ?? "", r.unit, r.ci90 ? r.ci90[0] : "", r.ci90 ? r.ci90[1] : "", r.observability_score, r.in_scope ? "是" : "否", r.note_zh]);
        }
        const csv = "\uFEFF" + rows.map((r) => r.map((x) => `"${String(x).replace(/"/g, '""')}"`).join(",")).join("\n");
        const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
        const a = document.createElement("a");
        a.href = url;
        a.download = "algaeprobe_report.csv";
        a.click();
      };

      return h(
        "div",
        { style: S.root },
        h(
          "div",
          { style: S.header },
          h(
            "div",
            null,
            h("div", { style: { fontWeight: 700, fontSize: "14.5px" } }, "🧪 AlgaeProbe Studio · 微藻微流控环境反演与载药递送设计工作台"),
            h("div", { style: { fontSize: "11.5px", opacity: 0.86 } }, "纯 CPU 轻量化引擎 · 视频自动追迹 / 空间异常分布图 / 90% 保形区间 / 有效递送量寻优 / 反向参数推荐 · 与 DeepSeek 对话批量处理实时互通")
          ),
          h(
            "div",
            { style: { display: "flex", alignItems: "center", gap: "8px" } },
            h("span", { style: { background: "rgba(255,255,255,0.16)", padding: "3px 10px", borderRadius: "999px", fontSize: "11.5px" } }, statusMsg),
            onClose && h("button", { style: { ...S.btnOutline, padding: "3px 9px" }, onClick: onClose }, "关闭窗口")
          )
        ),
        h(
          "div",
          { style: S.body },
          // LEFT SIDEBAR
          h(
            "aside",
            { style: S.sidebar },
            h(
              "div",
              null,
              h("div", { style: { fontWeight: 700, color: "#1B4965", fontSize: "12px", marginBottom: "6px" } }, "1. 导入显微镜视频或标准轨迹"),
              h("label", { style: S.label }, "内置实测视频 / 顶刊实验 / 红球藻演示数据（10 组可选）"),
              h(
                "div",
                { style: { display: "flex", gap: "5px", marginBottom: "7px" } },
                h(
                  "select",
                  {
                    style: { ...S.input, flex: 1, fontSize: "11.5px" },
                    value: demoIdx,
                    onChange: (e) => loadDemo(Number(e.target.value)),
                  },
                  (presetsInfo?.demo_datasets || []).map((d, idx) =>
                    h("option", { key: d.id, value: idx }, d.label)
                  )
                ),
                h(
                  "button",
                  { style: { ...S.btnOutline, whiteSpace: "nowrap", padding: "5px 9px" }, onClick: () => loadDemo(demoIdx) },
                  "▶ 加载示例"
                )
              ),
              h("label", { style: S.label }, "上传视频 (.mp4/.avi/.tif) 或轨迹 (.csv/.xml)"),
              h("input", {
                type: "file",
                accept: ".csv,.xml,.mp4,.avi,.mov,.tif,.tiff",
                style: { fontSize: "11.5px", width: "100%", marginBottom: "5px" },
                onChange: (e) => handleUpload(e.target.files?.[0], false),
              }),
              h("input", {
                type: "text",
                value: filePath,
                onChange: (e) => setFilePath(e.target.value),
                placeholder: "主样品视频或 CSV/XML 路径",
                style: { ...S.input, marginBottom: "6px" },
              }),
              h("label", { style: S.label }, "（可选）同批室温自由游动对照文件"),
              h("input", {
                type: "file",
                accept: ".csv,.xml,.mp4,.avi,.mov,.tif,.tiff",
                style: { fontSize: "11.5px", width: "100%", marginBottom: "4px" },
                onChange: (e) => handleUpload(e.target.files?.[0], true),
              }),
              h("input", {
                type: "text",
                value: ctrlFilePath,
                onChange: (e) => setCtrlFilePath(e.target.value),
                placeholder: "可选：对照文件路径 (解锁绝对温度)",
                style: S.input,
              })
            ),
            h(
              "div",
              null,
              h("div", { style: { fontWeight: 700, color: "#1B4965", fontSize: "12px", marginBottom: "6px" } }, "2. 微藻尺寸、批次与挂药参数"),
              h("label", { style: S.label }, "藻种预设"),
              h(
                "select",
                { style: { ...S.input, marginBottom: "6px" }, value: species, onChange: (e) => applySpeciesDefaults(e.target.value) },
                h("option", { value: "haematococcus_motile" }, "雨生红球藻 (H. pluvialis ~20 µm)"),
                h("option", { value: "chlamydomonas_wt" }, "莱茵衣藻 (C. reinhardtii ~10 µm)"),
                h("option", { value: "pyramimonas_octopus" }, "八鞭毛微藻 (P. octopus ~13.5 µm)"),
                h("option", { value: "custom" }, "自定义微藻材料批次")
              ),
              h("label", { style: S.label }, "批次校准档案"),
              h(
                "select",
                { style: { ...S.input, marginBottom: "6px" }, value: profileId, onChange: (e) => setProfileId(e.target.value) },
                h("option", { value: "default_pretrained" }, "默认预训练通用模型 (V4 校准权重)"),
                ((presetsInfo && presetsInfo.saved_profiles) || []).map((p) =>
                  h("option", { key: p.profile_id, value: p.profile_id }, `${p.profile_name} (v0=${p.measured_base_speed_um_s}µm/s)`)
                )
              ),
              h(
                "div",
                { style: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px", marginBottom: "6px" } },
                h("div", null, h("label", { style: S.label }, "裸藻粒径 (µm)"), h("input", { type: "number", style: S.input, value: cellDiam, onChange: (e) => setCellDiam(e.target.value) })),
                h("div", null, h("label", { style: S.label }, "挂药量 (pg/cell)"), h("input", { type: "number", style: S.input, value: cargoLoad, onChange: (e) => setCargoLoad(e.target.value) }))
              ),
              h(
                "div",
                { style: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px", marginBottom: "6px" } },
                h("div", null, h("label", { style: S.label }, "比例尺 (µm/px)"), h("input", { type: "number", step: "0.05", style: S.input, value: pixelSize, onChange: (e) => setPixelSize(e.target.value) })),
                h("div", null, h("label", { style: S.label }, "拍摄帧率 FPS"), h("input", { type: "number", style: S.input, value: fps, onChange: (e) => setFps(e.target.value) }))
              ),
              h("label", { style: S.label }, "已知通道横向宽度 W (µm，留空则盲测)"),
              h("input", { type: "number", style: S.input, value: knownWidth, onChange: (e) => setKnownWidth(e.target.value), placeholder: "可选：填入已知宽度" })
            ),
            h(
              "div",
              { style: { display: "flex", flexDirection: "column", gap: "6px" } },
              h("div", { style: { fontWeight: 700, color: "#1B4965", fontSize: "12px" } }, "3. 一键执行预测功能"),
              h("button", { style: S.btnPrimary, disabled: busy, onClick: () => runProbeWith() }, busy ? "正在计算..." : "🔬 运动分析 + 环境反演 + 空间分布"),
              h("button", { style: S.btnOutline, disabled: busy, onClick: runDelivery }, "💊 预测有效载荷递送量峰值曲线"),
              h("button", { style: S.btnOutline, disabled: busy, onClick: runRecommend }, "🎯 目标环境反向推荐微藻参数")
            )
          ),

          // MAIN WORKSPACE
          h(
            "main",
            { style: S.main },
            // Tabs
            h(
              "div",
              { style: { display: "flex", gap: "7px", flexWrap: "wrap", borderBottom: "1px solid #E2E8F0", paddingBottom: "8px" } },
              [
                ["probe", "1. 运动分析 & 局部微环境分布图"],
                ["delivery", "2. 有效载荷递送量预测 (倒U型寻优)"],
                ["recommend", "3. 目标环境反向推荐微藻参数"],
                ["calibrate", "4. 雨生红球藻快速校准 & Agent批处理记录"],
              ].map(([tid, tlbl]) =>
                h(
                  "button",
                  {
                    key: tid,
                    onClick: () => setActiveTab(tid),
                    style: {
                      padding: "6px 12px",
                      borderRadius: "6px",
                      border: "1px solid #CBD5E1",
                      fontWeight: 600,
                      fontSize: "12.5px",
                      cursor: "pointer",
                      background: activeTab === tid ? "#1B4965" : "#FFFFFF",
                      color: activeTab === tid ? "#FFFFFF" : "#334155",
                    },
                  },
                  tlbl
                )
              )
            ),

            // TAB 1: PROBE
            activeTab === "probe" &&
              (!probeRes
                ? h(
                    "div",
                    { style: S.card },
                    h("div", { style: { fontWeight: 700, marginBottom: "6px" } }, "等待样品输入"),
                    h("div", { style: { color: "#475569" } }, "请点击左侧「示例: 红球藻受限」体验完整闭环，或上传显微镜视频 (.mp4/.avi/.tif) 与 TrackMate 轨迹 (.csv/.xml)。如需批量分析整个文件夹，也可直接在对话视图让 DeepSeek 调用 `algae_batch_analyze_folder` 自动汇总！")
                  )
                : h(
                    "div",
                    { style: { display: "flex", flexDirection: "column", gap: "12px" } },
                    h(
                      "div",
                      { style: S.kpiGrid },
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "20 Hz 标准轨迹段"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${probeRes.ingest.num_valid_segments} 条`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "群体平均游速"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${probeRes.kinematics_summary.mean_speed_um_s} µm/s`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "直行 / 受阻停滞"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${probeRes.kinematics_summary.mode_fractions[0]?.percent}% / ${probeRes.kinematics_summary.mode_fractions[3]?.percent}%`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "挂药等效粒径"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${probeRes.cargo_mapping.effective_diam_um} µm`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "CPU 推理耗时"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#2A9D8F" } }, `${probeRes.elapsed_ms} ms`))
                    ),
                    probeRes.spatial_map.anomalies?.length > 0 &&
                      h(
                        "div",
                        { style: { background: "#FEF2F2", borderLeft: "4px solid #C85A32", padding: "9px 13px", borderRadius: "6px", color: "#7F1D1D", fontSize: "12.5px" } },
                        h("strong", null, `检测到 ${probeRes.spatial_map.anomalies.length} 处局部微环境异常区：`),
                        probeRes.spatial_map.anomalies.map((a, i) => h("div", { key: i }, `• ${a.description_zh}`))
                      ),
                    h(
                      "div",
                      { style: S.grid2 },
                      h(
                        "div",
                        { style: S.card },
                        h("div", { style: { fontWeight: 700, marginBottom: "8px" } }, "二维游动轨迹与四模态行为着色"),
                        probeRes.ingest.video_tracking?.preview_png_base64
                          ? h("img", { src: probeRes.ingest.video_tracking.preview_png_base64, style: { width: "100%", borderRadius: "6px" } })
                          : h(TrajectorySvg, { trajectories: probeRes.kinematics_summary.trajectories_2d, bounds: probeRes.spatial_map.bounds_xy_um })
                      ),
                      h(
                        "div",
                        { style: S.card },
                        h(
                          "div",
                          { style: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" } },
                          h("strong", null, "局部微环境空间分布热力图 (5×5)"),
                          h(
                            "select",
                            { style: { ...S.input, width: "auto" }, value: heatField, onChange: (e) => setHeatField(e.target.value) },
                            h("option", { value: "stall_fraction" }, "局部停滞异常概率"),
                            h("option", { value: "local_speed_um_s" }, "局部平均游速 (µm/s)"),
                            h("option", { value: "height_um" }, "局部净空高度 H (µm)"),
                            h("option", { value: "shear_s_inv" }, "局部剪切率 γ̇ (s⁻¹)")
                          )
                        ),
                        h(SpatialHeatmapSvg, { spatialMap: probeRes.spatial_map, field: heatField })
                      )
                    ),
                    h(
                      "div",
                      { style: S.grid2 },
                      h(
                        "div",
                        { style: S.card },
                        h("div", { style: { fontWeight: 700, marginBottom: "8px" } }, "四模态运动规律分解"),
                        probeRes.kinematics_summary.mode_fractions.map((m) =>
                          h(
                            "div",
                            { key: m.key, style: { marginBottom: "8px" } },
                            h("div", { style: { display: "flex", justifyContent: "space-between", fontSize: "12px" } }, h("span", null, m.label_zh), h("strong", null, `${m.percent}%`)),
                            h(
                              "div",
                              { style: { height: "7px", background: "#E2E8F0", borderRadius: "4px", overflow: "hidden", marginTop: "3px" } },
                              h("div", { style: { width: `${Math.min(100, m.percent)}%`, height: "100%", background: m.color } })
                            )
                          )
                        )
                      ),
                      h(
                        "div",
                        { style: S.card },
                        h(
                          "div",
                          { style: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" } },
                          h("strong", null, "微环境反演结果 & 90% 保形可信区间"),
                          h("button", { style: S.btnOutline, onClick: exportCsv }, "导出 CSV")
                        ),
                        h(
                          "table",
                          { style: { width: "100%", borderCollapse: "collapse", fontSize: "12px" } },
                          h("thead", null, h("tr", { style: { background: "#F8FAFC" } }, ["变量", "点估计", "90% 可信范围", "O_k", "诊断说明"].map((th) => h("th", { key: th, style: { padding: "6px", textAlign: "left", borderBottom: "1px solid #E2E8F0" } }, th)))),
                          h(
                            "tbody",
                            null,
                            probeRes.environment_probing.map((r) =>
                              h(
                                "tr",
                                { key: r.key, style: { borderBottom: "1px solid #F1F5F9" } },
                                h("td", { style: { padding: "6px", fontWeight: 600 } }, r.label_zh),
                                h("td", { style: { padding: "6px" } }, r.in_scope && r.mean !== null ? `${r.mean} ${r.unit}` : `弃权 (${r.raw_estimate})`),
                                h("td", { style: { padding: "6px" } }, r.in_scope && r.ci90 ? `[${r.ci90[0]}, ${r.ci90[1]}]` : "—"),
                                h("td", { style: { padding: "6px" } }, r.observability_score),
                                h("td", { style: { padding: "6px", color: "#475569", fontSize: "11.5px" } }, r.note_zh)
                              )
                            )
                          )
                        )
                      )
                    )
                  )),

            // TAB 2: DELIVERY
            activeTab === "delivery" &&
              h(
                "div",
                { style: { display: "flex", flexDirection: "column", gap: "12px" } },
                h(
                  "div",
                  { style: S.card },
                  h(
                    "div",
                    { style: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" } },
                    h("strong", null, "20 s 微流控物理输运有效载荷递送量设置"),
                    h("button", { style: S.btnPrimary, disabled: busy, onClick: runDelivery }, busy ? "推演中..." : "计算倒 U 型递送峰值曲线")
                  ),
                  h(
                    "div",
                    { style: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "8px" } },
                    h("div", null, h("label", { style: S.label }, "芯片结构"), h("select", { style: S.input, value: delChip, onChange: (e) => setDelChip(e.target.value) }, h("option", { value: "straight_stenosis" }, "变高狭窄台阶通道"), h("option", { value: "y_bifurcation" }, "2.5D 变深 Y 型分叉"), h("option", { value: "u_bend" }, "U 型弯道"), h("option", { value: "micropillar_array" }, "微柱阵列"))),
                    h("div", null, h("label", { style: S.label }, "主通道高度 H (µm)"), h("input", { type: "number", style: S.input, value: delH, onChange: (e) => setDelH(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "狭窄高度 (µm)"), h("input", { type: "number", style: S.input, value: delHSten, onChange: (e) => setDelHSten(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "光导引"), h("select", { style: S.input, value: delOpt, onChange: (e) => setDelOpt(e.target.value) }, h("option", { value: "zone_relay" }, "分区LED / 双角消影光纤"), h("option", { value: "single_led" }, "单向单光源 LED"), h("option", { value: "none" }, "无光导引"))),
                    h("div", null, h("label", { style: S.label }, "投加微藻数 N_inj"), h("input", { type: "number", style: S.input, value: delNInj, onChange: (e) => setDelNInj(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "最大扫描负载 (pg)"), h("input", { type: "number", style: S.input, value: delMaxLoad, onChange: (e) => setDelMaxLoad(e.target.value) }))
                  )
                ),
                deliveryRes &&
                  h(
                    "div",
                    { style: { display: "flex", flexDirection: "column", gap: "12px" } },
                    h(
                      "div",
                      { style: S.kpiGrid },
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "最优单藻负载 m*"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${deliveryRes.optimal_design.optimal_cargo_load_pg} pg/cell`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "安全负载窗口"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${deliveryRes.optimal_design.safe_load_window_pg[0]}–${deliveryRes.optimal_design.safe_load_window_pg[1]} pg`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "最大有效到达剂量"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#2A9D8F" } }, `${deliveryRes.optimal_design.max_effective_delivery_ng} ng`)),
                      h("div", { style: S.kpi }, h("div", { style: { fontSize: "11px", color: "#64748B" } }, "最优到达率 / 卡死率"), h("div", { style: { fontSize: "17px", fontWeight: 700, color: "#1B4965" } }, `${deliveryRes.optimal_design.arrival_rate_at_optimum_pct}% / ${deliveryRes.optimal_design.persistent_trap_at_optimum_pct}%`))
                    ),
                    h(
                      "div",
                      { style: S.grid2 },
                      h(
                        "div",
                        { style: S.card },
                        h("div", { style: { fontWeight: 700, marginBottom: "6px" } }, `有效载荷递送量倒 U 型峰值曲线 (${deliveryRes.elapsed_ms} ms)`),
                        h(DeliveryCurveSvg, { curve: deliveryRes.tradeoff_curve, optimalLoad: deliveryRes.optimal_design.optimal_cargo_load_pg }),
                        h("div", { style: { fontSize: "11px", color: "#92400E", marginTop: "6px" } }, deliveryRes.scientific_scope_notice)
                      ),
                      h(
                        "div",
                        { style: S.card },
                        h("div", { style: { fontWeight: 700, marginBottom: "6px" } }, "各负载档位定量明细"),
                        h(
                          "table",
                          { style: { width: "100%", borderCollapse: "collapse", fontSize: "12px" } },
                          h("thead", null, h("tr", { style: { background: "#F8FAFC" } }, ["负载(pg)", "等效粒径", "降速%", "到达率", "卡死率", "有效递送(ng)"].map((t) => h("th", { key: t, style: { padding: "5px", textAlign: "left" } }, t)))),
                          h(
                            "tbody",
                            null,
                            deliveryRes.tradeoff_curve.map((c) =>
                              h(
                                "tr",
                                { key: c.cargo_load_pg, style: { borderBottom: "1px solid #F1F5F9", background: c.cargo_load_pg === deliveryRes.optimal_design.optimal_cargo_load_pg ? "#ECFDF5" : "transparent" } },
                                h("td", { style: { padding: "5px", fontWeight: 600 } }, c.cargo_load_pg),
                                h("td", { style: { padding: "5px" } }, `${c.effective_diam_um} µm`),
                                h("td", { style: { padding: "5px" } }, `${c.speed_drop_pct}%`),
                                h("td", { style: { padding: "5px" } }, `${c.arrival_rate_pct}%`),
                                h("td", { style: { padding: "5px" } }, `${c.persistent_trap_pct}%`),
                                h("td", { style: { padding: "5px", fontWeight: 600 } }, c.effective_delivery_ng)
                              )
                            )
                          )
                        )
                      )
                    )
                  )
              ),

            // TAB 3: RECOMMEND
            activeTab === "recommend" &&
              h(
                "div",
                { style: { display: "flex", flexDirection: "column", gap: "12px" } },
                h(
                  "div",
                  { style: S.card },
                  h(
                    "div",
                    { style: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" } },
                    h("strong", null, "目标环境约束 → 反向推荐微藻粒径与负载配方"),
                    h("button", { style: S.btnPrimary, disabled: busy, onClick: runRecommend }, busy ? "寻优中..." : "运行 48 组帕累托寻优")
                  ),
                  h(
                    "div",
                    { style: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))", gap: "8px" } },
                    h("div", null, h("label", { style: S.label }, "目标高度 H (µm)"), h("input", { type: "number", style: S.input, value: recH, onChange: (e) => setRecH(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "目标宽度 W (µm)"), h("input", { type: "number", style: S.input, value: recW, onChange: (e) => setRecW(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "目标剪切率 (s⁻¹)"), h("input", { type: "number", step: "0.25", style: S.input, value: recShear, onChange: (e) => setRecShear(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "目标温度 (°C)"), h("input", { type: "number", style: S.input, value: recTemp, onChange: (e) => setRecTemp(e.target.value) })),
                    h("div", null, h("label", { style: S.label }, "等效黏度倍率 μ/μ_w"), h("input", { type: "number", step: "0.2", style: S.input, value: recVisc, onChange: (e) => setRecVisc(e.target.value) }))
                  )
                ),
                recRes &&
                  h(
                    "div",
                    { style: { display: "flex", flexDirection: "column", gap: "12px" } },
                    h("div", { style: { background: "#F0F9FF", borderLeft: "4px solid #2C7DA0", padding: "10px 14px", borderRadius: "6px", color: "#0C4A6E" } }, recRes.recommendation_text_zh),
                    h(
                      "div",
                      { style: S.card },
                      h("div", { style: { fontWeight: 700, marginBottom: "6px" } }, `帕累托最优微藻材料参数 Top-8 (${recRes.elapsed_ms} ms)`),
                      h(
                        "table",
                        { style: { width: "100%", borderCollapse: "collapse", fontSize: "12px" } },
                        h("thead", null, h("tr", { style: { background: "#F8FAFC" } }, ["裸藻粒径", "挂药后粒径", "基础游速", "推荐负载(pg)", "到达率", "卡死率", "有效递送(ng)"].map((t) => h("th", { key: t, style: { padding: "5px", textAlign: "left" } }, t)))),
                        h(
                          "tbody",
                          null,
                          recRes.top_candidates.map((c, idx) =>
                            h(
                              "tr",
                              { key: idx, style: { borderBottom: "1px solid #F1F5F9" } },
                              h("td", { style: { padding: "5px" } }, `${c.cell_diam_um} µm`),
                              h("td", { style: { padding: "5px" } }, `${c.effective_diam_um} µm`),
                              h("td", { style: { padding: "5px" } }, `${c.base_speed_um_s} µm/s`),
                              h("td", { style: { padding: "5px", fontWeight: 700 } }, c.cargo_load_pg),
                              h("td", { style: { padding: "5px" } }, `${c.arrival_rate_pct}%`),
                              h("td", { style: { padding: "5px" } }, `${c.persistent_trap_pct}%`),
                              h("td", { style: { padding: "5px", fontWeight: 700, color: "#2A9D8F" } }, c.effective_delivery_ng)
                            )
                          )
                        )
                      )
                    )
                  )
              ),

            // TAB 4: CALIBRATE & HISTORY
            activeTab === "calibrate" &&
              h(
                "div",
                { style: S.grid2 },
                h(
                  "div",
                  { style: S.card },
                  h("div", { style: { fontWeight: 700, marginBottom: "8px" } }, "新批次雨生红球藻 / 挂药材料快速校准 (6,141 参数 LoRA)"),
                  h("label", { style: S.label }, "批次档案名称"),
                  h("input", { type: "text", style: { ...S.input, marginBottom: "8px" }, value: calName, onChange: (e) => setCalName(e.target.value) }),
                  h("label", { style: S.label }, "（可选）校准微腔已知高度 H (µm, 开放玻片留空)"),
                  h("input", { type: "number", style: { ...S.input, marginBottom: "8px" }, value: calH, onChange: (e) => setCalH(e.target.value) }),
                  h("label", { style: S.label }, "（可选）实测挂药游速标定点 `负载pg:游速µm/s`"),
                  h("input", { type: "text", style: { ...S.input, marginBottom: "10px" }, value: calCargoPts, onChange: (e) => setCalCargoPts(e.target.value), placeholder: "如: 0:58.5, 30:46.2, 60:31.0" }),
                  h("button", { style: S.btnPrimary, disabled: busy, onClick: runCalibrate }, "⚡ 执行快速校准并保存批次档案"),
                  calMsg && h("div", { style: { marginTop: "8px", fontSize: "12px", color: "#065F46" } }, calMsg)
                ),
                h(
                  "div",
                  { style: S.card },
                  h(
                    "div",
                    { style: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" } },
                    h("strong", null, "最近分析 & DeepSeek Agent 批处理同步记录"),
                    h("button", { style: S.btnOutline, onClick: refreshPresets }, "刷新")
                  ),
                  presetsInfo?.recent_events?.length
                    ? presetsInfo.recent_events.map((ev) =>
                        h(
                          "div",
                          { key: ev.id, style: { padding: "6px 0", borderBottom: "1px solid #F1F5F9", fontSize: "12px" } },
                          h("strong", null, ev.title),
                          h("span", { style: { color: "#64748B", marginLeft: "6px", fontSize: "11px" } }, ev.timestamp),
                          h("div", { style: { color: "#475569", fontSize: "11px", marginTop: "2px" } }, JSON.stringify(ev.summary))
                        )
                      )
                    : h("div", { style: { color: "#64748B" } }, "暂无记录")
                )
              )
          )
        )
      );
    }

    function AlgaeProbeOverlayLauncher() {
      const [open, setOpen] = useState(false);
      return h(
        React.Fragment,
        null,
        h(
          "div",
          {
            style: {
              position: "fixed",
              right: "18px",
              bottom: "18px",
              zIndex: 900,
              pointerEvents: "auto",
            },
          },
          h(
            "button",
            {
              onClick: () => setOpen((v) => !v),
              style: {
                background: "#1B4965",
                color: "#FFFFFF",
                border: "1px solid rgba(255,255,255,0.25)",
                borderRadius: "999px",
                padding: "7px 14px",
                fontSize: "12.5px",
                fontWeight: 600,
                boxShadow: "0 4px 14px rgba(15,23,42,0.22)",
                cursor: "pointer",
              },
            },
            open ? "✕ 收起微藻工作台" : "🧪 微藻工作台 (AlgaeProbe)"
          )
        ),
        open &&
          h(
            "div",
            {
              style: {
                position: "fixed",
                inset: "28px",
                zIndex: 899,
                pointerEvents: "auto",
                borderRadius: "12px",
                overflow: "hidden",
                boxShadow: "0 16px 48px rgba(15,23,42,0.35)",
                border: "1px solid #CBD5E1",
              },
            },
            h(AlgaeProbeStudioWorkspace, { onClose: () => setOpen(false) })
          )
      );
    }

    const inject = ["slots"];

    function apply(ctx) {
      // 1. Register as a first-class conversation view tab (alongside Conversation / Trajectory)
      ctx.slots.inject("conversation.view", () =>
        ctx.slots.register(
          {
            name: "conversation.view",
            id: "algaeprobe",
            order: 25,
            label: () => "🧪 微藻工作台",
          },
          () => h(AlgaeProbeStudioWorkspace, null)
        )
      );

      // 2. Register floating quick-launcher pill on `shell.overlay` so it works even before opening a session
      ctx.slots.inject("shell.overlay", () =>
        ctx.slots.register(
          {
            name: "shell.overlay",
            id: "algaeprobe-launcher",
            order: 60,
          },
          AlgaeProbeOverlayLauncher
        )
      );
    }

    exports.inject = inject;
    exports.apply = apply;
    return module.exports;
  },
});
