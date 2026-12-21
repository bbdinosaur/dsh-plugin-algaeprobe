window.__ModuleLoader__.load({
  id: "dsh-plugin-algaeprobe",
  factory: (require) => {
    const module = { exports: {} };
    const exports = module.exports;
    Object.defineProperty(exports, Symbol.toStringTag, { value: "Module" });

    const React = require("react");
    const h = React.createElement;
    const { useState, useEffect, useCallback, useRef } = React;

    const MODE_COLORS = ["#1B4965", "#C85A32", "#2A9D8F", "#D98B2B"];
    const OVERLAY_MODE_COLORS = ["#38BDF8", "#FB923C", "#34D399", "#F43F5E"];
    const OVERLAY_MODE_NAMES = ["直行推进", "急转翻滚", "近壁滑行", "受阻停滞"];
    let activeApiPrefix = "/api/algaeprobe";

    async function callStudioApi(subPath, options = {}) {
      // Try same-origin DSH host proxy `/api/algaeprobe/...` first; fall back to local Python sidecar `127.0.0.1:18765/api/...`
      const prefixes = ["/api/algaeprobe", "http://127.0.0.1:18765/api"];
      let lastErr = null;
      for (const pref of prefixes) {
        const url = `${pref}${subPath}`;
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
          activeApiPrefix = pref;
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

    function drawAiOverlayOnCanvas(ctx, cw, ch, srcW, srcH, tracks, curFrame, opts, spatialMap) {
      const sx = cw / Math.max(srcW, 1);
      const sy = ch / Math.max(srcH, 1);

      // Optional 5x5 local anomaly grid overlay
      if (opts.showAnomalyGrid && spatialMap && spatialMap.stall_fraction) {
        const G = spatialMap.grid_size || 5;
        const cellW = cw / G;
        const cellH = ch / G;
        for (let r = 0; r < G; r++) {
          for (let c = 0; c < G; c++) {
            const st = spatialMap.stall_fraction[r]?.[c] || 0;
            const drawY = ch - (r + 1) * cellH;
            const drawX = c * cellW;
            if (st >= 0.25) {
              ctx.fillStyle = `rgba(244, 63, 94, ${Math.min(0.38, st * 0.55).toFixed(2)})`;
              ctx.fillRect(drawX, drawY, cellW, cellH);
            }
            ctx.strokeStyle = st >= 0.35 ? "rgba(244, 63, 94, 0.85)" : "rgba(255, 255, 255, 0.22)";
            ctx.lineWidth = st >= 0.35 ? 1.6 : 0.8;
            ctx.strokeRect(drawX, drawY, cellW, cellH);
          }
        }
      }

      const trailLen = 24;
      let activeCount = 0;
      const modeCounts = [0, 0, 0, 0];
      let speedSum = 0;

      for (const trk of tracks || []) {
        const pts = trk.points;
        if (!pts || pts.length === 0) continue;
        if (curFrame < pts[0][0] || curFrame > pts[pts.length - 1][0] + 2) continue;

        // Find latest point <= curFrame
        let bestIdx = -1;
        for (let i = 0; i < pts.length; i++) {
          if (pts[i][0] <= curFrame) bestIdx = i;
          else break;
        }
        if (bestIdx < 0) continue;
        const curPt = pts[bestIdx];
        if (curFrame - curPt[0] > 3) continue;

        activeCount++;
        const modeId = curPt[4] ?? trk.dominant_mode ?? 0;
        modeCounts[modeId] = (modeCounts[modeId] || 0) + 1;
        speedSum += curPt[3] || 0;
        const col = opts.colorByMode ? (OVERLAY_MODE_COLORS[modeId] || "#38BDF8") : "#38BDF8";

        if (opts.showTrails && bestIdx > 0) {
          const startIdx = Math.max(0, bestIdx - trailLen);
          ctx.beginPath();
          for (let k = startIdx; k <= bestIdx; k++) {
            const px = pts[k][1] * sx;
            const py = pts[k][2] * sy;
            if (k === startIdx) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.strokeStyle = "rgba(15, 23, 42, 0.72)";
          ctx.lineWidth = 4.0;
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.stroke();

          for (let k = startIdx + 1; k <= bestIdx; k++) {
            const p0 = pts[k - 1];
            const p1 = pts[k];
            const segCol = opts.colorByMode ? (OVERLAY_MODE_COLORS[p1[4]] || col) : "#38BDF8";
            const alpha = 0.30 + 0.70 * ((k - startIdx) / Math.max(1, bestIdx - startIdx));
            ctx.beginPath();
            ctx.moveTo(p0[1] * sx, p0[2] * sy);
            ctx.lineTo(p1[1] * sx, p1[2] * sy);
            ctx.strokeStyle = segCol;
            ctx.globalAlpha = alpha;
            ctx.lineWidth = 2.3;
            ctx.stroke();
          }
          ctx.globalAlpha = 1.0;
        }

        const cx = curPt[1] * sx;
        const cy = curPt[2] * sy;
        const rDraw = Math.max(6.5, Math.min(75, (trk.radius_px || 10) * ((sx + sy) * 0.5)));

        // Outer cell-body contour ring
        ctx.beginPath();
        ctx.arc(cx, cy, rDraw, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
        ctx.lineWidth = 3.8;
        ctx.stroke();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.2;
        ctx.stroke();

        // Sub-pixel centroid dot
        ctx.beginPath();
        ctx.arc(cx, cy, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();

        if (opts.showLabels) {
          const mShort = OVERLAY_MODE_NAMES[modeId] || "直行";
          const txt = `#${trk.id} ${mShort} ${Math.round(curPt[3])}µm/s`;
          ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
          const tw = ctx.measureText(txt).width;
          const prefX = cx + rDraw + 6;
          const lx = prefX + tw + 8 <= cw ? prefX : Math.max(4, cx - rDraw - tw - 8);
          const ly = Math.min(ch - 8, Math.max(16, cy + 4));
          ctx.fillStyle = "rgba(15, 23, 42, 0.80)";
          ctx.fillRect(lx - 3, ly - 10, tw + 6, 14);
          ctx.fillStyle = col;
          ctx.fillText(txt, lx, ly);
        }
      }

      return {
        activeCount,
        modeCounts,
        meanSpeed: activeCount > 0 ? Math.round(speedSum / activeCount) : 0,
      };
    }

    function VideoMotionComparisonCard({ videoComparison, spatialMap, demos, onSelectDemoById }) {
      const vc = videoComparison;
      const vidRef = useRef(null);
      const leftCanvasRef = useRef(null);
      const rightCanvasRef = useRef(null);
      const wipeCanvasRef = useRef(null);
      const fbImagesRef = useRef([]);

      const [playing, setPlaying] = useState(true);
      const [curFrame, setCurFrame] = useState(0);
      const [speedRate, setSpeedRate] = useState(0.5);
      const [viewMode, setViewMode] = useState("split"); // "split" | "wipe"
      const [wipePct, setWipePct] = useState(50);
      const [showTrails, setShowTrails] = useState(true);
      const [colorByMode, setColorByMode] = useState(true);
      const [showLabels, setShowLabels] = useState(true);
      const [showAnomalyGrid, setShowAnomalyGrid] = useState(false);
      const [boostFluorescence, setBoostFluorescence] = useState(false);
      const [hudInfo, setHudInfo] = useState({ activeCount: 0, modeCounts: [0, 0, 0, 0], meanSpeed: 0 });

      const hasVid = Boolean(vc && vc.has_original_video);
      const isHtml5 = Boolean(hasVid && vc.is_html5_video);
      const recGain = Number(vc?.recommended_brightness_gain || 1.0);
      const totalFrames = hasVid
        ? Math.max(1, vc.num_frames || 1)
        : Math.max(1, vc?.kinematic_replay?.num_steps || 1);
      const containerFps = hasVid ? (vc.container_fps || 30) : 20;
      const physFps = hasVid ? (vc.physical_fps || containerFps) : 20;

      // Preload fallback JPEG frames when .avi / .tif & auto-enable fluorescence boost on dim dark-field videos
      useEffect(() => {
        setCurFrame(0);
        setPlaying(true);
        setBoostFluorescence(Number(vc?.recommended_brightness_gain || 1.0) > 1.25);
        if (hasVid && !isHtml5 && vc.fallback_frames_b64) {
          fbImagesRef.current = vc.fallback_frames_b64.map((src) => {
            const im = new Image();
            im.src = src;
            return im;
          });
        } else {
          fbImagesRef.current = [];
        }
      }, [vc, hasVid, isHtml5]);

      // Sync HTML5 video playbackRate & play/pause
      useEffect(() => {
        const v = vidRef.current;
        if (!v || !isHtml5) return;
        v.playbackRate = speedRate;
        if (playing) {
          v.play().catch(() => {});
        } else {
          v.pause();
        }
      }, [playing, speedRate, isHtml5, vc]);

      // Timer loop for non-HTML5 video (.avi/.tif) or kinematic CSV/XML replay
      useEffect(() => {
        if (isHtml5 || !playing) return;
        const intervalMs = Math.max(25, Math.round(1000 / (20 * speedRate)));
        const timer = setInterval(() => {
          setCurFrame((prev) => (prev + 1) % totalFrames);
        }, intervalMs);
        return () => clearInterval(timer);
      }, [isHtml5, playing, speedRate, totalFrames]);

      const renderCanvases = useCallback(
        (frameIdx) => {
          if (!vc) return;
          const cw = 460;
          const aspect = hasVid ? (vc.height_px / Math.max(vc.width_px, 1)) : 0.68;
          const ch = Math.max(240, Math.min(440, Math.round(cw * aspect)));
          const opts = { showTrails, colorByMode, showLabels, showAnomalyGrid };

          const drawBaseOriginal = (ctx) => {
            ctx.clearRect(0, 0, cw, ch);
            if (hasVid) {
              if (isHtml5 && vidRef.current && vidRef.current.readyState >= 2) {
                if (boostFluorescence && recGain > 1.15) {
                  ctx.filter = `brightness(${recGain}) contrast(1.22)`;
                }
                ctx.drawImage(vidRef.current, 0, 0, cw, ch);
                ctx.filter = "none";
              } else if (!isHtml5 && fbImagesRef.current.length > 0 && vc.fallback_frame_indices) {
                let bestI = 0;
                for (let i = 0; i < vc.fallback_frame_indices.length; i++) {
                  if (vc.fallback_frame_indices[i] <= frameIdx) bestI = i;
                }
                const im = fbImagesRef.current[bestI];
                if (im && im.complete) ctx.drawImage(im, 0, 0, cw, ch);
              } else {
                ctx.fillStyle = "#0F172A";
                ctx.fillRect(0, 0, cw, ch);
              }
            } else {
              // Simulated dark-field microscope grid for CSV/XML raw unlabeled view
              ctx.fillStyle = "#0F172A";
              ctx.fillRect(0, 0, cw, ch);
              ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
              ctx.lineWidth = 1;
              for (let gx = 1; gx < 5; gx++) {
                ctx.beginPath(); ctx.moveTo((cw * gx) / 5, 0); ctx.lineTo((cw * gx) / 5, ch); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(0, (ch * gx) / 5); ctx.lineTo(cw, (ch * gx) / 5); ctx.stroke();
              }
              const rep = vc.kinematic_replay;
              if (rep) {
                const [x0, y0, x1, y1] = rep.bounds_xy_um;
                const spanX = Math.max(x1 - x0, 1e-3);
                const spanY = Math.max(y1 - y0, 1e-3);
                for (const trk of rep.tracks || []) {
                  let best = null;
                  for (const pt of trk.points) {
                    if (pt[0] <= frameIdx) best = pt;
                    else break;
                  }
                  if (best && frameIdx - best[0] <= 2) {
                    const px = 20 + ((best[1] - x0) / spanX) * (cw - 40);
                    const py = ch - 20 - ((best[2] - y0) / spanY) * (ch - 40);
                    ctx.beginPath();
                    ctx.arc(px, py, 4.2, 0, Math.PI * 2);
                    ctx.fillStyle = "#E2E8F0";
                    ctx.fill();
                  }
                }
              }
            }
          };

          const drawAiLayer = (ctx) => {
            if (hasVid) {
              return drawAiOverlayOnCanvas(ctx, cw, ch, vc.width_px, vc.height_px, vc.tracks, frameIdx, opts, spatialMap);
            }
            const rep = vc.kinematic_replay;
            if (!rep) return { activeCount: 0, modeCounts: [0, 0, 0, 0], meanSpeed: 0 };
            const [x0, y0, x1, y1] = rep.bounds_xy_um;
            const spanX = Math.max(x1 - x0, 1e-3);
            const spanY = Math.max(y1 - y0, 1e-3);
            const mappedTracks = (rep.tracks || []).map((t) => ({
              id: t.id,
              dominant_mode: t.dominant_mode,
              points: t.points.map((p) => [
                p[0],
                20 + ((p[1] - x0) / spanX) * (cw - 40),
                ch - 20 - ((p[2] - y0) / spanY) * (ch - 40),
                p[3],
                p[4],
              ]),
            }));
            return drawAiOverlayOnCanvas(ctx, cw, ch, cw, ch, mappedTracks, frameIdx, opts, spatialMap);
          };

          let stats = { activeCount: 0, modeCounts: [0, 0, 0, 0], meanSpeed: 0 };
          if (viewMode === "split") {
            const cL = leftCanvasRef.current;
            const cR = rightCanvasRef.current;
            if (cL && cR) {
              if (cL.width !== cw || cL.height !== ch) { cL.width = cw; cL.height = ch; }
              if (cR.width !== cw || cR.height !== ch) { cR.width = cw; cR.height = ch; }
              const ctxL = cL.getContext("2d");
              const ctxR = cR.getContext("2d");
              // Draw decoded video frame ONCE to left canvas, then copy bit-exact bitmap to right canvas
              // so Left and Right NEVER drift by even 1 frame (e.g. '176 ms' === '176 ms')!
              drawBaseOriginal(ctxL);
              ctxR.clearRect(0, 0, cw, ch);
              ctxR.drawImage(cL, 0, 0);
              stats = drawAiLayer(ctxR);
            }
          } else {
            const cW = wipeCanvasRef.current;
            if (cW) {
              if (cW.width !== cw || cW.height !== ch) { cW.width = cw; cW.height = ch; }
              const ctxW = cW.getContext("2d");
              drawBaseOriginal(ctxW);
              const splitX = Math.round((wipePct / 100) * cw);
              ctxW.save();
              ctxW.beginPath();
              ctxW.rect(splitX, 0, cw - splitX, ch);
              ctxW.clip();
              stats = drawAiLayer(ctxW);
              ctxW.restore();

              // Divider line & badge
              ctxW.beginPath();
              ctxW.moveTo(splitX, 0);
              ctxW.lineTo(splitX, ch);
              ctxW.strokeStyle = "#FFFFFF";
              ctxW.lineWidth = 2.2;
              ctxW.stroke();
              ctxW.fillStyle = "rgba(15,23,42,0.82)";
              ctxW.fillRect(8, 8, 94, 20);
              ctxW.fillRect(cw - 142, 8, 134, 20);
              ctxW.fillStyle = "#FFFFFF";
              ctxW.font = "600 11px sans-serif";
              ctxW.fillText("◀ 原始画面", 15, 22);
              ctxW.fillText("AI 四模态识别叠加 ▶", cw - 135, 22);
            }
          }
          setHudInfo(stats);
        },
        [vc, hasVid, isHtml5, viewMode, wipePct, showTrails, colorByMode, showLabels, showAnomalyGrid, boostFluorescence, recGain, spatialMap]
      );

      // RAF sync loop for HTML5 video
      useEffect(() => {
        if (!isHtml5) {
          renderCanvases(curFrame);
          return;
        }
        let rafId = null;
        const tick = () => {
          const v = vidRef.current;
          if (v) {
            const fIdx = Math.min(totalFrames - 1, Math.max(0, Math.round(v.currentTime * containerFps)));
            setCurFrame(fIdx);
            renderCanvases(fIdx);
          }
          rafId = requestAnimationFrame(tick);
        };
        rafId = requestAnimationFrame(tick);
        return () => {
          if (rafId) cancelAnimationFrame(rafId);
        };
      }, [isHtml5, containerFps, totalFrames, renderCanvases, curFrame]);

      const seekToFrame = (targetF) => {
        const clamped = Math.max(0, Math.min(totalFrames - 1, targetF));
        setCurFrame(clamped);
        if (isHtml5 && vidRef.current) {
          vidRef.current.currentTime = clamped / Math.max(containerFps, 1);
        }
        renderCanvases(clamped);
      };

      const stepFrame = (delta) => {
        setPlaying(false);
        if (isHtml5 && vidRef.current) vidRef.current.pause();
        seekToFrame((curFrame + delta + totalFrames) % totalFrames);
      };

      const videoDemos = (demos || []).filter((d) => d.file_path && /\.(mp4|avi|mov|tif|tiff)$/i.test(d.file_path));
      const videoSrcUrl = isHtml5 ? `${activeApiPrefix}/video_stream?path=${encodeURIComponent(vc.video_path)}` : "";

      return h(
        "div",
        { style: { ...S.card, border: "1.5px solid #93C5FD", background: "#F8FAFC" } },
        // Top header + quick video demo pills
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px", marginBottom: "9px" } },
          h(
            "div",
            null,
            h(
              "div",
              { style: { fontWeight: 700, fontSize: "13.5px", color: "#1B4965" } },
              hasVid
                ? `🎬 原视频 vs AI 四模态运动识别同步对照（${vc.video_name} · ${vc.width_px}×${vc.height_px}）`
                : "🎬 原始质心观测回放 vs AI 四模态运动识别动态对照（轨迹模式）"
            ),
            h(
              "div",
              { style: { fontSize: "11.5px", color: "#475569", marginTop: "2px" } },
              hasVid
                ? "左屏为无遮挡显微镜实拍原视频，右屏为帧级同步 AI 质心定位、彗星尾迹与四模态运动状态实时识别叠加"
                : "当前输入为纯轨迹文件（无原视频），已生成同步双屏运动回放；你也可点击右侧实拍显微视频一键查看真视频同屏对照，或在左侧上传对应原视频"
            )
          ),
          videoDemos.length > 0 &&
            h(
              "div",
              { style: { display: "flex", gap: "5px", flexWrap: "wrap" } },
              videoDemos.map((vd) =>
                h(
                  "button",
                  {
                    key: vd.id,
                    onClick: () => onSelectDemoById && onSelectDemoById(vd.id),
                    style: {
                      ...S.btnOutline,
                      fontSize: "11px",
                      padding: "4px 8px",
                      background: vc?.video_path === vd.file_path ? "#1B4965" : "#FFFFFF",
                      color: vc?.video_path === vd.file_path ? "#FFFFFF" : "#1B4965",
                      borderColor: "#93C5FD",
                    },
                  },
                  vd.id.includes("H10")
                    ? "📹 10µm窄缝摇摆推进 (eLife)"
                    : vd.id.includes("H30")
                    ? "📹 10µm窄缝受阻停滞 (eLife)"
                    : "📹 4K荧光微流控流道"
                )
              )
            )
        ),

        // Hidden HTML5 video decoder source
        isHtml5 &&
          h("video", {
            ref: vidRef,
            src: videoSrcUrl,
            crossOrigin: "anonymous",
            muted: true,
            loop: true,
            playsInline: true,
            autoPlay: true,
            style: { display: "none" },
          }),

        // Mode & Layer Toggle Toolbar
        h(
          "div",
          {
            style: {
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "8px",
              background: "#FFFFFF",
              padding: "6px 10px",
              borderRadius: "6px",
              border: "1px solid #E2E8F0",
              marginBottom: "9px",
              fontSize: "11.5px",
            },
          },
          h(
            "div",
            { style: { display: "flex", gap: "6px", alignItems: "center" } },
            h(
              "button",
              {
                onClick: () => setViewMode("split"),
                style: {
                  ...S.btnOutline,
                  padding: "3px 9px",
                  fontSize: "11.5px",
                  background: viewMode === "split" ? "#1B4965" : "#FFFFFF",
                  color: viewMode === "split" ? "#FFFFFF" : "#334155",
                },
              },
              "左右双屏同步对照"
            ),
            h(
              "button",
              {
                onClick: () => setViewMode("wipe"),
                style: {
                  ...S.btnOutline,
                  padding: "3px 9px",
                  fontSize: "11.5px",
                  background: viewMode === "wipe" ? "#1B4965" : "#FFFFFF",
                  color: viewMode === "wipe" ? "#FFFFFF" : "#334155",
                },
              },
              "滑动分割线叠合对比"
            )
          ),
          h(
            "div",
            { style: { display: "flex", gap: "6px", alignItems: "center", flexWrap: "wrap" } },
            [
              ["动态彗星尾迹", showTrails, () => setShowTrails((v) => !v)],
              ["四模态着色", colorByMode, () => setColorByMode((v) => !v)],
              ["编号与瞬时游速", showLabels, () => setShowLabels((v) => !v)],
              ["叠加5×5异常网格", showAnomalyGrid, () => setShowAnomalyGrid((v) => !v)],
              ...(hasVid ? [[`🔆 暗场增亮${recGain > 1.15 ? ` (${recGain}×)` : ""}`, boostFluorescence, () => setBoostFluorescence((v) => !v)]] : []),
            ].map(([lbl, active, toggleFn]) =>
              h(
                "button",
                {
                  key: lbl,
                  type: "button",
                  onClick: toggleFn,
                  style: {
                    padding: "3px 8px",
                    borderRadius: "999px",
                    fontSize: "11px",
                    fontWeight: 600,
                    cursor: "pointer",
                    border: active ? "1px solid #0284C7" : "1px solid #CBD5E1",
                    background: active ? "#E0F2FE" : "#FFFFFF",
                    color: active ? "#0369A1" : "#64748B",
                  },
                },
                `${active ? "✓ " : "○ "}${lbl}`
              )
            )
          ),
          h(
            "div",
            { style: { display: "flex", gap: "8px", fontSize: "11px" } },
            OVERLAY_MODE_NAMES.map((nm, idx) =>
              h(
                "span",
                { key: nm, style: { display: "inline-flex", alignItems: "center", gap: "3px" } },
                h("span", { style: { width: "8px", height: "8px", borderRadius: "50%", background: OVERLAY_MODE_COLORS[idx], display: "inline-block" } }),
                `${nm}(${hudInfo.modeCounts[idx] || 0})`
              )
            )
          )
        ),

        // Dual Screen OR Split-Curtain Viewport
        viewMode === "split"
          ? h(
              "div",
              { style: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" } },
              h(
                "div",
                { style: { background: "#0F172A", borderRadius: "7px", overflow: "hidden", border: "1px solid #334155" } },
                h(
                  "div",
                  { style: { padding: "5px 10px", background: "#1E293B", color: "#E2E8F0", fontSize: "11.5px", fontWeight: 600, display: "flex", justifyContent: "space-between" } },
                  h("span", null, hasVid ? "左屏：原始显微镜实拍视频（无遮挡原片）" : "左屏：原始无标注微藻质心运动"),
                  h("span", { style: { color: "#94A3B8" } }, `帧 ${curFrame + 1} / ${totalFrames}`)
                ),
                h("canvas", { ref: leftCanvasRef, style: { width: "100%", display: "block" } })
              ),
              h(
                "div",
                { style: { background: "#0F172A", borderRadius: "7px", overflow: "hidden", border: "1px solid #38BDF8" } },
                h(
                  "div",
                  { style: { padding: "5px 10px", background: "#0C4A6E", color: "#F0F9FF", fontSize: "11.5px", fontWeight: 600, display: "flex", justifyContent: "space-between" } },
                  h("span", null, "右屏：AI 实时质心追迹 + 四模态运动识别叠加"),
                  h("span", { style: { color: "#BAE6FD" } }, `活跃追迹: ${hudInfo.activeCount} 藻 · 均速 ${hudInfo.meanSpeed} µm/s`)
                ),
                h("canvas", { ref: rightCanvasRef, style: { width: "100%", display: "block" } })
              )
            )
          : h(
              "div",
              { style: { background: "#0F172A", borderRadius: "7px", overflow: "hidden", border: "1px solid #38BDF8", maxWidth: "680px", margin: "0 auto" } },
              h(
                "div",
                { style: { padding: "5px 10px", background: "#1E293B", color: "#F8FAFC", fontSize: "11.5px", display: "flex", justifyContent: "space-between", alignItems: "center" } },
                h("span", null, "拖动下方分割滑块核对亚像素质心重合度"),
                h(
                  "div",
                  { style: { display: "flex", alignItems: "center", gap: "6px" } },
                  h("span", null, `分割位置 ${wipePct}%`),
                  h("input", { type: "range", min: 5, max: 95, value: wipePct, onChange: (e) => setWipePct(Number(e.target.value)), style: { width: "140px" } })
                )
              ),
              h("canvas", { ref: wipeCanvasRef, style: { width: "100%", display: "block" } })
            ),

        // Unified Synchronized Transport & Slow-Motion Bar
        h(
          "div",
          {
            style: {
              display: "flex",
              alignItems: "center",
              gap: "8px",
              marginTop: "9px",
              background: "#FFFFFF",
              padding: "7px 10px",
              borderRadius: "6px",
              border: "1px solid #E2E8F0",
              flexWrap: "wrap",
            },
          },
          h(
            "button",
            { style: { ...S.btnPrimary, padding: "4px 11px" }, onClick: () => setPlaying((p) => !p) },
            playing ? "⏸ 暂停对照" : "▶ 同步播放"
          ),
          h("button", { style: { ...S.btnOutline, padding: "4px 8px" }, onClick: () => stepFrame(-1) }, "⏮ -1帧"),
          h("button", { style: { ...S.btnOutline, padding: "4px 8px" }, onClick: () => stepFrame(1) }, "⏭ +1帧"),
          h("input", {
            type: "range",
            min: 0,
            max: Math.max(0, totalFrames - 1),
            value: curFrame,
            onChange: (e) => {
              setPlaying(false);
              if (isHtml5 && vidRef.current) vidRef.current.pause();
              seekToFrame(Number(e.target.value));
            },
            style: { flex: 1, minWidth: "140px" },
          }),
          h(
            "span",
            { style: { fontSize: "11.5px", color: "#334155", fontVariantNumeric: "tabular-nums", minWidth: "130px" } },
            `t = ${(curFrame / Math.max(physFps, 1)).toFixed(3)} s (${curFrame + 1}/${totalFrames}帧)`
          ),
          h(
            "div",
            { style: { display: "flex", gap: "4px", alignItems: "center" } },
            [0.25, 0.5, 1.0].map((rt) =>
              h(
                "button",
                {
                  key: rt,
                  onClick: () => setSpeedRate(rt),
                  style: {
                    ...S.btnOutline,
                    padding: "3px 7px",
                    fontSize: "11px",
                    background: speedRate === rt ? "#0F172A" : "#FFFFFF",
                    color: speedRate === rt ? "#FFFFFF" : "#334155",
                  },
                },
                `${rt}×`
              )
            )
          )
        )
      );
    }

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
      const [videoFilePath, setVideoFilePath] = useState("");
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

      const handleUpload = async (fileObj, targetKind) => {
        if (!fileObj) return;
        setStatusMsg(`正在上传 ${fileObj.name}...`);
        const fd = new FormData();
        fd.append("file", fileObj);
        try {
          const res = await callStudioApi("/upload", { method: "POST", body: fd });
          if (targetKind === "ctrl") setCtrlFilePath(res.saved_path);
          else if (targetKind === "video") setVideoFilePath(res.saved_path);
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
              video_file_path: fpOverride ? null : (videoFilePath.trim() || null),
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
        setVideoFilePath("");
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
                onChange: (e) => handleUpload(e.target.files?.[0], "main"),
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
                onChange: (e) => handleUpload(e.target.files?.[0], "ctrl"),
              }),
              h("input", {
                type: "text",
                value: ctrlFilePath,
                onChange: (e) => setCtrlFilePath(e.target.value),
                placeholder: "可选：对照文件路径 (解锁绝对温度)",
                style: { ...S.input, marginBottom: "6px" },
              }),
              h("label", { style: S.label }, "（可选）给 CSV/XML 关联原视频画面对照"),
              h("input", {
                type: "file",
                accept: ".mp4,.avi,.mov,.webm,.tif,.tiff",
                style: { fontSize: "11.5px", width: "100%", marginBottom: "4px" },
                onChange: (e) => handleUpload(e.target.files?.[0], "video"),
              }),
              h("input", {
                type: "text",
                value: videoFilePath,
                onChange: (e) => setVideoFilePath(e.target.value),
                placeholder: "主文件已为视频时无需填写",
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
                    probeRes.video_comparison &&
                      h(VideoMotionComparisonCard, {
                        videoComparison: probeRes.video_comparison,
                        spatialMap: probeRes.spatial_map,
                        demos: presetsInfo?.demo_datasets || [],
                        onSelectDemoById: (did) => {
                          const idx = (presetsInfo?.demo_datasets || []).findIndex((x) => x.id === did);
                          if (idx >= 0) loadDemo(idx);
                        },
                      }),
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
