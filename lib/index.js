/**
 * Host-side DeepSeek Harness plugin for AlgaeProbe Studio (`dsh-plugin-algaeprobe`).
 *
 * Responsibilities:
 *   1. Auto-discovers / bootstraps a lightweight CPU-only Python environment on Mac/Windows/Linux
 *      and lazily spawns the local FastAPI sidecar (`python_engine/server.py`, idle auto-sleep 10 min).
 *   2. Proxies `/api/algaeprobe/*` on `ctx.webServer` (when running in `dsh web`) so the browser
 *      UI communicates over same-origin HTTP without port/CORS friction, while Electron/Desktop
 *      can also reach `http://127.0.0.1:18765/api/*`.
 *   3. Registers 6 typed Agent tools on `ctx.tools` via `defineTool` so DeepSeek can batch-process
 *      experiment folders, calibrate new Haematococcus/Chlamydomonas batches, invert environments,
 *      predict optimal cargo delivery curves, and reverse-recommend microalgae parameters.
 *   4. Contributes concise bilingual tool guidance to `ctx.systemPrompt`.
 */

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import http from "node:http";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Self-contained raw-schema tool builder matching `@deepseek-ai/dsh-tools` `ctx.tools.register()`
 * contract without requiring `node_modules/@deepseek-ai/dsh-tools` inside `link:` symlinks on Windows/macOS.
 */
function defineTool(options) {
  const properties = {};
  const required = [];
  for (const [key, propSpec] of Object.entries(options.parameters || {})) {
    const { required: isReq, ...cleanProp } = propSpec;
    properties[key] = cleanProp;
    if (isReq === true) required.push(key);
  }
  const parameters = {
    type: "object",
    properties,
    ...(required.length > 0 ? { required } : {}),
  };
  const outSchema =
    options.output?.schema?.type === "json"
      ? {}
      : (options.output?.schema ?? {});
  return {
    name: options.name,
    description: options.description,
    parameters,
    output: {
      schema: outSchema,
      render: options.output.render,
    },
    execute: options.execute,
  };
}

export const name = "algaeprobe";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = dirname(__dirname);
const ENGINE_DIR = join(PLUGIN_ROOT, "python_engine");
const SIDECAR_HOST = "127.0.0.1";
const SIDECAR_PORT = Number(process.env.ALGAEPROBE_PORT || 18765);
const SIDECAR_BASE = `http://${SIDECAR_HOST}:${SIDECAR_PORT}`;

const SYSTEM_PROMPT_GUIDANCE = [
  "You have access to the `AlgaeProbe Studio` microalgae biophysics & microfluidic CAD suite (`algae_*` tools).",
  "- Use `algae_batch_analyze_folder` when the user wants to batch-process a folder of microscopy videos (.mp4/.avi/.tif) or TrackMate trajectories (.csv/.xml).",
  "- Use `algae_probe_environment` for single-sample 4-mode kinematics, 5x5 spatial anomaly mapping, and microenvironment inversion with 90% conformal confidence intervals (pass `control_file_path` whenever a same-batch room-temperature control exists).",
  "- Use `algae_calibrate_batch` to calibrate a new live batch (e.g. Haematococcus pluvialis 雨生红球藻 or Chlamydomonas 莱茵衣藻) via 6,141-param LoRA.",
  "- Use `algae_predict_cargo_delivery` to compute the inverted-U effective payload delivery curve D_eff = N_inj * m_cargo * P_arr (physical microfluidic transport dose).",
  "- Use `algae_recommend_swimmer_params` to reverse-recommend maximum safe cell diameter, minimum base swimming speed, and optimal cargo load (pg/cell) for a target channel environment.",
  "- Mention to the user that interactive charts and CSV exports are live in the `🧪 微藻工作台 (AlgaeProbe)` view tab."
].join("\n");

function resolvePythonExecutable() {
  if (process.env.ALGAEPROBE_PYTHON && existsSync(process.env.ALGAEPROBE_PYTHON)) {
    return process.env.ALGAEPROBE_PYTHON;
  }
  const candidates = process.platform === "win32"
    ? [
        join(ENGINE_DIR, ".venv", "Scripts", "python.exe"),
        join(PLUGIN_ROOT, ".venv", "Scripts", "python.exe"),
      ]
    : [
        join(ENGINE_DIR, ".venv", "bin", "python"),
        join(PLUGIN_ROOT, ".venv", "bin", "python"),
        join(PLUGIN_ROOT, "..", "cilia", ".venv", "bin", "python"),
      ];
  for (const cand of candidates) {
    if (existsSync(cand)) return cand;
  }
  return process.platform === "win32" ? "python" : "python3";
}

function checkHealthOnce(timeoutMs = 800) {
  return new Promise((resolve) => {
    const req = http.get(`${SIDECAR_BASE}/api/health`, { timeout: timeoutMs }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

class SidecarSupervisor {
  constructor() {
    this.child = null;
    this.startingPromise = null;
  }

  async ensureRunning() {
    if (await checkHealthOnce(600)) return;
    if (this.startingPromise) return this.startingPromise;

    this.startingPromise = (async () => {
      const pyBin = resolvePythonExecutable();
      const serverScript = join(ENGINE_DIR, "server.py");
      this.child = spawn(
        pyBin,
        [serverScript, "--host", SIDECAR_HOST, "--port", String(SIDECAR_PORT), "--idle-timeout", "600"],
        {
          cwd: ENGINE_DIR,
          env: {
            ...process.env,
            PYTHONPATH: ENGINE_DIR,
            OMP_NUM_THREADS: "4",
            MKL_NUM_THREADS: "4",
          },
          stdio: "ignore",
          windowsHide: true,
        }
      );
      this.child.on("exit", () => {
        this.child = null;
      });

      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        if (await checkHealthOnce(700)) return;
        await new Promise((r) => setTimeout(r, 250));
      }
      throw new Error(
        `AlgaeProbe Python sidecar failed to start at ${SIDECAR_BASE} using '${pyBin}'. Run 'npm run setup:python' in ${PLUGIN_ROOT}.`
      );
    })();

    try {
      await this.startingPromise;
    } finally {
      this.startingPromise = null;
    }
  }

  async callJson(pathname, method = "GET", bodyObj = undefined) {
    await this.ensureRunning();
    const res = await fetch(`${SIDECAR_BASE}${pathname}`, {
      method,
      headers: bodyObj !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: bodyObj !== undefined ? JSON.stringify(bodyObj) : undefined,
    });
    const text = await res.text();
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = { raw: text };
    }
    if (!res.ok) {
      throw new Error(parsed?.detail || `Sidecar HTTP ${res.status}: ${text.slice(0, 300)}`);
    }
    return parsed;
  }

  stop() {
    if (this.child && !this.child.killed) {
      try {
        this.child.kill("SIGTERM");
      } catch {
        // ignore
      }
      this.child = null;
    }
  }
}

export function apply(ctx) {
  const supervisor = new SidecarSupervisor();

  ctx.effect(() => {
    return () => supervisor.stop();
  }, "algaeprobe:sidecar-cleanup");

  // 1. Inject concise tool guidance into DeepSeek Harness system prompt when present
  ctx.inject(["systemPrompt"], (spCtx) => {
    spCtx.systemPrompt.section({
      name: "plugin:algaeprobe-wetlab",
      order: 185,
      text: SYSTEM_PROMPT_GUIDANCE,
    });
  });

  // 2. Proxy `/api/algaeprobe/*` -> `http://127.0.0.1:18765/api/*` on `dsh web` HTTP server
  ctx.inject(["webServer"], (webCtx) => {
    const disposeRoute = webCtx.webServer.register({
      kind: "prefix",
      path: "/api/algaeprobe",
      handler: async (req, res) => {
        try {
          await supervisor.ensureRunning();
          const urlStr = req.url || "/api/algaeprobe/health";
          const subPath = urlStr.replace(/^\/api\/algaeprobe/, "/api");
          const proxyReq = http.request(
            {
              hostname: SIDECAR_HOST,
              port: SIDECAR_PORT,
              path: subPath,
              method: req.method,
              headers: { ...req.headers, host: `${SIDECAR_HOST}:${SIDECAR_PORT}` },
            },
            (proxyRes) => {
              res.writeHead(proxyRes.statusCode || 502, proxyRes.headers);
              proxyRes.pipe(res);
            }
          );
          proxyReq.on("error", (err) => {
            res.writeHead(502, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ detail: `AlgaeProbe proxy error: ${err.message}` }));
          });
          req.pipe(proxyReq);
        } catch (err) {
          res.writeHead(500, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: err instanceof Error ? err.message : String(err) }));
        }
      },
    });
    ctx.effect(() => disposeRoute, "algaeprobe:web-proxy");
  });

  // 3. Register all 6 DeepSeek Agent Tools on `ctx.tools`
  const jsonOutput = {
    schema: { type: "json" },
    render: (_args, value) => [
      {
        type: "text",
        text: typeof value === "string" ? value : JSON.stringify(value, null, 2),
      },
    ],
  };

  ctx.inject(["tools"], (toolCtx) => {
    toolCtx.tools.register(
      defineTool({
        name: "algae_extract_video_tracks",
        description:
          "Automatically detect and track swimming microalgae centroids from a microscopy video (.mp4/.avi/.mov/.tif) on CPU and export a TrackMate-compatible CSV file.",
        parameters: {
          video_path: { type: "string", required: true, description: "Absolute path to the microscopy video or multi-page TIFF file." },
          pixel_size_um: { type: "number", description: "Micrometers per camera pixel (µm/px). Default: 0.65." },
          fps_override: { type: "number", description: "Optional override for video frame rate (Hz)." },
          cell_diam_um: { type: "number", description: "Expected microalgae body diameter in µm (e.g. 10 for Chlamydomonas, 20 for Haematococcus)." },
          imaging_mode: { type: "string", enum: ["auto", "brightfield", "fluorescence"], description: "Microscopy contrast mode (default: auto)." },
        },
        output: jsonOutput,
        async execute(args) {
          const res = await supervisor.callJson("/api/extract_video", "POST", {
            video_path: args.video_path,
            pixel_size_um: args.pixel_size_um ?? 0.65,
            fps_override: args.fps_override ?? null,
            cell_diam_um: args.cell_diam_um ?? 10.0,
            imaging_mode: args.imaging_mode ?? "auto",
          });
          const { preview_png_base64: _omit, ...compact } = res;
          return compact;
        },
      })
    );

    toolCtx.tools.register(
      defineTool({
        name: "algae_calibrate_batch",
        description:
          "Rapidly calibrate AlgaeProbe-WM on a new biological microalgae batch (e.g. Haematococcus pluvialis 雨生红球藻 or new cargo batch) using 8-48 pilot tracks via 6,141-parameter coupled LoRA (~1s on CPU), saving a reusable batch profile.",
        parameters: {
          profile_name: { type: "string", required: true, description: "Human-readable name for the saved batch profile (e.g. 'Haematococcus_BatchA')." },
          file_path: { type: "string", required: true, description: "Path to the control video (.mp4/.tif) or trajectory file (.csv/.xml)." },
          species_preset: {
            type: "string",
            enum: ["haematococcus_motile", "chlamydomonas_wt", "pyramimonas_octopus", "custom"],
            description: "Species physical preset (default: haematococcus_motile).",
          },
          cell_diam_um: { type: "number", description: "Measured mean bare cell diameter in µm." },
          fps: { type: "number", description: "Recording frame rate in Hz (default: 20)." },
          pixel_size_um: { type: "number", description: "Scale in µm/px (use 1.0 if CSV coordinates are already in µm)." },
          known_height_um: { type: "number", description: "Optional known calibration channel vertical gap H in µm." },
          known_width_um: { type: "number", description: "Optional known calibration channel lateral width W in µm." },
          known_temperature_c: { type: "number", description: "Known ambient temperature in °C (default: 22.0)." },
        },
        output: jsonOutput,
        async execute(args) {
          return await supervisor.callJson("/api/calibrate", "POST", {
            profile_name: args.profile_name,
            file_path: args.file_path,
            species_preset: args.species_preset ?? "haematococcus_motile",
            cell_diam_um: args.cell_diam_um ?? null,
            fps: args.fps ?? 20.0,
            pixel_size_um: args.pixel_size_um ?? 1.0,
            known_height_um: args.known_height_um ?? null,
            known_width_um: args.known_width_um ?? null,
            known_temperature_c: args.known_temperature_c ?? 22.0,
          });
        },
      })
    );

    toolCtx.tools.register(
      defineTool({
        name: "algae_probe_environment",
        description:
          "Analyze a microscopy video or trajectory file to extract 4-mode motility fractions, invert hidden microfluidic environment variables (height H, width W, shear, control-anchored temperature) with 90% Split-Conformal intervals, and detect local 5x5 spatial anomalies.",
        parameters: {
          file_path: { type: "string", required: true, description: "Path to query video (.mp4/.avi/.tif) or trajectory file (.csv/.xml)." },
          control_file_path: { type: "string", description: "Optional path to same-batch room-temperature control file (required to unlock absolute temperature T_env)." },
          profile_id: { type: "string", description: "Optional calibrated batch profile ID." },
          species_preset: {
            type: "string",
            enum: ["haematococcus_motile", "chlamydomonas_wt", "pyramimonas_octopus", "custom"],
            description: "Species preset (default: chlamydomonas_wt).",
          },
          cell_diam_um: { type: "number", description: "Cell diameter in µm." },
          cargo_load_pg: { type: "number", description: "Drug/nanoparticle cargo load in pg/cell (default: 0)." },
          fps: { type: "number", description: "Frame rate in Hz (default: 20)." },
          pixel_size_um: { type: "number", description: "Pixel scale in µm/px (default: 1.0 for µm CSVs)." },
          known_width_um: { type: "number", description: "Optional known microfluidic channel width W in µm (Geometry-Given mode)." },
        },
        output: jsonOutput,
        async execute(args) {
          const res = await supervisor.callJson("/api/analyze", "POST", {
            file_path: args.file_path,
            control_file_path: args.control_file_path ?? null,
            profile_id: args.profile_id ?? null,
            species_preset: args.species_preset ?? "chlamydomonas_wt",
            cell_diam_um: args.cell_diam_um ?? null,
            cargo_load_pg: args.cargo_load_pg ?? 0.0,
            fps: args.fps ?? 20.0,
            pixel_size_um: args.pixel_size_um ?? 1.0,
            known_width_um: args.known_width_um ?? null,
          });
          // Trim dense scatter arrays from LLM context while keeping full metrics & spatial anomalies
          return {
            ingest: { ...res.ingest, video_tracking: res.ingest.video_tracking ? { ...res.ingest.video_tracking, preview_png_base64: "[rendered_in_studio_ui]" } : null },
            has_original_video_comparison: Boolean(res.video_comparison?.has_original_video),
            species_preset: res.species_preset,
            cell_diam_um: res.cell_diam_um,
            cargo_mapping: res.cargo_mapping,
            reference_anchor: res.reference_anchor,
            kinematics_summary: {
              mean_speed_um_s: res.kinematics_summary.mean_speed_um_s,
              std_speed_um_s: res.kinematics_summary.std_speed_um_s,
              mean_angular_speed_rad_s: res.kinematics_summary.mean_angular_speed_rad_s,
              mode_fractions: res.kinematics_summary.mode_fractions,
            },
            environment_probing: res.environment_probing,
            discrete_regimes: res.discrete_regimes,
            spatial_anomalies: res.spatial_map.anomalies,
            elapsed_ms: res.elapsed_ms,
          };
        },
      })
    );

    toolCtx.tools.register(
      defineTool({
        name: "algae_predict_cargo_delivery",
        description:
          "Predict the 20 s microfluidic physical transport Effective Payload Delivery curve D_eff(m_cargo) = N_inj * m_cargo * P_arrival(m_cargo) across payload levels to identify the inverted-U optimal cargo load per cell.",
        parameters: {
          species_preset: {
            type: "string",
            enum: ["haematococcus_motile", "chlamydomonas_wt", "pyramimonas_octopus", "custom"],
            description: "Species preset.",
          },
          profile_id: { type: "string", description: "Optional calibrated batch profile ID." },
          cell_diam_um: { type: "number", description: "Bare microalgae diameter in µm." },
          base_speed_um_s: { type: "number", description: "Unloaded baseline swimming speed in µm/s." },
          injected_cell_count: { type: "integer", description: "Number of injected biohybrid swimmers N_inj (default: 10000)." },
          max_cargo_load_pg: { type: "number", description: "Maximum cargo load in pg/cell to sweep." },
          chip_template: {
            type: "string",
            enum: ["straight_stenosis", "y_bifurcation", "u_bend", "micropillar_array"],
            description: "Candidate 2.5D microfluidic CAD template.",
          },
          channel_height_um: { type: "number", description: "Main channel vertical depth H in µm." },
          stenosis_height_um: { type: "number", description: "Constricted ridge or shallow branch depth in µm." },
          optical_mode: {
            type: "string",
            enum: ["none", "single_led", "zone_relay", "dual_angle"],
            description: "Optical fiber / LED guidance configuration.",
          },
          viscosity_ratio: { type: "number", description: "Qualitative medium viscosity ratio mu/mu_water (default: 1.0)." },
        },
        output: jsonOutput,
        async execute(args) {
          const res = await supervisor.callJson("/api/delivery", "POST", {
            species_preset: args.species_preset ?? "haematococcus_motile",
            profile_id: args.profile_id ?? null,
            cell_diam_um: args.cell_diam_um ?? null,
            base_speed_um_s: args.base_speed_um_s ?? null,
            injected_cell_count: args.injected_cell_count ?? 10000,
            max_cargo_load_pg: args.max_cargo_load_pg ?? null,
            chip_template: args.chip_template ?? "straight_stenosis",
            channel_height_um: args.channel_height_um ?? 30.0,
            stenosis_height_um: args.stenosis_height_um ?? 22.0,
            optical_mode: args.optical_mode ?? "zone_relay",
            viscosity_ratio: args.viscosity_ratio ?? 1.0,
          });
          const { geometry_preview: _g, rollout_trajectories: _r, ...compact } = res;
          return compact;
        },
      })
    );

    toolCtx.tools.register(
      defineTool({
        name: "algae_recommend_swimmer_params",
        description:
          "Reverse-recommend optimal microalgae material parameters (maximum bare cell diameter, minimum required free swimming speed, optimal cargo load pg/cell, Pareto frontier) for a target microfluidic environment.",
        parameters: {
          target_height_um: { type: "number", required: true, description: "Target minimum vertical channel gap H in µm." },
          target_width_um: { type: "number", description: "Target channel lateral width W in µm (default: 120)." },
          target_shear_s_inv: { type: "number", description: "Target ambient shear rate in s^-1 (default: 0.5)." },
          target_temperature_c: { type: "number", description: "Target ambient temperature in °C (default: 22.0)." },
          species_preset: {
            type: "string",
            enum: ["haematococcus_motile", "chlamydomonas_wt", "pyramimonas_octopus", "custom"],
            description: "Candidate microalgae species family.",
          },
          optical_mode: {
            type: "string",
            enum: ["none", "single_led", "zone_relay", "dual_angle"],
            description: "Optical guidance setup (default: zone_relay).",
          },
          viscosity_ratio: { type: "number", description: "Qualitative medium viscosity multiplier mu/mu_water (default: 1.0)." },
        },
        output: jsonOutput,
        async execute(args) {
          return await supervisor.callJson("/api/recommend", "POST", {
            target_height_um: args.target_height_um,
            target_width_um: args.target_width_um ?? 120.0,
            target_shear_s_inv: args.target_shear_s_inv ?? 0.5,
            target_temperature_c: args.target_temperature_c ?? 22.0,
            species_preset: args.species_preset ?? "haematococcus_motile",
            optical_mode: args.optical_mode ?? "zone_relay",
            viscosity_ratio: args.viscosity_ratio ?? 1.0,
          });
        },
      })
    );

    toolCtx.tools.register(
      defineTool({
        name: "algae_batch_analyze_folder",
        description:
          "Batch-analyze an entire folder of microscopy videos (.mp4/.avi/.tif) and TrackMate trajectory files (.csv/.xml), auto-pairing control recordings and exporting `algaeprobe_batch_summary.csv` and `algaeprobe_batch_report.md`.",
        parameters: {
          folder_path: { type: "string", required: true, description: "Absolute path to the experiment directory containing videos or CSV/XML files." },
          control_file_name: { type: "string", description: "Optional filename inside folder_path to use as the same-batch room-temperature control." },
          species_preset: {
            type: "string",
            enum: ["haematococcus_motile", "chlamydomonas_wt", "pyramimonas_octopus", "custom"],
            description: "Species preset (default: haematococcus_motile).",
          },
          profile_id: { type: "string", description: "Optional calibrated batch profile ID." },
          cell_diam_um: { type: "number", description: "Mean bare cell diameter in µm." },
          fps: { type: "number", description: "Default frame rate in Hz (default: 20)." },
          pixel_size_um: { type: "number", description: "Pixel size in µm/px (default: 1.0 for µm CSVs, set camera scale for videos)." },
        },
        output: jsonOutput,
        async execute(args) {
          return await supervisor.callJson("/api/batch_folder", "POST", {
            folder_path: args.folder_path,
            control_file_name: args.control_file_name ?? null,
            species_preset: args.species_preset ?? "haematococcus_motile",
            profile_id: args.profile_id ?? null,
            cell_diam_um: args.cell_diam_um ?? null,
            fps: args.fps ?? 20.0,
            pixel_size_um: args.pixel_size_um ?? 1.0,
          });
        },
      })
    );
  });
}

export default { name, apply };
