#!/usr/bin/env node
/**
 * Standalone launcher for laptops without DeepSeek Harness installed:
 * starts the lightweight CPU FastAPI server and opens http://127.0.0.1:18765 in the default browser.
 */

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import http from "node:http";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = dirname(__dirname);
const ENGINE_DIR = join(ROOT, "python_engine");
const PORT = Number(process.env.ALGAEPROBE_PORT || 18765);
const URL = `http://127.0.0.1:${PORT}`;

function resolvePy() {
  if (process.env.ALGAEPROBE_PYTHON && existsSync(process.env.ALGAEPROBE_PYTHON)) return process.env.ALGAEPROBE_PYTHON;
  const cands = process.platform === "win32"
    ? [join(ENGINE_DIR, ".venv", "Scripts", "python.exe")]
    : [join(ENGINE_DIR, ".venv", "bin", "python"), join(ROOT, "..", "cilia", ".venv", "bin", "python")];
  for (const c of cands) if (existsSync(c)) return c;
  return process.platform === "win32" ? "python" : "python3";
}

function openBrowser(url) {
  const cmd = process.platform === "win32" ? "cmd" : process.platform === "darwin" ? "open" : "xdg-open";
  const args = process.platform === "win32" ? ["/c", "start", "", url] : [url];
  spawn(cmd, args, { stdio: "ignore", detached: true }).unref();
}

const py = resolvePy();
console.log(`Starting AlgaeProbe Studio CPU Server at ${URL} using ${py}...`);
const child = spawn(py, [join(ENGINE_DIR, "server.py"), "--host", "127.0.0.1", "--port", String(PORT)], {
  cwd: ENGINE_DIR,
  env: { ...process.env, PYTHONPATH: ENGINE_DIR, OMP_NUM_THREADS: "4", MKL_NUM_THREADS: "4" },
  stdio: "inherit",
});

const timer = setInterval(() => {
  const req = http.get(`${URL}/api/health`, (res) => {
    if (res.statusCode === 200) {
      clearInterval(timer);
      console.log(`AlgaeProbe Studio ready -> ${URL}`);
      openBrowser(URL);
    }
    res.resume();
  });
  req.on("error", () => {});
}, 300);

process.on("SIGINT", () => {
  clearInterval(timer);
  child.kill("SIGTERM");
  process.exit(0);
});
