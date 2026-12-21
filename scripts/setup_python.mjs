#!/usr/bin/env node
/**
 * Cross-platform (Windows / macOS / Linux) lightweight CPU-only Python environment bootstrapper.
 * Ensures GPU-less wet-lab laptops download the ~150 MB CPU PyTorch wheel rather than 2.5 GB CUDA packages.
 */

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = dirname(__dirname);
const ENGINE_DIR = join(ROOT, "python_engine");
const VENV_DIR = join(ENGINE_DIR, ".venv");
const IS_WIN = process.platform === "win32";
const VENV_PY = IS_WIN ? join(VENV_DIR, "Scripts", "python.exe") : join(VENV_DIR, "bin", "python");

function run(cmd, args, opts = {}) {
  console.log(`> ${cmd} ${args.join(" ")}`);
  const r = spawnSync(cmd, args, { stdio: "inherit", cwd: ENGINE_DIR, ...opts });
  return r.status === 0;
}

function hasCmd(cmd, args = ["--version"]) {
  const r = spawnSync(cmd, args, { stdio: "ignore" });
  return r.status === 0;
}

const CORE_DEPS = [
  "numpy>=1.24",
  "scipy>=1.10",
  "opencv-python-headless>=4.8",
  "fastapi>=0.110",
  "uvicorn>=0.27",
  "python-multipart>=0.0.9",
];

function main() {
  console.log("=== AlgaeProbe Studio: Setting up lightweight CPU Python environment ===");

  if (hasCmd("uv")) {
    if (!existsSync(VENV_PY)) {
      if (!run("uv", ["venv", VENV_DIR])) process.exit(1);
    }
    const torchArgs = IS_WIN || process.platform === "linux"
      ? ["pip", "install", "--python", VENV_PY, "--index-url", "https://download.pytorch.org/whl/cpu", "torch"]
      : ["pip", "install", "--python", VENV_PY, "torch"];
    if (!run("uv", torchArgs)) process.exit(1);
    if (!run("uv", ["pip", "install", "--python", VENV_PY, ...CORE_DEPS])) process.exit(1);
  } else {
    const sysPy = IS_WIN ? (hasCmd("py", ["-3", "--version"]) ? "py" : "python") : "python3";
    const pyPrefix = sysPy === "py" ? ["-3"] : [];
    if (!existsSync(VENV_PY)) {
      if (!run(sysPy, [...pyPrefix, "-m", "venv", VENV_DIR])) process.exit(1);
    }
    run(VENV_PY, ["-m", "pip", "install", "--upgrade", "pip"]);
    const torchPipArgs = IS_WIN || process.platform === "linux"
      ? ["-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch"]
      : ["-m", "pip", "install", "torch"];
    if (!run(VENV_PY, torchPipArgs)) process.exit(1);
    if (!run(VENV_PY, ["-m", "pip", "install", ...CORE_DEPS])) process.exit(1);
  }

  console.log(`=== Python CPU engine ready at ${VENV_PY} ===`);
}

main();
