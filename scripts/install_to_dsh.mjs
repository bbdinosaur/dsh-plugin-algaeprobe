#!/usr/bin/env node
/**
 * 1-click installer / uninstaller mounting `dsh-plugin-algaeprobe` into DeepSeek Harness (`dsh`).
 * Works on Windows, macOS, and Linux.
 */

import { spawnSync } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = dirname(__dirname);
const PKG_NAME = "dsh-plugin-algaeprobe";

function resolveDshHome() {
  return process.env.DSH_HOME || join(homedir(), ".dsh");
}

function hasCmd(cmd, args = ["--version"]) {
  const r = spawnSync(cmd, args, { stdio: "ignore", shell: process.platform === "win32" });
  return r.status === 0;
}

function runDsh(args, quiet = false) {
  if (!quiet) console.log(`> dsh ${args.join(" ")}`);
  const r = spawnSync("dsh", args, {
    stdio: quiet ? "ignore" : "inherit",
    shell: process.platform === "win32",
  });
  return r.status === 0;
}

function linkDirectlyWithoutPnpm(profDir) {
  const nmDir = join(profDir, "node_modules");
  mkdirSync(nmDir, { recursive: true });
  const linkDst = join(nmDir, PKG_NAME);
  try {
    if (lstatSync(linkDst)) {
      rmSync(linkDst, { recursive: true, force: true });
    }
  } catch {
    // linkDst does not exist yet
  }
  // 'junction' works on Windows without Administrator privileges and behaves as 'dir' on macOS/Linux
  symlinkSync(PLUGIN_ROOT, linkDst, "junction");
  console.log(`Linked '${PKG_NAME}' -> ${linkDst} (zero-pnpm direct junction mode)`);
}

function mountIntoProfile(profileName) {
  const dshHome = resolveDshHome();
  const profDir = join(dshHome, "profiles", profileName);
  const pkgJsonPath = join(profDir, "package.json");

  // Materialize profile folder if user hasn't run `dsh web` once yet
  if (!existsSync(pkgJsonPath) && hasCmd("dsh")) {
    runDsh([profileName, "--dump-config"], true);
  }
  if (!existsSync(pkgJsonPath)) {
    throw new Error(
      `Profile manifest not found at ${pkgJsonPath}. Ensure DeepSeek Harness ('dsh') is installed.`
    );
  }

  // 1. Link package into profile node_modules (via pnpm if installed, else zero-dependency junction)
  const linkSpec = `link:${PLUGIN_ROOT}`;
  if (hasCmd("pnpm") && hasCmd("dsh")) {
    if (!runDsh(["plugin", "--profile", profileName, "add", linkSpec])) {
      linkDirectlyWithoutPnpm(profDir);
    }
  } else {
    linkDirectlyWithoutPnpm(profDir);
  }

  // 2. Ensure `dependencies` and `dsh.profile.bundles` in profile package.json include `dsh-plugin-algaeprobe`
  const pkg = JSON.parse(readFileSync(pkgJsonPath, "utf8"));
  pkg.dependencies = pkg.dependencies || {};
  pkg.dependencies[PKG_NAME] = linkSpec;
  pkg.dsh = pkg.dsh || {};
  pkg.dsh.profile = pkg.dsh.profile || {};
  const bundles = Array.isArray(pkg.dsh.profile.bundles) ? pkg.dsh.profile.bundles : [];
  if (!bundles.includes(PKG_NAME)) {
    bundles.push(PKG_NAME);
  }
  pkg.dsh.profile.bundles = bundles;
  writeFileSync(pkgJsonPath, JSON.stringify(pkg, null, 2) + "\n", "utf8");
  console.log(`Mounted '${PKG_NAME}' into ${pkgJsonPath} -> dsh.profile.bundles`);

  // 3. Copy SKILL.md into $DSH_HOME/skills/algaeprobe-wetlab/SKILL.md for skill discovery
  const skillSrc = join(PLUGIN_ROOT, "SKILL.md");
  if (existsSync(skillSrc)) {
    const skillDstDir = join(dshHome, "skills", "algaeprobe-wetlab");
    mkdirSync(skillDstDir, { recursive: true });
    copyFileSync(skillSrc, join(skillDstDir, "SKILL.md"));
  }
}

function unmountFromProfile(profileName) {
  const dshHome = resolveDshHome();
  const profDir = join(dshHome, "profiles", profileName);
  const pkgJsonPath = join(profDir, "package.json");
  if (!existsSync(pkgJsonPath)) return;

  const pkg = JSON.parse(readFileSync(pkgJsonPath, "utf8"));
  if (pkg?.dsh?.profile?.bundles) {
    pkg.dsh.profile.bundles = pkg.dsh.profile.bundles.filter((b) => b !== PKG_NAME);
  }
  if (pkg?.dependencies?.[PKG_NAME]) {
    delete pkg.dependencies[PKG_NAME];
  }
  writeFileSync(pkgJsonPath, JSON.stringify(pkg, null, 2) + "\n", "utf8");

  if (hasCmd("pnpm") && hasCmd("dsh")) {
    runDsh(["plugin", "--profile", profileName, "remove", PKG_NAME]);
  }
  const linkDst = join(profDir, "node_modules", PKG_NAME);
  try {
    if (lstatSync(linkDst)) rmSync(linkDst, { recursive: true, force: true });
  } catch {
    // already gone
  }
  console.log(`Unmounted '${PKG_NAME}' from dsh profile '${profileName}'.`);
}

const action = process.argv[2] || "install";
const targetProfile = process.argv[3] || "web";

if (action === "uninstall") {
  unmountFromProfile(targetProfile);
} else {
  mountIntoProfile(targetProfile);
  console.log(`\nSuccess! Start DeepSeek Harness Web UI via:\n  dsh web\nand open the '🧪 微藻工作台' tab or ask DeepSeek to batch-analyze your videos/CSVs.`);
}
