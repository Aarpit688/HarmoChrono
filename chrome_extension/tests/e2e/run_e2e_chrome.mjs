#!/usr/bin/env node
/**
 * HarmoChrono Studio — Automated Real Google Chrome 144 End-to-End Test Runner.
 *
 * Launches 1 real Google Chrome 144 instance (COOP/COEP + WebGPU Vulkan + headless=new)
 * against a local server serving `chrome_extension/`, runs all audio/WebGPU/IndexedDB/UI
 * E2E suites, verifies zero HTTP 404s, and guarantees Chrome kill + temp profile cleanup.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXT_ROOT = path.resolve(__dirname, "../..");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".woff2": "font/woff2",
};

let resolveDone;
const donePromise = new Promise((r) => (resolveDone = r));
const missingAssets = [];

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];

  if (req.method === "POST" && urlPath === "/progress") {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      try {
        const d = JSON.parse(body);
        if (d.msg) console.log(" ", d.msg);
      } catch (_) {}
    });
    return;
  }

  if (req.method === "POST" && urlPath === "/result") {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      resolveDone(JSON.parse(body));
    });
    return;
  }

  const rel = decodeURIComponent(urlPath.replace(/^\/+/, ""));
  const filePath = path.resolve(EXT_ROOT, rel);
  if (!filePath.startsWith(EXT_ROOT) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    if (urlPath !== "/favicon.ico") missingAssets.push(urlPath);
    res.writeHead(404);
    res.end("Not found: " + urlPath);
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, {
    "Content-Type": MIME[ext] || "application/octet-stream",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
  });
  fs.createReadStream(filePath).pipe(res);
});

const tmpProfile = `/tmp/hc_e2e_chrome_${Date.now()}_${process.pid}`;
let chrome = null;
let timeout = null;

try {
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  const targetUrl = `http://127.0.0.1:${port}/tests/e2e/e2e.html`;
  console.log(`[E2E] Server ready at ${targetUrl}`);

  const chromeFlags = [
    "--headless=new",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--autoplay-policy=no-user-gesture-required",
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan,UseSkiaRenderer",
    "--use-gl=angle",
    "--use-angle=vulkan",
    "--ignore-gpu-blocklist",
    `--user-data-dir=${tmpProfile}`,
    targetUrl,
  ];

  chrome = spawn("google-chrome", chromeFlags, { stdio: ["ignore", "ignore", "pipe"] });
  let errLines = 0;
  chrome.stderr.on("data", (d) => {
    if (errLines < 8) {
      const s = d.toString();
      if (s.includes("ERROR") || s.includes("WebGPU") || s.includes("CONSOLE")) {
        errLines++;
        process.stderr.write("[chrome] " + s.slice(0, 240) + "\n");
      }
    }
  });

  const payload = await new Promise((resolve, reject) => {
    timeout = setTimeout(() => reject(new Error("E2E test timed out after 180s")), 180_000);
    donePromise.then(resolve);
    chrome.once("exit", (code) => {
      if (code !== 0 && code !== null) {
        reject(new Error(`Chrome exited prematurely with code ${code}`));
      }
    });
  });
  clearTimeout(timeout);

  const outPath = path.join(__dirname, "e2e_results.json");
  const fullPayload = { ...payload, missingAssets };
  fs.writeFileSync(outPath, JSON.stringify(fullPayload, null, 2));

  console.log("\n=== REAL CHROME 144 E2E SUMMARY ===");
  for (const r of payload.results || []) {
    console.log(`  [${r.pass ? "PASS" : "FAIL"}] ${r.name} (${r.ms} ms) ${r.pass ? JSON.stringify(r.details) : r.error}`);
  }
  console.log(`  Missing HTTP assets (404): ${missingAssets.length}${missingAssets.length ? " -> " + missingAssets.join(", ") : ""}`);
  console.log(`  Saved report: ${outPath}`);

  if (!payload.allPassed || missingAssets.length > 0) {
    process.exitCode = 1;
  }
} finally {
  if (timeout) clearTimeout(timeout);
  if (chrome && !chrome.killed) {
    try {
      chrome.kill("SIGTERM");
    } catch (_) {}
    await new Promise((r) => setTimeout(r, 400));
    try {
      if (!chrome.killed) chrome.kill("SIGKILL");
    } catch (_) {}
  }
  server.close();
  try {
    fs.rmSync(tmpProfile, { recursive: true, force: true });
  } catch (_) {}
}
