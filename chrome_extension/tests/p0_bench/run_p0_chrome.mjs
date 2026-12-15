#!/usr/bin/env node
/**
 * Launch real Google Chrome 144 against COOP/COEP-enabled local P0 benchmark server,
 * run all WASM-SIMD (1T/2T/4T) and WebGPU Step-1 cases, and save p0_chrome_results.json.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXT_ROOT = path.resolve(__dirname, "../..");

const args = process.argv.slice(2);
const hops = Number(args.find((a) => a.startsWith("--hops="))?.split("=")[1] || 300);
const only = args.find((a) => a.startsWith("--only="))?.split("=")[1] || "";
const outName = args.find((a) => a.startsWith("--out="))?.split("=")[1] || "p0_chrome_results.json";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".json": "application/json; charset=utf-8",
};

let resolveDone;
const donePromise = new Promise((r) => (resolveDone = r));

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (req.method === "POST" && urlPath === "/progress") {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      try {
        const r = JSON.parse(body);
        if (r.skipped || r.error) {
          console.log(`  [${r.id}] ${r.skipped ? "SKIP: " + r.reason : "ERR: " + r.error}`);
        } else {
          console.log(
            `  [${r.id}] B=${r.block_frames || 1} ${r.provider}(gpuBuf=${!!r.gpu_resident}) delay=${r.algorithmic_delay_ms}ms | ` +
              `blk_p50=${r.block_p50_ms}ms p99/10ms=${r.p99_ms}ms RTF=${r.sustained_rtf} valid=${r.valid_audio} -> ${r.verdict}`
          );
        }
      } catch (_) {}
    });
    return;
  }
  if (req.method === "POST" && urlPath === "/result") {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end('{"ok":true}');
      resolveDone(JSON.parse(body));
    });
    return;
  }

  const rel = urlPath.replace(/^\/+/, "");
  const filePath = path.resolve(EXT_ROOT, rel);
  if (!filePath.startsWith(EXT_ROOT) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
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

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
const qs = new URLSearchParams({ hops: String(hops), warmup: "30" });
if (only) qs.set("only", only);
const targetUrl = `http://127.0.0.1:${port}/tests/p0_bench/bench.html?${qs.toString()}`;
console.log(`[P0] Server ready at ${targetUrl}`);

const tmpProfile = `/tmp/hc_p0_chrome_${Date.now()}`;
const chromeFlags = [
  "--headless=new",
  "--no-sandbox",
  "--disable-dev-shm-usage",
  "--enable-unsafe-webgpu",
  "--enable-features=Vulkan,UseSkiaRenderer",
  "--use-gl=angle",
  "--use-angle=vulkan",
  "--ignore-gpu-blocklist",
  `--user-data-dir=${tmpProfile}`,
  targetUrl,
];

const chrome = spawn("google-chrome", chromeFlags, { stdio: ["ignore", "ignore", "pipe"] });
let errLines = 0;
chrome.stderr.on("data", (d) => {
  if (errLines < 8) {
    const s = d.toString();
    if (s.includes("ERROR") || s.includes("WebGPU")) {
      errLines++;
      process.stderr.write("[chrome] " + s.slice(0, 220) + "\n");
    }
  }
});

const timeout = setTimeout(() => {
  console.error("[P0] Benchmark timed out after 10 minutes!");
  chrome.kill("SIGKILL");
  server.close();
  process.exit(2);
}, 600_000);

const payload = await donePromise;
clearTimeout(timeout);

const outPath = path.isAbsolute(outName) ? outName : path.join(__dirname, path.basename(outName));
fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, JSON.stringify(payload, null, 2));

chrome.kill("SIGTERM");
server.close();
setTimeout(() => {
  try { fs.rmSync(tmpProfile, { recursive: true, force: true }); } catch (_) {}
}, 300);
console.log("\n=== P0 REAL CHROME ENVIRONMENT ===");
console.log(JSON.stringify(payload.envInfo, null, 2));
console.log("\n=== P0 REAL CHROME BENCHMARK TABLE ===");
console.log("| Case | EP | T | Delay(ms) | Size(MB) | p50 | p95 | p99 | Max | RTF | Overrun% | Verdict |");
console.log("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
for (const r of payload.results || []) {
  if (r.error || r.skipped) {
    console.log(`| ${r.id} | ${r.provider || "-"} | ${r.threads || "-"} | - | - | - | - | - | - | - | - | ${r.error || r.reason} |`);
  } else {
    console.log(`| ${r.id} | ${r.provider} | ${r.threads} | ${r.algorithmic_delay_ms} | ${r.size_mb} | ${r.p50_ms} | ${r.p95_ms} | ${r.p99_ms} | ${r.max_ms} | ${r.sustained_rtf} | ${r.overrun_pct}% | ${r.verdict} |`);
  }
}
console.log(`\nSaved: ${outPath}`);
process.exit(0);
