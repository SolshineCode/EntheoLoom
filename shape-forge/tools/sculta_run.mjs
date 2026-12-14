// Evaluate a Sculta-Pipe script strictly and export every named part, like `sculta eval --strict --scene`, but with
// files named in load("...") read from disk first (the npm CLI runs sandboxed and refuses filesystem imports; the
// Sculta MCP server preloads them the same way). Paths are taken as written, relative to the current folder.
//
//   node tools/sculta_run.mjs --out model.glb [--render preview.png] scene.sculta
//
// Exit codes follow the Sculta CLI: 0 ok, 1 script or file error, 2 bad usage, 3 strict check failed.
import { pathToFileURL } from "node:url";
import { readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const pkg = path.join(here, "..", "node_modules", "sculta-3d");

const args = process.argv.slice(2);
let out = null, render = null, src = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--out") out = args[++i];
  else if (args[i] === "--render") render = args[++i];
  else src = args[i];
}
if (!out || !src) {
  console.error("usage: node tools/sculta_run.mjs --out model.glb [--render preview.png] scene.sculta");
  process.exit(2);
}

const { loadSculta } = await import(pathToFileURL(path.join(pkg, "lib", "edge.mjs")).href);
const engine = await loadSculta(await readFile(path.join(pkg, "wasm", "sculta.wasm")));
const session = engine.createSession();
const code = await readFile(src, "utf8");

const re = /\b(?:load|import)\s*\(\s*(?:(?:path|file)\s*=\s*)?["']([^"']+)["']/g;
for (const m of code.matchAll(re)) {
  const key = m[1].trim();
  let bytes;
  try {
    bytes = await readFile(key);
  } catch {
    console.error(`ERR: load(): cannot read ${key} (from ${process.cwd()})`);
    process.exit(1);
  }
  session.insertAsset(key, bytes);
}

let obs;
try {
  obs = session.eval(code, { strict: true });
} catch (e) {
  const msg = String(e?.message ?? e);
  console.error("ERR: " + msg);
  process.exit(/invariant|non-manifold|WT=/.test(msg) ? 3 : 1);
}
console.log(obs.text);
if (/^ERR/.test(obs.text)) process.exit(1);
await writeFile(out, session.exportSceneBytes(path.extname(out).slice(1).toLowerCase()));
if (render) await writeFile(render, session.exportScenePngBytes(512, "quad"));
