/* Headless local-only UI smoke. Requires Chromium and Node 22+; no npm. */
"use strict";

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawn} = require("node:child_process");
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");

const [htmlFile, jsonFile] = process.argv.slice(2);
if (!htmlFile || !jsonFile) throw Error("Usage: node smoke_offline_grader.cjs review.html reviewer_A_EMPTY.json");
const reviewData = JSON.parse(fs.readFileSync(jsonFile, "utf8"));
const reviewItems = reviewData.queries.flatMap(query => query.items);
const expected = reviewItems.length;
const motionIndex = reviewItems.findIndex(item => item.animation);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "sr-offline-review-smoke-"));
const chrome = spawn("/usr/bin/chromium", [
  "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
  "--disable-background-networking", "--no-service-autorun", "--disable-extensions",
  "--remote-debugging-port=0", "--user-data-dir=" + profile, pathToFileURL(htmlFile).href,
], {stdio: "ignore"});
let ws = null, number = 1;
const waiting = new Map();
const sleep = ms => new Promise(ok => setTimeout(ok, ms));

async function waitUntil(check, timeout = 12000) {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    const found = await check();
    if (found) return found;
    await sleep(100);
  }
  throw new Error("Timed out waiting for browser state");
}
async function devtools(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = number++;
    waiting.set(id, {resolve, reject});
    ws.send(JSON.stringify({id, method, params}));
  });
}
async function evaluate(expression) {
  const message = await devtools("Runtime.evaluate", {
    expression, returnByValue: true, awaitPromise: true,
  });
  if (message.exceptionDetails) throw Error(JSON.stringify(message.exceptionDetails));
  return message.result.value;
}

async function run() {
  const portfile = path.join(profile, "DevToolsActivePort");
  const port = await waitUntil(() => {
    if (chrome.exitCode != null) throw Error("Chromium exited unexpectedly");
    return fs.existsSync(portfile) ? Number(fs.readFileSync(portfile, "utf8").split("\n")[0]) : 0;
  });
  const tabs = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
  const tab = tabs.find(x => x.type === "page");
  if (!tab) throw Error("No headless tab");
  ws = new WebSocket(tab.webSocketDebuggerUrl);
  ws.addEventListener("message", event => {
    const data = JSON.parse(event.data);
    if (data.id && waiting.has(data.id)) {
      const item = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.error) item.reject(Error(data.error.message));
      else item.resolve(data.result);
    }
  });
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, {once: true});
    ws.addEventListener("error", reject, {once: true});
  });
  await devtools("Page.enable");
  await devtools("Runtime.enable");
  await devtools("DOM.enable");
  await waitUntil(async () => (await evaluate("document.readyState")) === "complete");
  assert.match(await evaluate("document.getElementById('status').textContent"), /Choose your reviewer/);
  assert.equal(await evaluate("document.getElementById('save').disabled"), true);
  const root = await devtools("DOM.getDocument");
  let fileNode = await devtools("DOM.querySelector", {
    nodeId: root.root.nodeId, selector: "#sourceFile",
  });
  if (!fileNode.nodeId) throw Error("File input missing");
  await devtools("DOM.setFileInputFiles", {nodeId: fileNode.nodeId, files: [jsonFile]});
  await evaluate("document.getElementById('sourceFile').dispatchEvent(new Event('change',{bubbles:true}))");
  await waitUntil(async () => (await evaluate(
    "document.getElementById('review').hidden === false && document.getElementById('progress').max === " + expected
  )) === true);
  assert.equal(await evaluate("document.getElementById('progress').value"), 0);
  assert.equal(await evaluate("document.getElementById('review').hidden"), false);
  assert.match(await evaluate("document.getElementById('mediaPreview').getAttribute('src')"), /^images\/M-/);
  await waitUntil(async () => (await evaluate("document.getElementById('mediaPreview').naturalWidth")) > 0);
  assert.equal(await evaluate("document.getElementById('save').disabled"), false);
  await evaluate("document.querySelector('[data-grade=\"3\"]').click()");
  assert.equal(await evaluate("document.getElementById('progress').value"), 1);
  if (expected >= 3) {
    assert.equal(await evaluate("document.getElementById('position').textContent"), "Image 2 of " + expected);
    await evaluate("document.getElementById('previous').click()");
    assert.equal(await evaluate("document.getElementById('position').textContent"), "Image 1 of " + expected);
    await evaluate("document.getElementById('next').click()");
    assert.equal(await evaluate("document.getElementById('position').textContent"), "Image 2 of " + expected);
    await evaluate("document.getElementById('nextMissing').click()");
    assert.equal(await evaluate("document.getElementById('position').textContent"), "Image 3 of " + expected);
    await evaluate("document.getElementById('previous').click()");
    assert.equal(await evaluate("document.getElementById('position').textContent"), "Image 2 of " + expected);
  } else {
    assert.equal(await evaluate("document.getElementById('position').textContent"), "Image 1 of " + expected);
    assert.equal(await evaluate("document.getElementById('next').disabled"), true);
    await evaluate("document.getElementById('nextMissing').click()");
    assert.match(await evaluate("document.getElementById('status').textContent"), /All images graded/);
  }
  await devtools("Emulation.setDeviceMetricsOverride", {
    width: 390, height: 844, deviceScaleFactor: 1, mobile: true,
  });
  const dims = await evaluate("({page:document.documentElement.scrollWidth,width:window.innerWidth})");
  assert.ok(dims.page <= dims.width, "Horizontal overflow: " + JSON.stringify(dims));
  await devtools("Emulation.setDeviceMetricsOverride", {
    width: 320, height: 640, deviceScaleFactor: 1, mobile: true,
  });
  const narrow = await evaluate("({page:document.documentElement.scrollWidth,width:window.innerWidth})");
  assert.ok(narrow.page <= narrow.width, "Narrow mobile overflow: " + JSON.stringify(narrow));
  await devtools("Input.dispatchKeyEvent", {
    type: "keyDown", key: "2", code: "Digit2", windowsVirtualKeyCode: 50,
  });
  await devtools("Input.dispatchKeyEvent", {
    type: "keyUp", key: "2", code: "Digit2", windowsVirtualKeyCode: 50,
  });
  assert.equal(await evaluate("document.getElementById('progress').value"), Math.min(2, expected));
  // Headless downloads must never write into the user's ordinary Downloads.
  await devtools("Page.setDownloadBehavior", {behavior: "allow", downloadPath: profile});
  await evaluate("document.getElementById('save').click()");
  const download = await waitUntil(() => {
    const matches = fs.readdirSync(profile).filter(x => x.startsWith("reviewer_A_filled") && x.endsWith(".json"));
    return matches.length ? path.join(profile, matches[0]) : null;
  });
  const saved = JSON.parse(fs.readFileSync(download, "utf8"));
  assert.equal(saved.queries.flatMap(x => x.items).filter(x => x.grade !== null).length, Math.min(2, expected));
  assert.equal(saved.queries.flatMap(x => x.items).find(x => x.grade !== null).grade, expected >= 3 ? 3 : 2);
  await devtools("DOM.setFileInputFiles", {nodeId: fileNode.nodeId, files: [download]});
  await evaluate("document.getElementById('sourceFile').dispatchEvent(new Event('change',{bubbles:true}))");
  await waitUntil(async () => (await evaluate("document.getElementById('progress').value")) === Math.min(2, expected));
  assert.equal(await evaluate("document.getElementById('position').textContent"),
               "Image " + Math.min(3, expected) + " of " + expected);
  if (motionIndex >= 0) {
    for (let i = 0; i < expected; i++) {
      await evaluate("document.getElementById('previous').click()");
    }
    for (let i = 0; i < motionIndex; i++) {
      await evaluate("document.getElementById('next').click()");
    }
    const expectedMotion = reviewItems[motionIndex];
    assert.equal(await evaluate("document.getElementById('motionToggle').hidden"), false);
    assert.equal(await evaluate("document.getElementById('mediaPreview').getAttribute('src')"), expectedMotion.animation);
    await waitUntil(async () => (await evaluate("document.getElementById('mediaPreview').naturalWidth")) > 0);
    await evaluate("document.getElementById('motionToggle').click()");
    assert.equal(await evaluate("document.getElementById('mediaPreview').getAttribute('src')"), expectedMotion.image);
    assert.equal(await evaluate("document.getElementById('motionToggle').getAttribute('aria-pressed')"), "false");
    await evaluate("document.getElementById('motionToggle').click()");
    assert.equal(await evaluate("document.getElementById('mediaPreview').getAttribute('src')"), expectedMotion.animation);

    // Reduced-motion users start from the still poster, with opt-in playback.
    await devtools("Emulation.setEmulatedMedia", {
      features: [{name: "prefers-reduced-motion", value: "reduce"}],
    });
    await devtools("Page.reload", {ignoreCache: true});
    await waitUntil(async () => (await evaluate("document.readyState")) === "complete");
    const refreshed = await devtools("DOM.getDocument");
    fileNode = await devtools("DOM.querySelector", {
      nodeId: refreshed.root.nodeId, selector: "#sourceFile",
    });
    await devtools("DOM.setFileInputFiles", {nodeId: fileNode.nodeId, files: [download]});
    await evaluate("document.getElementById('sourceFile').dispatchEvent(new Event('change',{bubbles:true}))");
    await waitUntil(async () => (await evaluate(
      "document.getElementById('review').hidden === false"
    )) === true);
    for (let i = 0; i < expected; i++) {
      await evaluate("document.getElementById('previous').click()");
    }
    for (let i = 0; i < motionIndex; i++) {
      await evaluate("document.getElementById('next').click()");
    }
    assert.equal(await evaluate("document.getElementById('mediaPreview').getAttribute('src')"), expectedMotion.image);
    assert.equal(await evaluate("document.getElementById('motionToggle').getAttribute('aria-pressed')"), "false");
    await evaluate("document.getElementById('motionToggle').click()");
    assert.equal(await evaluate("document.getElementById('mediaPreview').getAttribute('src')"), expectedMotion.animation);
  }
  const malicious = JSON.parse(fs.readFileSync(jsonFile, "utf8"));
  malicious.queries[0].items[0].image = "https://example.net/private.png";
  const badfile = path.join(profile, "bad-review.json");
  fs.writeFileSync(badfile, JSON.stringify(malicious));
  await devtools("DOM.setFileInputFiles", {nodeId: fileNode.nodeId, files: [badfile]});
  await evaluate("document.getElementById('sourceFile').dispatchEvent(new Event('change',{bubbles:true}))");
  await waitUntil(async () => (await evaluate("document.getElementById('status').classList.contains('error')")) === true);
  assert.equal(await evaluate("document.getElementById('progress').value"), Math.min(2, expected));
  if (motionIndex >= 0) {
    const injected = JSON.parse(fs.readFileSync(jsonFile, "utf8"));
    injected.queries[0].items[0].animation = "https://example.net/leak.webp";
    const injectedFile = path.join(profile, "bad-motion.json");
    fs.writeFileSync(injectedFile, JSON.stringify(injected));
    await devtools("DOM.setFileInputFiles", {nodeId: fileNode.nodeId, files: [injectedFile]});
    await evaluate("document.getElementById('sourceFile').dispatchEvent(new Event('change',{bubbles:true}))");
    await waitUntil(async () => (await evaluate(
      "document.getElementById('status').classList.contains('error')"
    )) === true);
  }
  console.log("PASS: " + expected + " images; mouse/keyboard rating, export/resume, " +
    "local-path validation, mobile fits, motion candidates: " + (motionIndex >= 0));
}

run().then(
  () => shutdown(0),
  err => {console.error(err.stack || err); shutdown(1);}
);

function shutdown(code) {
  for (const item of waiting.values()) item.reject(Error("Browser closed"));
  waiting.clear();
  if (ws) ws.close();
  chrome.kill("SIGTERM");
  fs.rmSync(profile, {recursive: true, force: true});
  process.exitCode = code;
}
