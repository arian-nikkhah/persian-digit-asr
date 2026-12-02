#!/usr/bin/env python3
"""
End-to-End Parity, Interactive Controls & Visual Browser Verifier
for ASR.AI Interactive Web Simulator.

Starts run_simulator.py locally, verifies HTTP 200 & MIME types, launches
headless Microsoft Edge via Chrome DevTools Protocol (CDP over aiohttp),
verifies 11/11 MATLAB R2024a parity across all built-in samples, tests live
sliders/scrubber/state chips/WAV file upload, audits all canvases for crisp
non-blank rendering, and captures full screenshots of Stages 1-5.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import aiohttp

SIM_ROOT = Path(__file__).resolve().parent.parent
EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def find_browser() -> Path:
    for p in EDGE_PATHS:
        if p.exists():
            return p
    raise FileNotFoundError("Microsoft Edge / Chrome executable not found.")


def find_free_port(start: int = 8865) -> int:
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class CdpClient:
    """Minimal async CDP WebSocket client powered by aiohttp."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws = ws
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.console_errors: list[str] = []
        self.console_warnings: list[str] = []
        self.page_exceptions: list[str] = []
        self.failed_requests: list[str] = []
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for msg in self.ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                if "id" in data:
                    fut = self._pending.pop(data["id"], None)
                    if fut and not fut.done():
                        if "error" in data:
                            fut.set_exception(RuntimeError(f"CDP error: {data['error']}"))
                        else:
                            fut.set_result(data.get("result", {}))
                elif "method" in data:
                    self._handle_event(data["method"], data.get("params", {}))
        except asyncio.CancelledError:
            pass

    def _handle_event(self, method: str, params: dict[str, Any]) -> None:
        if method == "Runtime.consoleAPICalled":
            ctype = params.get("type", "")
            args = params.get("args", [])
            text = " ".join(
                str(a.get("value", a.get("description", a.get("type", ""))))
                for a in args
            )
            if ctype == "error":
                self.console_errors.append(text)
            elif ctype == "warning":
                self.console_warnings.append(text)
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            exc = details.get("exception", {})
            desc = exc.get("description") or details.get("text") or str(details)
            self.page_exceptions.append(desc)
        elif method == "Log.entryAdded":
            entry = params.get("entry", {})
            if entry.get("level") == "error":
                self.console_errors.append(f"[Log] {entry.get('text', '')} ({entry.get('url', '')})")
        elif method == "Network.responseReceived":
            resp = params.get("response", {})
            status = resp.get("status", 200)
            url = resp.get("url", "")
            if status >= 400 and not url.endswith("/favicon.ico"):
                self.failed_requests.append(f"HTTP {status} {url}")
        elif method == "Network.loadingFailed":
            url = params.get("blockedReason") or params.get("errorText") or "loadingFailed"
            if not params.get("canceled"):
                self.failed_requests.append(f"LoadFailed: {url}")

    async def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        cid = self._next_id
        self._next_id += 1
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[cid] = fut
        await self.ws.send_json({"id": cid, "method": method, "params": params or {}})
        return await asyncio.wait_for(fut, timeout=30.0)

    async def evaluate(self, expression: str, await_promise: bool = True) -> Any:
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": await_promise,
                "returnByValue": True,
            },
        )
        if "exceptionDetails" in res:
            details = res["exceptionDetails"]
            exc = details.get("exception", {})
            raise RuntimeError(f"JS eval error: {exc.get('description') or details.get('text')}")
        return res.get("result", {}).get("value")

    async def screenshot(self, out_path: Path, full_page: bool = False) -> None:
        if full_page:
            scroll_h = await self.evaluate("Math.max(980, document.documentElement.scrollHeight)")
            await self.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": int(scroll_h), "deviceScaleFactor": 1, "mobile": False},
            )
            await asyncio.sleep(0.15)
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(res["data"]))
        if full_page:
            await self.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 980, "deviceScaleFactor": 1, "mobile": False},
            )

    async def close(self) -> None:
        self._reader_task.cancel()
        try:
            await self._reader_task
        except asyncio.CancelledError:
            pass
        await self.ws.close()


async def check_http_assets(base_url: str, manifest: dict[str, Any]) -> dict[str, Any]:
    expected_paths = [
        ("index.html", "text/html"),
        ("styles/main.css", "text/css"),
        ("js/app.js", "application/javascript"),
        ("js/pipeline_controller.js", "application/javascript"),
        ("js/dsp/audio_loader.js", "application/javascript"),
        ("js/dsp/filters_and_vad.js", "application/javascript"),
        ("js/dsp/mfcc_extractor.js", "application/javascript"),
        ("js/model/gmm_hmm_engine.js", "application/javascript"),
        ("js/viz/canvas_utils.js", "application/javascript"),
        ("js/viz/stage1_waveform.js", "application/javascript"),
        ("js/viz/stage2_filters.js", "application/javascript"),
        ("js/viz/stage3_vad.js", "application/javascript"),
        ("js/viz/stage4_mfcc.js", "application/javascript"),
        ("js/viz/stage5_hmm_decision.js", "application/javascript"),
        ("assets/models/baseline_gmm_hmm.json", "application/json"),
        ("assets/samples/samples_manifest.json", "application/json"),
    ]
    for s in manifest.get("samples", []):
        expected_paths.append((s["path"], "audio/wav"))

    results = []
    failures = []
    async with aiohttp.ClientSession() as session:
        for rel_path, expected_mime in expected_paths:
            url = f"{base_url}/{rel_path}"
            async with session.get(url) as resp:
                ct = resp.headers.get("Content-Type", "")
                body = await resp.read()
                ok = resp.status == 200 and expected_mime in ct and len(body) > 0
                item = {
                    "path": rel_path,
                    "status": resp.status,
                    "content_type": ct,
                    "bytes": len(body),
                    "ok": ok,
                }
                results.append(item)
                if not ok:
                    failures.append(item)

    return {"total": len(results), "passed": len(results) - len(failures), "failures": failures}


async def wait_for_http(url: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    async with aiohttp.ClientSession() as session:
        while time.monotonic() < deadline:
            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(0.15)
    raise TimeoutError(f"Server did not respond at {url}")


async def wait_for_cdp_ws(cdp_port: int, timeout: float = 15.0) -> str:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{cdp_port}/json/list"
    async with aiohttp.ClientSession() as session:
        while time.monotonic() < deadline:
            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        targets = await resp.json()
                        for t in targets:
                            if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                                return t["webSocketDebuggerUrl"]
            except Exception:
                pass
            await asyncio.sleep(0.2)
    raise TimeoutError(f"Edge CDP target did not appear on port {cdp_port}")


async def run_verification(screenshot_dir: Path) -> dict[str, Any]:
    http_port = find_free_port(8865)
    cdp_port = find_free_port(9322)
    base_url = f"http://127.0.0.1:{http_port}"

    manifest = json.loads((SIM_ROOT / "assets/samples/samples_manifest.json").read_text(encoding="utf-8"))
    matlab_ref = json.loads((SIM_ROOT / "assets/reference/matlab_reference.json").read_text(encoding="utf-8"))
    ref_by_id = {s["id"]: s for s in matlab_ref["samples"]}

    server_log = tmp_profile / "server.log" if False else Path(tempfile.gettempdir()) / "asr_sim_server.log"
    server_log_fh = open(server_log, "w", encoding="utf-8")
    server_proc = subprocess.Popen(
        [sys.executable, str(SIM_ROOT / "run_simulator.py"), "--host", "127.0.0.1", "--port", str(http_port), "--no-browser"],
        cwd=str(SIM_ROOT),
        stdout=server_log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )

    tmp_profile = Path(tempfile.mkdtemp(prefix="edge_asr_qa_"))
    browser_exe = find_browser()
    edge_proc = None
    cdp: CdpClient | None = None

    try:
        await wait_for_http(f"{base_url}/index.html")
        http_audit = await check_http_assets(base_url, manifest)

        edge_proc = subprocess.Popen(
            [
                str(browser_exe),
                "--headless=new",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={tmp_profile}",
                "--window-size=1440,980",
                "--force-device-scale-factor=1",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--autoplay-policy=no-user-gesture-required",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        ws_url = await wait_for_cdp_ws(cdp_port)
        async with aiohttp.ClientSession() as session:
            ws = await session.ws_connect(ws_url, max_msg_size=64 * 1024 * 1024)
            cdp = CdpClient(ws)

            await cdp.send("Page.enable")
            await cdp.send("Page.bringToFront")
            await cdp.send("Runtime.enable")
            await cdp.send("Log.enable")
            await cdp.send("Network.enable")
            await cdp.send("DOM.enable")
            await cdp.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 980, "deviceScaleFactor": 1, "mobile": False},
            )

            await cdp.send("Page.navigate", {"url": f"{base_url}/index.html"})

            # Wait for __ASR_SIM__ and initial pipeline result
            ready = await cdp.evaluate(
                """
                (async () => {
                  const deadline = Date.now() + 20000;
                  while (Date.now() < deadline) {
                    if (window.__ASR_SIM__ && window.__ASR_SIM__.getResult() && window.__ASR_SIM__.getResult().stage5) {
                      return true;
                    }
                    await new Promise(r => setTimeout(r, 100));
                  }
                  return false;
                })()
                """
            )
            if not ready:
                raise RuntimeError("App did not finish initializing within 20s")

            # 1. Check page text for forbidden jargon or raw LaTeX
            text_audit = await cdp.evaluate(
                """
                (() => {
                  const text = document.body.innerText || '';
                  const forbidden = ['project_config', 'D001', 'Charter', '.mat', 'models_saved', 'extract_mfcc', 'preprocess_utterance', '$$', '$x[n]', '\\\\frac'];
                  const found = forbidden.filter(tok => text.includes(tok));
                  const dir = document.documentElement.getAttribute('dir');
                  const lang = document.documentElement.getAttribute('lang');
                  const overflowX = document.documentElement.scrollWidth - window.innerWidth;
                  return { dir, lang, overflowX, foundForbidden: found };
                })()
                """
            )

            # 2. Run ALL 11 samples and compare against MATLAB reference
            parity_rows = []
            max_score_err = 0.0
            max_post_err = 0.0
            exact_pred_matches = 0
            exact_rank_matches = 0
            exact_vad_matches = 0
            exact_T_matches = 0
            any_nan_inf = False

            for s in manifest["samples"]:
                sid = s["id"]
                ref = ref_by_id[sid]
                print(f"[QA] Testing sample {sid}...", flush=True)
                js_out = await cdp.evaluate(
                    f"""
                    (async () => {{
                      const sim = window.__ASR_SIM__;
                      await sim.loadSampleById({json.dumps(sid)});
                      await new Promise(r => setTimeout(r, 80));
                      const res = sim.getResult();
                      const s3 = res.stage3;
                      const s4 = res.stage4;
                      const s5 = res.stage5;

                      let hasBad = false;
                      const checkArr = (arr) => {{
                        if (!arr) return;
                        for (let i = 0; i < arr.length; i++) {{
                          const v = arr[i];
                          if (Array.isArray(v) || ArrayBuffer.isView(v)) checkArr(v);
                          else if (typeof v === 'number' && !Number.isFinite(v)) hasBad = true;
                        }}
                      }};
                      checkArr(s4.features);
                      checkArr(s5.scores);
                      checkArr(s5.avgScores);
                      checkArr(s5.posteriorProbs);
                      checkArr(s5.frameLogLikTrace);
                      checkArr(s5.statePosteriors);

                      const badgeDigit = document.getElementById('badge-digit')?.textContent?.trim();
                      const badgeWord = document.getElementById('badge-word')?.textContent?.trim();

                      return {{
                        predDigit: s5.predDigit,
                        scores: Array.from(s5.scores),
                        avgScores: Array.from(s5.avgScores),
                        posteriorProbs: Array.from(s5.posteriorProbs),
                        confidence: s5.confidence,
                        rankingDigits: s5.ranking.map(r => r.digit),
                        T: s4.numFrames,
                        featDim: s4.featDim,
                        vadStartSample: s3.startSample,
                        vadEndSample: s3.endSample,
                        trimmedSamples: s3.info.trimmedSamples,
                        computeMs: res.computeMs,
                        hasBad,
                        badgeDigit,
                        badgeWord,
                      }};
                    }})()
                    """
                )

                score_diffs = [abs(js_out["scores"][i] - ref["scores"][i]) for i in range(10)]
                post_diffs = [abs(js_out["posteriorProbs"][i] - ref["posteriorProbs"][i]) for i in range(10)]
                s_err = max(score_diffs)
                p_err = max(post_diffs)
                max_score_err = max(max_score_err, s_err)
                max_post_err = max(max_post_err, p_err)

                ref_rank = sorted(range(10), key=lambda d: ref["scores"][d], reverse=True)
                pred_ok = js_out["predDigit"] == ref["predictedDigit"]
                rank_ok = js_out["rankingDigits"] == ref_rank
                vad_ok = (
                    js_out["vadStartSample"] == ref["vad"]["startSampleZeroBased"]
                    and js_out["vadEndSample"] == ref["vad"]["endSampleExclusive"]
                    and js_out["trimmedSamples"] == ref["vad"]["trimmedSamples"]
                )
                T_ok = js_out["T"] == ref["featureFramesT"]

                if pred_ok:
                    exact_pred_matches += 1
                if rank_ok:
                    exact_rank_matches += 1
                if vad_ok:
                    exact_vad_matches += 1
                if T_ok:
                    exact_T_matches += 1
                if js_out["hasBad"]:
                    any_nan_inf = True

                parity_rows.append(
                    {
                        "id": sid,
                        "trueDigit": ref["trueDigit"],
                        "matlabPred": ref["predictedDigit"],
                        "jsPred": js_out["predDigit"],
                        "predMatch": pred_ok,
                        "rankMatch": rank_ok,
                        "vadMatch": vad_ok,
                        "TMatch": T_ok,
                        "T": js_out["T"],
                        "maxScoreDiff": round(s_err, 6),
                        "maxPostDiff": round(p_err, 9),
                        "jsMargin": round(js_out["confidence"], 4),
                        "matlabMargin": round(ref["confidenceMargin"], 4),
                        "computeMs": round(js_out["computeMs"], 2),
                        "badgeDigit": js_out["badgeDigit"],
                        "hasBad": js_out["hasBad"],
                    }
                )

            # 3. Verify noisy sample spectral subtraction OFF vs ON effect
            noisy_specsub_check = await cdp.evaluate(
                """
                (async () => {
                  const sim = window.__ASR_SIM__;
                  await sim.loadSampleById('sample_noisy_spk07');
                  const onRes = sim.getResult();
                  const onMargin = onRes.stage5.confidence;
                  const onPred = onRes.stage5.predDigit;

                  const offRes = sim.controller.updateParams({ specsubEnabled: false, oversub: 0 });
                  const offMargin = offRes.stage5.confidence;
                  const offPred = offRes.stage5.predDigit;

                  sim.controller.resetParams();
                  return { onPred, onMargin, offPred, offMargin, boost: onMargin - offMargin };
                })()
                """
            )

            # Helper JS to fingerprint a canvas and check non-blank pixel diversity
            canvas_audit_js = """
            (canvasId) => {
              const c = document.getElementById(canvasId);
              if (!c) return { id: canvasId, exists: false };
              const rect = c.getBoundingClientRect();
              const ctx = c.getContext('2d');
              const w = c.width, h = c.height;
              if (!w || !h || rect.width < 10 || rect.height < 10) {
                return { id: canvasId, exists: true, cssW: rect.width, cssH: rect.height, w, h, nonBgRatio: 0, hash: '' };
              }
              const data = ctx.getImageData(0, 0, w, h).data;
              // Corner pixel as background reference
              const bgR = data[0], bgG = data[1], bgB = data[2];
              let nonBg = 0;
              let total = 0;
              let checksum = 0;
              const step = 4; // sample every 4th pixel for speed
              for (let i = 0; i < data.length; i += 4 * step) {
                total++;
                const dr = Math.abs(data[i] - bgR);
                const dg = Math.abs(data[i + 1] - bgG);
                const db = Math.abs(data[i + 2] - bgB);
                if (dr + dg + db > 18) nonBg++;
                checksum = (checksum * 31 + data[i] + data[i + 1] * 3 + data[i + 2] * 7) % 1000000007;
              }
              return {
                id: canvasId,
                exists: true,
                cssW: Math.round(rect.width),
                cssH: Math.round(rect.height),
                w,
                h,
                nonBgRatio: Number((nonBg / Math.max(1, total)).toFixed(4)),
                checksum,
              };
            }
            """

            # 4. Capture ALL 5 stages on clean sample_3 + noisy sample on Stages 2 & 3
            stage_canvases = {
                1: ["canvas-stage1-waveform"],
                2: ["canvas-stage2-preemph", "canvas-stage2-spectral"],
                3: ["canvas-stage3-vad"],
                4: ["canvas-stage4-window", "canvas-stage4-mel", "canvas-stage4-mfcc"],
                5: ["canvas-stage5-hmm", "canvas-stage5-scores"],
            }

            await cdp.evaluate("window.__ASR_SIM__.loadSampleById('sample_3')")
            await asyncio.sleep(0.2)

            stage_audits = {}
            for stage_num in range(1, 6):
                await cdp.evaluate(f"window.__ASR_SIM__.setActiveStage({stage_num})")
                # Wait extra for Stage 5 race bar animation to complete so screenshot shows final crisp bars
                await asyncio.sleep(2.4 if stage_num == 5 else 0.35)
                if stage_num == 5:
                    # Also select state S4 so the K=8 GMM inspector bottom band is highlighted cleanly
                    await cdp.evaluate("document.querySelector('#stage5-state-chips .state-chip[data-state=\"3\"]')?.click()")
                    await asyncio.sleep(0.25)

                canvases_info = []
                for cid in stage_canvases[stage_num]:
                    info = await cdp.evaluate(f"({canvas_audit_js})({json.dumps(cid)})")
                    canvases_info.append(info)

                overflow_x = await cdp.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                shot_path = screenshot_dir / f"stage{stage_num}_sample3.png"
                await cdp.screenshot(shot_path, full_page=True)
                stage_audits[f"stage{stage_num}"] = {
                    "canvases": canvases_info,
                    "overflowX": overflow_x,
                    "screenshot": str(shot_path),
                }

            # Capture Stage 2 & Stage 3 on noisy SPK07 sample to visually inspect noise removal & dominant-island VAD
            await cdp.evaluate("window.__ASR_SIM__.loadSampleById('sample_noisy_spk07')")
            await asyncio.sleep(0.2)
            for sn in (2, 3):
                await cdp.evaluate(f"window.__ASR_SIM__.setActiveStage({sn})")
                await asyncio.sleep(0.35)
                shot_path = screenshot_dir / f"stage{sn}_noisy_spk07.png"
                await cdp.screenshot(shot_path, full_page=True)
                stage_audits[f"stage{sn}_noisy"] = {"screenshot": str(shot_path)}

            # 5. Interactive Controls Live Test (Sliders, Frame Scrubber, State Chips, Digit Switch, WAV Upload)
            interactive_tests: dict[str, Any] = {}

            # Stage 2 sliders: alpha & oversub
            await cdp.evaluate("window.__ASR_SIM__.setActiveStage(2)")
            await asyncio.sleep(0.2)
            before_s2_pre = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage2-preemph')")
            before_s2_spec = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage2-spectral')")

            await cdp.evaluate(
                """
                (async () => {
                  const sa = document.getElementById('slider-alpha');
                  sa.value = '0.45';
                  sa.dispatchEvent(new Event('input', { bubbles: true }));
                  const so = document.getElementById('slider-oversub');
                  so.value = '2.5';
                  so.dispatchEvent(new Event('input', { bubbles: true }));
                  await new Promise(r => setTimeout(r, 200));
                })()
                """
            )
            after_s2_pre = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage2-preemph')")
            after_s2_spec = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage2-spectral')")
            s2_vals = await cdp.evaluate(
                "({ alphaText: document.getElementById('val-alpha').textContent, oversubText: document.getElementById('val-oversub').textContent, params: window.__ASR_SIM__.controller.getParams() })"
            )
            await cdp.evaluate("document.getElementById('btn-reset-stage2').click()")
            await asyncio.sleep(0.15)
            interactive_tests["stage2_sliders"] = {
                "preemphCanvasChanged": before_s2_pre["checksum"] != after_s2_pre["checksum"],
                "spectralCanvasChanged": before_s2_spec["checksum"] != after_s2_spec["checksum"],
                "alphaUpdated": s2_vals["alphaText"] == "0.45" and abs(s2_vals["params"]["alpha"] - 0.45) < 1e-6,
                "oversubUpdated": s2_vals["oversubText"] == "2.50" and abs(s2_vals["params"]["oversub"] - 2.5) < 1e-6,
            }

            # Stage 3 sliders: maxVadDb & hangover
            await cdp.evaluate("window.__ASR_SIM__.setActiveStage(3)")
            await asyncio.sleep(0.2)
            before_s3 = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage3-vad')")
            before_s3_trim = await cdp.evaluate("window.__ASR_SIM__.getResult().stage3.info.trimmedSamples")
            await cdp.evaluate(
                """
                (async () => {
                  const sv = document.getElementById('slider-vad-db');
                  sv.value = '-28';
                  sv.dispatchEvent(new Event('input', { bubbles: true }));
                  const sh = document.getElementById('slider-hangover');
                  sh.value = '18';
                  sh.dispatchEvent(new Event('input', { bubbles: true }));
                  await new Promise(r => setTimeout(r, 200));
                })()
                """
            )
            after_s3 = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage3-vad')")
            after_s3_trim = await cdp.evaluate("window.__ASR_SIM__.getResult().stage3.info.trimmedSamples")
            await cdp.evaluate("document.getElementById('btn-reset-stage3').click()")
            await asyncio.sleep(0.15)
            interactive_tests["stage3_sliders"] = {
                "vadCanvasChanged": before_s3["checksum"] != after_s3["checksum"],
                "trimmedSamplesChanged": before_s3_trim != after_s3_trim,
                "beforeTrim": before_s3_trim,
                "afterTrim": after_s3_trim,
            }

            # Stage 4 frame scrubber
            await cdp.evaluate("window.__ASR_SIM__.setActiveStage(4)")
            await asyncio.sleep(0.25)
            before_s4_mel = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage4-mel')")
            before_s4_win = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage4-window')")
            await cdp.evaluate(
                """
                (async () => {
                  const sf = document.getElementById('slider-frame');
                  const target = Math.min(Number(sf.max), 60);
                  sf.value = String(target);
                  sf.dispatchEvent(new Event('input', { bubbles: true }));
                  await new Promise(r => setTimeout(r, 200));
                })()
                """
            )
            after_s4_mel = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage4-mel')")
            after_s4_win = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage4-window')")
            s4_frame_text = await cdp.evaluate("document.getElementById('val-frame').textContent")
            interactive_tests["stage4_scrubber"] = {
                "melCanvasChanged": before_s4_mel["checksum"] != after_s4_mel["checksum"],
                "windowCanvasChanged": before_s4_win["checksum"] != after_s4_win["checksum"],
                "frameLabel": s4_frame_text,
            }

            # Stage 5 state chip + model digit inspection
            await cdp.evaluate("window.__ASR_SIM__.setActiveStage(5)")
            await asyncio.sleep(0.4)
            before_s5_hmm = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage5-hmm')")
            await cdp.evaluate(
                """
                (async () => {
                  document.querySelector('#stage5-state-chips .state-chip[data-state="5"]').click();
                  window.__ASR_SIM__.controller.setInspectDigit(2);
                  await new Promise(r => setTimeout(r, 200));
                })()
                """
            )
            after_s5_hmm = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage5-hmm')")
            s5_inspect = await cdp.evaluate("document.getElementById('s5-inspect-model').textContent")
            interactive_tests["stage5_inspector"] = {
                "hmmCanvasChanged": before_s5_hmm["checksum"] != after_s5_hmm["checksum"],
                "inspectLabel": s5_inspect,
            }

            # File upload test via real <input type="file"> using CDP DOM.setFileInputFiles
            await cdp.evaluate("window.__ASR_SIM__.setActiveStage(1)")
            await asyncio.sleep(0.15)
            doc = await cdp.send("DOM.getDocument")
            node = await cdp.send(
                "DOM.querySelector",
                {"nodeId": doc["root"]["nodeId"], "selector": "#audio-file-input"},
            )
            upload_wav = str((SIM_ROOT / "assets/samples/sample_5.wav").resolve())
            await cdp.send("DOM.setFileInputFiles", {"nodeId": node["nodeId"], "files": [upload_wav]})
            await asyncio.sleep(0.6)
            upload_check = await cdp.evaluate(
                """
                (() => {
                  const res = window.__ASR_SIM__.getResult();
                  return {
                    sourceText: document.getElementById('s1-source')?.textContent?.trim(),
                    badgeDigit: document.getElementById('badge-digit')?.textContent?.trim(),
                    predDigit: res?.stage5?.predDigit,
                    numSamples: res?.stage1?.numSamples,
                  };
                })()
                """
            )
            interactive_tests["wav_upload"] = {
                "passed": upload_check["predDigit"] == 5 and "sample_5.wav" in (upload_check["sourceText"] or ""),
                **upload_check,
            }

            # 6. FA <-> EN Language Switcher, LTR Layout, Canvas i18n & Persistence Check
            print("[QA] Testing FA -> EN language switcher, LTR layout & persistence...", flush=True)
            await cdp.evaluate("window.__ASR_SIM__.loadSampleById('sample_3')")
            await cdp.evaluate("window.__ASR_SIM__.setActiveStage(5)")
            await asyncio.sleep(2.2)

            initial_i18n = await cdp.evaluate(
                """
                (() => {
                  const btns = Array.from(document.querySelectorAll('#lang-switch button[data-lang]'));
                  return {
                    buttonLangs: btns.map(b => b.dataset.lang),
                    htmlLang: document.documentElement.lang,
                    htmlDir: document.documentElement.dir,
                    apiLang: window.__ASR_SIM__.getLang(),
                    badgeDigit: document.getElementById('badge-digit')?.textContent?.trim(),
                    badgeWord: document.getElementById('badge-word')?.textContent?.trim(),
                  };
                })()
                """
            )
            fa_scores_canvas = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage5-scores')")

            # Click EN button in topbar switcher
            await cdp.evaluate("document.querySelector('#lang-switch button[data-lang=\"en\"]').click()")
            await asyncio.sleep(0.45)

            en_after_toggle = await cdp.evaluate(
                """
                (() => {
                  const res = window.__ASR_SIM__.getResult();
                  return {
                    htmlLang: document.documentElement.lang,
                    htmlDir: document.documentElement.dir,
                    apiLang: window.__ASR_SIM__.getLang(),
                    storedLang: localStorage.getItem('asr_sim_lang'),
                    predDigitPreserved: res?.stage5?.predDigit === 3,
                    badgeDigit: document.getElementById('badge-digit')?.textContent?.trim(),
                    badgeWord: document.getElementById('badge-word')?.textContent?.trim(),
                    sample0Text: document.querySelector('#sample-select option[value="sample_0"]')?.textContent?.trim(),
                  };
                })()
                """
            )
            en_scores_canvas = await cdp.evaluate(f"({canvas_audit_js})('canvas-stage5-scores')")

            # Audit & capture all 5 stages in EN mode on sample_3
            en_stage_audits: dict[str, Any] = {}
            en_persian_leaks: dict[str, list[str]] = {}
            en_max_overflow = 0

            for stage_num in range(1, 6):
                await cdp.evaluate(f"window.__ASR_SIM__.setActiveStage({stage_num})")
                await asyncio.sleep(2.4 if stage_num == 5 else 0.35)
                if stage_num == 5:
                    await cdp.evaluate("document.querySelector('#stage5-state-chips .state-chip[data-state=\"3\"]')?.click()")
                    await asyncio.sleep(0.25)

                canvases_info = []
                for cid in stage_canvases[stage_num]:
                    info = await cdp.evaluate(f"({canvas_audit_js})({json.dumps(cid)})")
                    canvases_info.append(info)

                en_check = await cdp.evaluate(
                    """
                    (() => {
                      const overflowX = document.documentElement.scrollWidth - window.innerWidth;
                      const txt = document.body.innerText || '';
                      const matches = txt.match(/[\\u0600-\\u06FF]+/g) || [];
                      return { overflowX, persianTokens: Array.from(new Set(matches)).slice(0, 20) };
                    })()
                    """
                )
                en_max_overflow = max(en_max_overflow, en_check["overflowX"])
                if en_check["persianTokens"]:
                    en_persian_leaks[f"stage{stage_num}"] = en_check["persianTokens"]

                shot_path = screenshot_dir / f"stage{stage_num}_en_sample3.png"
                await cdp.screenshot(shot_path, full_page=True)
                en_stage_audits[f"stage{stage_num}_en"] = {
                    "canvases": canvases_info,
                    "overflowX": en_check["overflowX"],
                    "persianTokens": en_check["persianTokens"],
                    "screenshot": str(shot_path),
                }

            # Capture EN Stages 2 & 3 on noisy SPK07
            await cdp.evaluate("window.__ASR_SIM__.loadSampleById('sample_noisy_spk07')")
            await asyncio.sleep(0.2)
            for sn in (2, 3):
                await cdp.evaluate(f"window.__ASR_SIM__.setActiveStage({sn})")
                await asyncio.sleep(0.35)
                shot_path = screenshot_dir / f"stage{sn}_en_noisy_spk07.png"
                await cdp.screenshot(shot_path, full_page=True)
                en_stage_audits[f"stage{sn}_en_noisy"] = {"screenshot": str(shot_path)}

            # Reload page to verify localStorage persistence in EN, then switch back to FA
            await cdp.send("Page.reload", {"ignoreCache": True})
            await asyncio.sleep(0.4)
            reloaded_ready = await cdp.evaluate(
                """
                (async () => {
                  const deadline = Date.now() + 20000;
                  while (Date.now() < deadline) {
                    if (window.__ASR_SIM__ && window.__ASR_SIM__.getResult() && window.__ASR_SIM__.getResult().stage5) {
                      return true;
                    }
                    await new Promise(r => setTimeout(r, 100));
                  }
                  return false;
                })()
                """
            )
            persist_en = await cdp.evaluate(
                "({ reloadedReady: true, htmlLang: document.documentElement.lang, htmlDir: document.documentElement.dir, apiLang: window.__ASR_SIM__.getLang() })"
            ) if reloaded_ready else {"reloadedReady": False}

            await cdp.evaluate("document.querySelector('#lang-switch button[data-lang=\"fa\"]').click()")
            await asyncio.sleep(0.35)
            back_to_fa = await cdp.evaluate(
                "({ htmlLang: document.documentElement.lang, htmlDir: document.documentElement.dir, apiLang: window.__ASR_SIM__.getLang(), storedLang: localStorage.getItem('asr_sim_lang'), overflowX: document.documentElement.scrollWidth - window.innerWidth })"
            )
            fa_recheck_path = screenshot_dir / "stage1_fa_after_toggle.png"
            await cdp.screenshot(fa_recheck_path, full_page=True)

            i18n_tests = {
                "onlyTwoLangs": initial_i18n["buttonLangs"] == ["fa", "en"],
                "defaultFaRtl": initial_i18n["htmlLang"] == "fa" and initial_i18n["htmlDir"] == "rtl" and initial_i18n["apiLang"] == "fa",
                "switchedEnLtr": (
                    en_after_toggle["htmlLang"] == "en"
                    and en_after_toggle["htmlDir"] == "ltr"
                    and en_after_toggle["apiLang"] == "en"
                    and en_after_toggle["storedLang"] == "en"
                    and en_after_toggle["predDigitPreserved"]
                ),
                "enCanvasRedrew": fa_scores_canvas["checksum"] != en_scores_canvas["checksum"],
                "enMaxOverflowX": en_max_overflow,
                "enPersianLeaks": en_persian_leaks,
                "persistedEnOnReload": (
                    persist_en.get("reloadedReady") is True
                    and persist_en.get("htmlLang") == "en"
                    and persist_en.get("htmlDir") == "ltr"
                ),
                "switchedBackToFaRtl": (
                    back_to_fa["htmlLang"] == "fa"
                    and back_to_fa["htmlDir"] == "rtl"
                    and back_to_fa["apiLang"] == "fa"
                    and back_to_fa["storedLang"] == "fa"
                    and back_to_fa["overflowX"] <= 0
                ),
                "initial": initial_i18n,
                "enAfterToggle": en_after_toggle,
                "persistEn": persist_en,
                "backToFa": back_to_fa,
                "faRecheckScreenshot": str(fa_recheck_path),
            }

            report = {
                "http_audit": http_audit,
                "text_audit": text_audit,
                "parity_summary": {
                    "totalSamples": len(parity_rows),
                    "exactPredMatches": exact_pred_matches,
                    "exactRankMatches": exact_rank_matches,
                    "exactVadMatches": exact_vad_matches,
                    "exactTMatches": exact_T_matches,
                    "maxScoreDiff": round(max_score_err, 6),
                    "maxPostDiff": round(max_post_err, 9),
                    "anyNaNInf": any_nan_inf,
                },
                "noisy_specsub_check": noisy_specsub_check,
                "parity_rows": parity_rows,
                "stage_audits": stage_audits,
                "en_stage_audits": en_stage_audits,
                "interactive_tests": interactive_tests,
                "i18n_tests": i18n_tests,
                "browser_errors": {
                    "consoleErrors": cdp.console_errors,
                    "consoleWarnings": cdp.console_warnings,
                    "pageExceptions": cdp.page_exceptions,
                    "failedRequests": cdp.failed_requests,
                },
            }
            return report

    finally:
        if cdp is not None:
            if cdp.console_errors or cdp.page_exceptions or cdp.failed_requests:
                print("[QA-DIAG] console_errors:", cdp.console_errors, flush=True)
                print("[QA-DIAG] page_exceptions:", cdp.page_exceptions, flush=True)
                print("[QA-DIAG] failed_requests:", cdp.failed_requests, flush=True)
            try:
                await cdp.close()
            except Exception:
                pass
        if edge_proc is not None:
            edge_proc.terminate()
            try:
                edge_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                edge_proc.kill()
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        try:
            server_log_fh.close()
        except Exception:
            pass
        shutil.rmtree(tmp_profile, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end QA for ASR.AI Interactive Web Simulator")
    parser.add_argument(
        "--screenshots-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "asr_sim_screenshots",
        help="Directory to save 5-stage browser screenshots",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    report = asyncio.run(run_verification(args.screenshots_dir))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print crisp summary
    p = report["parity_summary"]
    b = report["browser_errors"]
    h = report["http_audit"]
    print(f"HTTP Audit: {h['passed']}/{h['total']} OK (failures={len(h['failures'])})")
    print(
        f"MATLAB Parity: pred={p['exactPredMatches']}/{p['totalSamples']}, "
        f"rank={p['exactRankMatches']}/{p['totalSamples']}, "
        f"VAD={p['exactVadMatches']}/{p['totalSamples']}, "
        f"T={p['exactTMatches']}/{p['totalSamples']}, "
        f"maxScoreDiff={p['maxScoreDiff']}, anyNaNInf={p['anyNaNInf']}"
    )
    print(f"Noisy SpecSub: {report['noisy_specsub_check']}")
    print(f"Text Audit: {report['text_audit']}")
    print(f"Interactive Tests: {json.dumps(report['interactive_tests'], ensure_ascii=False)}")
    print(
        f"Browser Errors: consoleErrors={len(b['consoleErrors'])}, "
        f"pageExceptions={len(b['pageExceptions'])}, failedRequests={len(b['failedRequests'])}"
    )
    for stage_key, info in report["stage_audits"].items():
        if "canvases" in info:
            cs = ", ".join(f"{c['id']}({c['cssW']}x{c['cssH']}, nonBg={c['nonBgRatio']})" for c in info["canvases"])
            print(f"  {stage_key}: overflowX={info['overflowX']} | {cs}")

    i18n = report["i18n_tests"]
    print(
        f"i18n FA/EN: onlyTwoLangs={i18n['onlyTwoLangs']}, defaultFaRtl={i18n['defaultFaRtl']}, "
        f"switchedEnLtr={i18n['switchedEnLtr']}, enCanvasRedrew={i18n['enCanvasRedrew']}, "
        f"enMaxOverflowX={i18n['enMaxOverflowX']}, enPersianLeaks={i18n['enPersianLeaks']}, "
        f"persistedEnOnReload={i18n['persistedEnOnReload']}, switchedBackToFaRtl={i18n['switchedBackToFaRtl']}"
    )
    for stage_key, info in report["en_stage_audits"].items():
        if "canvases" in info:
            cs = ", ".join(f"{c['id']}({c['cssW']}x{c['cssH']}, nonBg={c['nonBgRatio']})" for c in info["canvases"])
            print(f"  {stage_key}: overflowX={info['overflowX']}, persianTokens={info['persianTokens']} | {cs}")

    all_ok = (
        len(h["failures"]) == 0
        and p["exactPredMatches"] == p["totalSamples"]
        and not p["anyNaNInf"]
        and len(b["consoleErrors"]) == 0
        and len(b["pageExceptions"]) == 0
        and len(b["failedRequests"]) == 0
        and len(report["text_audit"]["foundForbidden"]) == 0
        and report["interactive_tests"]["wav_upload"]["passed"]
        and i18n["onlyTwoLangs"]
        and i18n["defaultFaRtl"]
        and i18n["switchedEnLtr"]
        and i18n["enCanvasRedrew"]
        and i18n["enMaxOverflowX"] <= 0
        and len(i18n["enPersianLeaks"]) == 0
        and i18n["persistedEnOnReload"]
        and i18n["switchedBackToFaRtl"]
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
