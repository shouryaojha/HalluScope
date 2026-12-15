import { Sandbox } from "@vercel/sandbox";
import { setTimeout as delay } from "node:timers/promises";

async function ready(url) {
  try {
    const response = await fetch(new URL("/_stcore/health", url), {
      redirect: "error", cache: "no-store", signal: AbortSignal.timeout(3000),
    });
    return response.ok && (await response.text()).trim() === "ok";
  } catch {
    return false;
  }
}

async function startDemo() {
  // Only this pre-provisioned machine can be resumed. Visitor input never
  // reaches the command, environment, sandbox name or requested URL.
  const sandbox = await Sandbox.get({ name: "halluscope-live", resume: true });
  const url = sandbox.domain(8501);
  if (await ready(url)) return url;
  await sandbox.runCommand({
    cmd: "/usr/bin/flock",
    args: [
      "-n", "/tmp/halluscope.lock", "/vercel/venv/bin/python", "-m", "streamlit",
      "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0",
      "--server.headless=true", "--server.fileWatcherType=none",
      "--browser.gatherUsageStats=false", "--client.showErrorDetails=none",
    ],
    cwd: "/vercel",
    env: { HALLUSCOPE_THREADS: "4", HF_HUB_OFFLINE: "1" },
    detached: true,
  });
  const deadline = Date.now() + 45000;
  while (Date.now() < deadline) {
    await delay(1200);
    if (await ready(url)) return url;
  }
  throw new Error("Streamlit health check timed out");
}

let opening;
export default async function live(req, res) {
  res.setHeader("Cache-Control", "private, no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).end();
  }
  if (req.headers["x-halluscope"] !== "open" ||
      req.headers.origin !== "https://" + req.headers.host) {
    return res.status(403).end();
  }
  try {
    // Coalesce concurrent starts. flock also guards requests on other workers.
    opening ??= startDemo().finally(() => { opening = undefined; });
    const url = await opening;
    return res.status(200).json({ url });
  } catch (error) {
    console.error("HalluScope start failed", error.name, error.message);
    return res.status(503).json({ error: "Live session unavailable. Try again shortly." });
  }
}
