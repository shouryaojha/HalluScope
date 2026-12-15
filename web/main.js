import { renderCompare, renderEvaluation } from "./panels.js";

const byId = id => document.getElementById(id);
const live = byId("live");
live.addEventListener("click", async () => {
  live.disabled = true;
  byId("status").textContent = "Opening the Qwen session… A cold start may take a minute.";
  try {
    const response = await fetch("/api/live", {
      method: "POST",
      headers: { "X-HalluScope": "open" },
      signal: AbortSignal.timeout(90000),
    });
    if (!response.ok) throw new Error("Session unavailable");
    const { url } = await response.json();
    const target = new URL(url);
    if (target.protocol !== "https:" || !target.hostname.endsWith(".vercel.run")) {
      throw new Error("Unexpected session host");
    }
    byId("status").textContent = "Ask your own question in Streamlit";
    location.assign(target.href);
  } catch {
    byId("status").textContent = "Live session unavailable. Retry in a moment or explore the recorded run below.";
  } finally {
    live.disabled = false;
  }
});

function replay(run, layers) {
  const slider = byId("scrub");
  const play = byId("replay");
  const length = run.tokens.length;
  let timer;
  let current;
  byId("question").textContent = run.question;
  slider.max = length;

  function showLayer(index) {
    const note = index + 1 === current.layer ? " · Selected on validation" : "";
    byId("reading").textContent =
      "Layer " + (index + 1) + " · Estimated risk " + current.scores[index].toFixed(4) + note;
  }

  const bars = Array.from({length: layers}, (_, i) => {
    const bar = document.createElement("button");
    bar.className = "bar";
    const label = document.createElement("span");
    label.textContent = i + 1;
    bar.append(document.createElement("i"), label);
    for (const event of ["mouseenter", "focus", "click"]) {
      bar.addEventListener(event, () => showLayer(i));
    }
    byId("bars").append(bar);
    return bar;
  });

  function pause() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = Number(slider.value) === length ? "Replay" : "Play";
  }

  const checkpoints = run.marks.map(mark => {
    const button = document.createElement("button");
    button.textContent = mark.k;
    button.setAttribute("aria-label", "Show score at " + mark.k + " tokens");
    button.addEventListener("click", () => {
      render(mark.k);
      pause();
    });
    byId("checkpoints").append(button);
    return button;
  });

  function render(n) {
    slider.value = n;
    byId("position").textContent = n + " / " + length + " tokens";
    byId("text").textContent = run.tokens.slice(0, n).join("");
    const mark = run.marks.findLast(item => item.k <= n);
    if (current === mark) return;
    current = mark;
    byId("risk").textContent = mark.risk.toFixed(3);
    byId("source").textContent = "Layer " + mark.layer + " · " + mark.k +
      (mark.k === 1 ? " token scored" : " tokens scored");
    bars.forEach((bar, i) => {
      bar.firstChild.style.height = mark.scores[i] * 100 + "%";
      bar.classList.toggle("selected", i + 1 === mark.layer);
      bar.setAttribute("aria-label", "Layer " + (i + 1) + ", score " + mark.scores[i].toFixed(4));
    });
    checkpoints.forEach((button, i) => {
      button.setAttribute("aria-pressed", String(run.marks[i] === mark));
    });
    showLayer(mark.layer - 1);
  }

  slider.addEventListener("input", () => {
    pause();
    render(Number(slider.value));
  });
  play.addEventListener("click", () => {
    if (timer) return pause();
    if (Number(slider.value) === length) render(1);
    play.textContent = "Pause";
    timer = setInterval(() => {
      render(Number(slider.value) + 1);
      if (Number(slider.value) >= length) pause();
    }, 480);
  });
  render(length);
  return pause;
}

async function init() {
  const response = await fetch("/results.json");
  if (!response.ok) throw new Error("Missing results");
  const data = await response.json();
  const pause = replay(data.run, data.layers);
  renderCompare(byId("compare"), data.compare);
  renderEvaluation(byId("evaluation"), data.evaluation);
  byId("load-status").hidden = true;
  byId("run").hidden = false;
  const buttons = document.querySelectorAll("nav button");
  for (const button of buttons) {
    button.addEventListener("click", () => {
      pause();
      for (const tab of buttons) {
        tab.setAttribute("aria-pressed", String(button === tab));
        byId(tab.dataset.panel).hidden = button !== tab;
      }
    });
  }
}

init().catch(() => {
  byId("load-status").textContent = "The recording could not load. Refresh the page to try again.";
});
