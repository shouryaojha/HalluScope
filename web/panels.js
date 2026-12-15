function showAnswer(card, answer, mark, divergence) {
  const before = answer.tokens.slice(0, Math.min(divergence - 1, mark.k)).join("");
  const changed = document.createElement("mark");
  const future = document.createElement("span");
  future.className = "pair-future";
  future.textContent = answer.tokens.slice(mark.k).join("");
  let after = "";
  if (mark.k >= divergence) {
    changed.textContent = answer.tokens[divergence - 1];
    after = answer.tokens.slice(divergence, mark.k).join("");
  }
  card.querySelector("blockquote").replaceChildren(before, changed, after, future);
  card.querySelector("strong").textContent = mark.risk.toFixed(4);
}

export function renderCompare(container, compare) {
  const { a, b, common, divergence } = compare;
  const pairs = a.marks.map(left => [left, b.marks.find(right => right.k === left.k)])
    .filter(([, right]) => right);
  container.innerHTML = `
    <section class="pair-card">
      <h2></h2>
      <p class="pair-note">These recorded answers share their first ${common} tokens. The city changes at token ${divergence}.</p>
      <div class="pair-answers">
        <article><div class="pair-label">Answer A <strong></strong></div><blockquote></blockquote></article>
        <article><div class="pair-label">Answer B <strong></strong></div><blockquote></blockquote></article>
      </div>
      <p class="pair-caption" aria-live="polite"></p>
    </section>
    <section class="pair-card">
      <h3>Risk by answer length</h3>
      <p class="pair-note">Select a row to see what each probe had read. Faded words come later.</p>
      <table aria-label="Estimated risk by observed prefix">
        <thead><tr><th>Tokens</th><th>Layer</th><th>Score A</th><th>Score B</th><th>B − A</th></tr></thead>
        <tbody></tbody>
      </table>
      <p class="pair-note">Paris is correct. At the first reading after the city name, Lyon scored slightly lower.
        These uncalibrated scores can rank a wrong answer as less risky.</p>
    </section>`;
  container.querySelector("h2").textContent = compare.question;
  const cards = container.querySelectorAll(".pair-answers article");
  const body = container.querySelector("tbody");
  const caption = container.querySelector(".pair-caption");

  function select(index) {
    const [left, right] = pairs[index];
    showAnswer(cards[0], a, left, divergence);
    showAnswer(cards[1], b, right, divergence);
    caption.textContent = `Risk at ${left.k} ${left.k === 1 ? "token" : "tokens"} · Layer ${left.layer} · ` +
      (left.k < divergence ? "The probe saw identical text." : "The probe has seen each city name.");
    Array.from(body.rows).forEach((row, i) => {
      row.classList.toggle("pair-active", index === i);
      row.querySelector("button").setAttribute("aria-pressed", String(i === index));
    });
  }

  pairs.forEach(([left, right], index) => {
    const row = body.insertRow();
    const delta = right.risk - left.risk;
    row.innerHTML = `
      <th scope="row"><button type="button" aria-label="Inspect prefix of length ${left.k}">${left.k}</button></th>
      <td>${left.layer}</td><td>${left.risk.toFixed(4)}</td><td>${right.risk.toFixed(4)}</td>
      <td>${delta > 0 ? "+" : ""}${delta.toFixed(4)}</td>`;
    row.addEventListener("click", () => select(index));
  });
  const firstChanged = pairs.findIndex(([left]) => left.k >= divergence);
  select(firstChanged < 0 ? pairs.length - 1 : firstChanged);
}

function evaluationRow({ k, layer, auroc, ci }) {
  const [low, high] = ci;
  return `<tr class="${k ? "" : "eval-control"}">
    <th scope="row">${k ? k : "Question only"}<small>${k ? "Layer " + layer : "TF-IDF"}</small></th>
    <td><div class="eval-track" aria-hidden="true">
      <div class="eval-range" style="left:${low * 100}%;width:${(high - low) * 100}%"></div>
      <div class="eval-dot" style="left:${auroc * 100}%"></div>
    </div></td>
    <td>${auroc.toFixed(3)}<small>${low.toFixed(3)} – ${high.toFixed(3)}</small></td>
  </tr>`;
}

export function renderEvaluation(container, evaluation) {
  const { rows, counts, baseline } = evaluation;
  container.innerHTML = `
    <section class="eval-card">
      <h2>Held-out performance</h2>
      <p class="eval-note"><span></span> pilot · ${counts.train} training answers · ${counts.val} validation · ${counts.test} test</p>
      <table aria-label="Test AUROC and 95 percent bootstrap intervals">
        <thead><tr>
          <th>Token cap</th>
          <th><div class="eval-scale"><span>0</span><span>0.5 · Chance</span><span>1</span></div></th>
          <th>Test AUROC<small>95% interval</small></th>
        </tr></thead>
        <tbody>${rows.map(evaluationRow).join("")}${evaluationRow(baseline)}</tbody>
      </table>
      <p class="eval-note">Dots show how often the probe ranks a hallucinated answer above a true one.
        Lines show 95% intervals from 1,000 bootstrap samples. The small test set leaves the advantage
        over the question-only baseline uncertain.</p>
    </section>
    <section class="eval-card">
      <h3>How we tested the probes</h3>
      <p class="eval-note">Qwen read labeled answers. We averaged answer-token states up to each cap and trained
        one logistic regression per layer and cap. Validation scores determined which layer to display.
        The test results cover the supplied answers. Evaluating fresh generations requires independent labels.</p>
    </section>`;
  container.querySelector(".eval-note span").textContent = evaluation.dataset;
}
