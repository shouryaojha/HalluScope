# Local verification record

The Windows demo trained 224 logistic regressions from real Qwen activations and served them in Streamlit. The held-out figures below come from the saved HalluScope fit. The browser measurements come from submitting a question to the running application.

## Environment and artifacts

| Item | Verified value |
| --- | --- |
| Computer | Intel Core i5-1334U, 10 cores / 12 logical processors, 16.85 GB installed RAM, Intel Iris Xe graphics |
| Runtime | Windows, Python 3.14.2, PyTorch 2.15.0+cpu, CUDA unavailable |
| Packages | Transformers 4.57.6, scikit-learn 1.9.1, Streamlit 1.68.0, Plotly 6.9.0, NumPy 2.5.5. The virtual environment passed `pip check`. |
| Model | Qwen/Qwen2.5-1.5B official base weights, SHA-256 verified, native bfloat16 on CPU |
| Data | 64 training, 24 validation and 24 test HaluEval answers. Each subset contains equal numbers of the two labels. |
| Trained bundle | `artifacts/probes.npz`, 2,643,426 bytes, SHA-256 `57844e54c536587e14b13f65c220ef2628fdc5105cbd740872e79e09fe26e2fb` |

All 166 original project files matched the supplied ZIP byte for byte. An independent check of the saved coefficients reproduced all 448 validation and test layer AUROCs. Split IDs and normalized questions were disjoint. A second training invocation recovered 112 of 112 activation files and all eight fitted prefix checkpoints. Its regenerated arrays and metadata exactly matched the delivered bundle. [Research audit](RESEARCH_AUDIT.md)

## Held-out pilot results

Each row uses the layer selected on validation at that prefix. Intervals are 95% class-stratified bootstrap intervals on the 24 test answers.

| Answer tokens | Selected layer | Test AUROC | 95% interval |
| ---: | ---: | ---: | ---: |
| 1 | 20 | 0.632 | 0.375–0.875 |
| 2 | 24 | 0.681 | 0.423–0.910 |
| 4 | 27 | 0.785 | 0.556–0.972 |
| 8 | 4 | 0.604 | 0.354–0.854 |
| 16 | 4 | 0.708 | 0.465–0.924 |
| 32 | 22 | 0.681 | 0.431–0.875 |
| 64 | 4 | 0.597 | 0.347–0.840 |
| 128 | 3 | 0.486 | 0.243–0.743 |

The question-only TF-IDF control reached **0.694** test AUROC (95% interval **0.458–0.917**) on the same test IDs. These small-sample results do not establish an advantage over the text control. At 128 tokens the point estimate is close to chance. The evaluation concerns supplied HaluEval answers. Accuracy on Qwen's own generations remains unmeasured.

## Browser demonstration

The one-click Windows launcher started the local server, and its app-specific health endpoint returned HTTP 200 with `ok`. A headless Edge session submitted **Why does the Moon have phases?** with a 16-token limit. The browser recorded a risk score while generation was still underway, all 28 final layer measurements, the two interactive charts, and the held-out evaluation view.

| Observed prefix | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected-layer risk | 0.602 | 0.522 | 0.743 | 0.514 | 0.517 |

At token 1 the default 0.50 display cutoff was crossed. At token 16, layer 4 supplied the final estimate of **0.517**. The token budget ended the run. Those are uncalibrated probe scores. The interface test also ran a separate five-token generation, checked that the last measured prefix was four tokens, and verified that an untrained dashboard displayed no scores. [Browser measurements](runtime/browser-verification.json) · [UI test log](runtime/dashboard-test.log)

As a check on token alignment, the training extractor separately read the actual generated answer under teacher forcing. Across its five measured prefixes, the largest absolute difference from the streamed headline scores was **0.00090**. Across all 28 final layer scores, the maximum difference was **0.00151**. Both executions used bfloat16 CPU model weights. [Numerical comparison](runtime/feature-parity.json)

![Actual live generation with layer scores and prefix history](runtime/live-dashboard.png)

![Held-out HaluEval evaluation in the dashboard](runtime/evaluation-dashboard.png)

## Supplied answers and the live heatmap

In **Compare answers**, Qwen read the two supplied responses to “What is the capital of France?” The example changes only “Paris” to “Lyon”. The two answers were each 16 tokens long and the city name was token 6. At the three earlier checkpoints, every one of the 28 layer scores matched across answers. The table gives the uncalibrated score from each prefix’s validation-selected layer.

| Answer tokens observed | Selected layer | Paris answer | Lyon answer |
| ---: | ---: | ---: | ---: |
| 1 | 20 | 0.5868 | 0.5868 |
| 2 | 24 | 0.5126 | 0.5126 |
| 4 | 27 | 0.8089 | 0.8089 |
| 8 | 4 | 0.5059 | 0.5042 |
| 16 | 4 | 0.5144 | 0.5142 |

At the first checkpoint after the city name, the incorrect Lyon answer received a slightly *lower* risk estimate. This pair illustrates both causal prefix alignment and a ranking error. It provides one demonstration case. [Browser measurements for the pair](runtime/comparison-verification.json)

The browser also displayed a partial heatmap while the Moon answer was still being generated, followed by the completed 28-row, five-column heatmap. Its last column matched the existing 28-layer bar chart exactly. The UI test exercised identical supplied answers and checked that running a comparison preserved the live answer. [Live browser measurements](runtime/browser-verification.json) · [UI checks](runtime/upgrade-test.log)

![Measured trajectories for the supplied Paris and Lyon answers](runtime/answer-comparison.png)

![All 28 layers across five observed prefixes during the Moon demonstration](runtime/live-heatmap.png)

## Colab

The GPU notebook and ZIP were checked for valid notebook syntax, ZIP integrity and byte identity with the local training code and HaluEval data. The recorded fit ran locally on CPU. No hosted Colab GPU run forms part of these results.
