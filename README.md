# HalluScope

HalluScope streams a real answer from the **Qwen2.5-1.5B base model** and measures the evidence for hallucination in its hidden states before generation ends. The dashboard shows all 28 transformer layers, the estimate from a validation-selected layer, and the observed prefix history. The probes learn from labeled English HaluEval answers.

## Open the hosted demo

Visit [HalluScope on Vercel](https://halluscope.vercel.app) and click **Open live demo**. Enter a question under **Live detection** or edit the two texts under **Compare answers**. The first generation loads the checkpoint into memory. Anyone with the site link can start the shared demo. Share the main URL because the underlying Streamlit session address can change.

The main page also provides a replay of a verified 16-token run, the recorded Paris/Lyon comparison and held-out measurements. These work independently of the live session. Drag the slider to inspect the last measured prefix at any token. To rebuild the recording on the original CPU setup, run `python export_web.py` with the project environment active. The exporter checks its output against the browser records before writing `web/results.json`.

The Vercel function uses project authentication to resume one named **halluscope-live** Sandbox and start Streamlit on port 8501. The sandbox has four CPU cores and 8 GB of RAM. A session lasts up to 45 minutes and shares the project's free usage quota. After a session ends, reopen the main URL and click **Open live demo** again. Bring the Windows copy to a presentation in case the cloud quota runs out. [Vercel Sandbox limits](https://vercel.com/docs/sandbox/pricing)

### Updating the hosted app

The website deploys from `web/` and `api/` with the Node dependencies in the repository root. The Python app runs from a separate persistent filesystem. To refresh the live code after a Python or probe change, use the signed-in Vercel CLI from the HalluScope folder with the intended commit checked out. Run this between demos because the last command stops the current session and saves its filesystem.

```powershell
git archive --format=tar --output=streamlit.tar HEAD -- .streamlit/config.toml app.py engine.py probes.py prepare_model.py heatmap.py comparison_panel.py artifacts/probes.npz requirements.txt
vercel sandbox copy --project halluscope streamlit.tar halluscope-live:/vercel/streamlit.tar
vercel sandbox exec --project halluscope halluscope-live -- tar -xf /vercel/streamlit.tar -C /vercel
vercel sandbox exec --project halluscope halluscope-live -- uv pip install --python /vercel/venv/bin/python --no-cache -r /vercel/requirements.txt
vercel sandbox exec --project halluscope halluscope-live -- /vercel/venv/bin/python /vercel/prepare_model.py
vercel sandbox stop --project halluscope halluscope-live
```

For a replacement sandbox, first create a persistent sandbox named `halluscope-live` with port 8501 published, 4 vCPUs, a 45-minute timeout and one retained snapshot. In the default image, run `uv venv --python 3.12 /vercel/venv` and `uv pip install --python /vercel/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu` before the update steps. The pinned checkpoint is downloaded and verified inside the sandbox.

## Run the Windows demo

Double-click **Launch HalluScope.cmd**. A console shows setup progress and opens the local dashboard in your browser. Keep the console open during the presentation. Press Ctrl+C there to stop the server. The usual address is [the local dashboard](http://127.0.0.1:8517/halluscope/).

The launcher finds or creates a project-local Python environment, installs missing dependencies, verifies the checkpoint, trains missing probes and starts Streamlit. It reuses the saved model and probe bundle on subsequent launches. The verified model, complete Python environment and trained bundle allow offline demonstrations on this laptop. A fresh installation needs 64-bit Python with pip, internet access for dependencies and the first model download, and several GB of free storage. The weight download alone is 3.09 GB. Copying a virtual environment to another Windows machine is unreliable. Recreate the environment there using the launcher.

Choose **Generate and inspect**. The model loads on the first request. The answer grows one token at a time. A new set of 28 estimates appears at answer tokens 1, 2, 4, 8, 16, 32, 64 and 128, if reached. Hover over the plots to inspect values. Open **Evaluation & method** for held-out measurements and exact split counts for the loaded artifact.

The **Layer-by-prefix heatmap** adds a column at each measured checkpoint. Follow a row to see how one layer's estimate changes, or compare layers vertically at the same prefix. Diamonds mark the validation-selected layer in each column. Both axes refer to the observed answer. All heatmaps use the same 0–1 risk scale.

## Compare two supplied answers

Open **Compare answers** and select **Compare supplied answers** to run the Paris/Lyon example. You can edit the question and both answers. Qwen reads both supplied texts using the research prompt. The display identifies the first differing Qwen token, shows the measured scores at matching checkpoints, and reports how many tokens each final estimate covers. Open **Inspect all 28 layers for both answers** for the two heatmaps.

The two inputs share a conditioning question. Identical answer-token prefixes should give matching scores up to numerical precision because Qwen uses causal attention. After the inputs diverge, a score change measures how the fitted probe responds to the wording. Either answer can receive the higher score. A short completed answer can also receive a separate endpoint estimate using the longest fitted cap. The heatmaps contain only the exact checkpoints each answer reached.

## What the measurement means

Each displayed score is the class-0 sigmoid score of a separately fitted logistic regression. The source labels are **0 = hallucinated** and **1 = true**. Higher values indicate stronger evidence toward the hallucinated class in this probe. Class balancing changes the fitted prior. A score of 0.80 does not establish an 80% chance that the claim is false. There is no calibration step or factuality oracle.

For an exact trained prefix, the headline estimate comes from the layer with the highest validation AUROC at that prefix. Ties use the lowest numbered layer. The dashboard holds that measured result between checkpoints. At natural EOS between checkpoints, the final estimate can use all emitted tokens with the longest fitted cap, matching its short-answer training rule. If a token or context budget interrupts the answer, the final estimate states how many tokens the latest exact checkpoint covered. EOS itself contributes no hidden state to the answer mean.

## Model and preprocessing

| Setting | Implementation |
| --- | --- |
| Model | Qwen/Qwen2.5-1.5B, base causal language model |
| Reproducible revision | 8faed761d45a263340a0528343f099c05c9a4323 |
| Official weights SHA-256 | a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796 |
| Research prompt | `Question: {question}\nAnswer:` followed by a space and the labeled answer for teacher forcing |
| Token boundary | Tokenize the combined string with special tokens enabled. Start the answer at the separately tokenized prompt length. Use the research 512-token context and an answer cap of 128. |
| Features | Mean over the first min(k, answer length) answer states, separately for each k. Layer indices 1–28 are the returned transformer representations. Position 0 in the hidden-state tuple is the embedding control and is excluded. The last returned state includes the model's final normalization. |
| Generation | Greedy decoding from the original base-model prompt with a key/value cache. Forward the emitted token before reading its hidden state. |
| Stored features | Prefix means stored as float16. The live scorer applies the same feature-storage precision. |
| Fit | Train-only standardization and class-balanced logistic regression for each prefix and layer. Seven transformer layers reuse the Week 5 regularization settings referenced by Week 6. The remaining 21 use the research fallback C = 0.01. |
| Selection | Per-prefix validation AUROC chooses one of 28 layers. Held-out test rows do not select the layer. |

The archived experiments identify the model repository by name. They do not record an immutable historical model revision. This implementation pins the verified official revision above. [Official model snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)

## Training and evaluation

The portable dataset in **data/halueval.csv** contains the 4,507 original HaluEval records with their existing IDs, labels and splits. The original class-0 / class-1 counts are 570 / 2,584 for training, 122 / 554 for validation and 123 / 554 for testing. The Windows MVP uses deterministic, class-balanced subsets of those splits, one seed and all 28 transformer layers. The paper's five-seed results use a different experiment. See [the research audit](RESEARCH_AUDIT.md).

Run the commands below in PowerShell from the HalluScope folder.

```powershell
# Resume the standard demonstration fit.
.\.venv\Scripts\python.exe training.py

# Train on complete original splits in a separate output directory.
.\.venv\Scripts\python.exe training.py --train-size 0 --val-size 0 --test-size 0 --output-dir artifacts\full --cache-dir artifacts\checkpoints

# Exercise the actual Streamlit submit button, plots, and a real generated answer.
.\.venv\Scripts\python.exe check_dashboard.py

# Launch the dashboard without automatically opening a browser.
& '.\Launch HalluScope.cmd' --no-browser
```

For a larger GPU fit, open [the training notebook](HalluScope-Colab.ipynb) in Google Colab, select a GPU runtime and run all cells. Grant access to Drive for checkpoints and select [the source and data ZIP](HalluScope-Colab-Input.zip) at the upload prompt. The default Colab fit uses 256 training, 64 validation and 64 test answers. The notebook downloads the resulting NPZ and keeps a copy in Drive. Google assigns the accelerator when one is available. [Colab runtime availability](https://research.google.com/colaboratory/faq.html)

**artifacts/probes.npz** contains numerical coefficients, intercepts, exact split IDs, model and software provenance, validation-selected layers, and per-layer evaluation. Loading it uses NumPy with pickling disabled. The AUROC intervals use 1,000 fixed-fit, within-class bootstrap resamples of the test answers. They describe test-sample uncertainty and omit variation from training, seed and layer selection. Freshly generated answers have no ground-truth label in the dashboard.

**artifacts/checkpoints/** stores one activation checkpoint per text pair and one fitted checkpoint per prefix. Completed writes are replaced atomically. Rerun the same command after interruption. Changes to the feature protocol, selected training rows or fitting configuration produce distinct cache keys. Set `HALLUSCOPE_BUNDLE` to the absolute path of another fitted NPZ before launching to inspect it. Close any running server before switching bundles.

## Demo materials

- [Presentation walkthrough and viva questions](DEMO_GUIDE.md)
- [Research provenance and compatibility audit](RESEARCH_AUDIT.md)
- [Local verification record](VERIFICATION.md)
