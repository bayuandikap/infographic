# Claymaker

Type a topic in a Google Colab notebook. Get a clay-style (claymation) infographic as a PNG. Total cost: **$0**.

- **Repository:** <https://github.com/bayuandikap/infographic>
- **Open in Colab (public repo):** <https://colab.research.google.com/github/bayuandikap/infographic/blob/main/claymaker.ipynb>
- **Project page:** <https://claymaker-project-page-lji4nd.freebuff.site> (source in the `site/` folder in this repo)

![Claymaker sample: Siklus Air, 1080x1350](assets/sample_1080x1350.png)

The picture above is the **mock-mode** output (code-rendered text, layout, and Pillow placeholder art). In Colab, the same layout receives real Z-Image-Turbo clay cutouts. All text is always drawn by HTML/CSS code, never by the image model.

## What it does

1. **Content.** A topic and language (default Indonesian) go to the Gemini API free tier. The answer is JSON validated with Pydantic: title, subtitle, 3–6 sections, footer. A hand-written JSON file also works, so the project still runs without an API key.
2. **Art.** One clay object per section plus one header illustration, with no text in the images. Z-Image-Turbo (Apache 2.0) runs in 4-bit NF4 on the free Colab T4. FP16 black images are detected. FLUX.2 klein 4B (Apache 2.0) is the fallback. One shared style suffix and a fixed seed are used.
3. **Layout.** `rembg` removes image backgrounds. Jinja fills an HTML/CSS template. Playwright screenshots it with Chromium to PNG at 1080×1350 (default) or 1080×1920.

## Zero-cost stack

| Part | Choice | Cost |
|---|---|---|
| Notebook + GPU | Google Colab free tier, T4 (16 GB VRAM) | $0 |
| Content | Gemini API free tier, `gemini-3.8-flash` | $0 |
| Art model | Z-Image-Turbo (Apache 2.0), fallback FLUX.2 klein 4B (Apache 2.0) | $0 |
| Layout | HTML/CSS + bundled OFL fonts + Playwright | $0 |
| Background removal | `rembg` with U²-Net | $0 |
| Repo + notebook + project page | GitHub + Freebuff Sites | $0 |

No billing account, paid GCP resource, or paid API is needed. Colab's free GPU is shared: availability and limits can change, and a session can stop early. Run long generations as one normal notebook cell. Do not use tunnels, SSH, or a web UI on Colab.

## Project layout

The repository root is the `claymaker` project:

```text
.
├── content.py              # Pydantic schema, Gemini client, mock content, JSON loader
├── art.py                  # prompts, cache, Z-Image-Turbo, FLUX fallback, mock art
├── layout.py               # Jinja + Playwright PNG renderer
├── cli.py                  # command line: --mock, JSON input, real mode
├── templates/
│   ├── infographic.html.j2 # 1080x1350 and 1080x1920 clay layout
│   └── fonts/              # Baloo 2 + Nunito (SIL OFL, licence files included)
├── claymaker.ipynb         # Colab notebook with #@param forms
├── examples/siklus_air.json
├── assets/                 # sample PNGs used by this README and the project page
├── tests/                  # pytest tests (no network, no GPU)
├── requirements.txt
├── site/                   # static project page (published online)
├── README.md
└── LICENSE
```

## 1. Push the code to GitHub

The code is live in the public repository at <https://github.com/bayuandikap/infographic> (branch `main`). To push new changes from this project copy:

```bash
git switch main
git push -u origin main
```

If `origin` is not set, add it first: `git remote add origin https://github.com/bayuandikap/infographic.git`. If Git asks for a login, use one of these:

```bash
# Option A: GitHub CLI
gh auth login
git push -u origin main

# Option B: HTTPS with a personal access token
# Username: bayuandikap
# Password: paste a personal access token (classic scope: repo)
```

If you cloned or copied the project somewhere else, push from that copy instead:

```bash
git init -b main
git add .
git commit -m "Build Claymaker"
git remote add origin https://github.com/bayuandikap/infographic.git
git push -u origin main
```

Important:

- Do **not** commit API keys, tokens, `.env`, `art_cache/`, `output/`, or `.venv/`. `.gitignore` already excludes them.
- If the remote has a README and the push is rejected, run `git pull --rebase origin main`, then push again. Do not force-push.
- If the repo is **private**, either (a) make it public so the one-click Colab link works, or (b) keep it private and add a Colab Secret named `GH_TOKEN` (fine-grained token with **Contents: Read**). The notebook then clones privately and removes the token from the remote URL right after.
- The repo name and owner are used in the Colab link above. If you rename the repo, update `REPO_URL` in the notebook setup form.

## 2. Set up the Gemini API key (free, no billing)

1. Sign in to [Google AI Studio](https://aistudio.google.com/apikey) with your Google account. Use the same account you want for Colab.
2. Click **Create API key**. If asked, create it in a project that has **no billing account**. Do not enable billing.
3. Copy the key. Never put it in a file, a notebook cell, this README, or a chat message.
4. Open the notebook in Colab (link at the top). Click the **key icon** in the left sidebar.
5. Add a secret named `GEMINI_API_KEY`. Paste the key as the value. Turn on **Notebook access** for this notebook.
6. Optional: add `GH_TOKEN` only if the repo is private (see above).

Notes on the free tier (checked 2026-12-26):

- The default model is **`gemini-3.8-flash`**. It has a free tier for input and output and supports structured JSON output. Gemini 3.8 Flash deprecates custom `temperature`/`top_p`, so Claymaker does not send them.
- Google now shows free-tier rate limits per project in AI Studio, not as fixed numbers in the docs. If you hit a limit, wait, or use a JSON file instead.
- The model can change. Set an environment variable `GEMINI_MODEL` in Colab before the generate cell, or use the `--model` option, if the default is retired.
- Free-tier prompts may be used by Google to improve products. Do not send private data.

## 3. Run in Colab (free T4)

1. Open <https://colab.research.google.com/github/bayuandikap/infographic/blob/main/claymaker.ipynb>. For a private repo, upload `claymaker.ipynb` to Colab or Drive instead; the one-click GitHub link needs a public repo.
2. Select **Runtime → Change runtime type → T4 GPU** (free). Save.
3. Click **Runtime → Run all**.
4. Grant Drive access only if you turn on the optional weight cache.
5. The default input is **Siklus Air**, 1080×1350. The notebook clones the repo, installs packages, asks Gemini for content, generates art, composes the PNG, shows it, and the last cell downloads it.

What happens on the first real run:

- `pip install -r requirements.txt` installs `diffusers`, `transformers`, `bitsandbytes`, `rembg`, Playwright, and the small Python packages. Chromium is installed for Playwright.
- Z-Image-Turbo downloads about 33 GB into the Colab disk (or the Drive folder if you enabled the cache). Colab's local disk is erased when the runtime ends.
- On a T4, a 768×768 image takes roughly 2–4 minutes with float32 compute. A 5-section infographic has 6 images; expect about 10–25 minutes, plus download time.
- Images are cached in `art_cache/`. If you change only the title, body, footer, layout, or size, the notebook reuses the cached cutouts and does not run the GPU again. A changed **visual** field, seed, or style creates a new cache entry.

### Notebook forms

| Field | Default | Meaning |
|---|---|---|
| `TOPIC` | `Siklus Air` | Any topic. |
| `LANGUAGE` | `Indonesian` | Title, subtitle, headings, bodies, footer. Visual descriptions stay in English. |
| `SIZE` | `1080x1350` | Or `1080x1920`. |
| `USE_GEMINI` | `True` | `False` uses built-in demo text, no API call. |
| `CONTENT_JSON` | empty | Path to a JSON file, for example `examples/siklus_air.json`. Skips Gemini. |
| `MOCK` | `False` | `True` uses Pillow placeholder art. No GPU, no model download, no API call. |
| `SEED` | `42` | Fixed seed for reproducible images. |
| `CACHE_WEIGHTS_IN_DRIVE` | `False` | Optional model weight cache. Checks free space first. |
| `MIN_FREE_GB` | `45` | Minimum free space required on Drive before using it. |

Examples:

- **No API key:** set `CONTENT_JSON = "examples/siklus_air.json"` and Run all.
- **Story size:** set `SIZE = "1080x1920"`.
- **Layout test without GPU:** set `MOCK = True` and Run all.
- **New topic with Gemini:** edit `TOPIC`, keep `USE_GEMINI = True`, Run all.

### Optional: cache model weights in Google Drive

1. In the Drive cache cell, set `CACHE_WEIGHTS_IN_DRIVE = True`.
2. Run all. The cell mounts Drive, reads free space on `/content/drive/MyDrive`, and compares it with `MIN_FREE_GB` (default 45 GB).
3. If there is not enough free space, it prints a warning and uses the local Colab disk instead.
4. If there is enough space, it uses `/content/drive/MyDrive/claymaker_weights` as the Hugging Face cache. A new runtime can reuse the weights, but Drive reads are slower than local disk.

## 4. Test locally in Google Cloud Shell (mock mode, no model download)

Cloud Shell has no GPU. Mock mode does not import `torch`, `diffusers`, or `rembg`, and it downloads no model weights.

```bash
git clone https://github.com/bayuandikap/infographic.git
cd infographic

python3 -m venv .venv
source .venv/bin/activate

# Small mock-only package set (no GPU packages, no model downloads)
pip install -q pydantic jinja2 pillow playwright google-genai pytest nbformat

python -m playwright install chromium
python -m playwright install-deps chromium    # add sudo if your user needs it

# Default size
python cli.py --mock --topic "Siklus Air" --size 1080x1350 --out output/mock.png

# Story size
python cli.py --mock --topic "Siklus Air" --size 1080x1920 --out output/mock_story.png

# Use a hand-written JSON file
python cli.py --mock --content-json examples/siklus_air.json --out output/mock_json.png
```

Open the PNG in the Cloud Shell file browser or download it from the terminal. Under `$HOME`, everything stays inside your home folder. No billing is enabled.

Run the tests (the rendering tests need Chromium and its system libraries):

```bash
pytest -q
```

If Chromium fails with `libglib-2.0.so.0: cannot open shared object file`, install the system libraries:

```bash
sudo python -m playwright install-deps chromium
```

The layout also writes a private temporary font configuration for Chromium, so it works on small containers where `/etc/fonts` is missing.

## 5. Use a hand-written JSON file (no API)

Create a file such as `my_topic.json`:

```json
{
  "title": "Fotosintesis",
  "subtitle": "Tumbuhan mengubah cahaya menjadi makanan.",
  "sections": [
    {
      "heading": "Cahaya Matahari",
      "body": "Daun menangkap energi cahaya matahari dengan klorofil yang memberi warna hijau.",
      "visual": "a smiling yellow clay sun shining on a big green clay leaf with visible fingerprints"
    },
    {
      "heading": "Air dan Karbon Dioksida",
      "body": "Akar menyerap air dari tanah. Daun mengambil karbon dioksida dari udara.",
      "visual": "blue clay raindrops falling on brown clay soil beside a small green sprout"
    },
    {
      "heading": "Makanan dan Oksigen",
      "body": "Tumbuhan membuat gula sebagai makanan dan melepaskan oksigen untuk kita hirup.",
      "visual": "a cute green clay plant holding a tiny golden clay apple and a blue clay bubble"
    }
  ],
  "footer": "Claymaker • Infografis pendidikan",
  "header_visual": "a cheerful clay garden with a big green leaf, bright sun, blue water drops, and tiny clouds"
}
```

Rules:

- Required fields: `title`, `subtitle`, `sections` (3–6), `footer`. Extra fields are rejected.
- Each section needs `heading`, `body`, and `visual`.
- `body` is a hard maximum of **20 words** (split on spaces).
- `visual` is **English only**, one clay object or small scene, no text in the image.
- `header_visual` is optional. If present, it should be an English description of the header clay scene. It keeps the header image stable when you edit human text.
- Character limits: title 80, subtitle 160, heading 80, footer 140, visual 400.
- The visual field is not shown in the infographic. It only goes to the image model.

Run it locally:

```bash
python cli.py --mock --content-json my_topic.json --size 1080x1350 --out output/fotosintesis.png
```

Run it in Colab: set `CONTENT_JSON = "my_topic.json"` and Run all. On Colab, upload the file to the project folder first (Files panel), use its path, or paste its content into `examples/` in your repo.

## 6. How the pipeline works

### Content

- `content.py` calls the **Gemini Interactions API**: `client.interactions.create(...)` with `response_format={"type": "text", "mime_type": "application/json", "schema": Infographic.model_json_schema()}`.
- Pydantic checks fields, section count, word limit, and extra keys. If the answer is invalid, Claymaker asks Gemini once to repair it.
- The API key stays in Colab Secrets or the `GEMINI_API_KEY` environment variable. It is never logged, saved, or committed. Error messages mask it.
- Current default model: `gemini-3.8-flash`, with `store=False` and low thinking.

### Art

- **Model:** [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), Apache 2.0, 6B parameters, `ZImagePipeline` from `diffusers`.
- **T4 settings:** 4-bit NF4 for the transformer and text encoder via bitsandbytes, float32 compute, 8 inference steps, guidance scale 0.0, 768×768, fixed seed 42. The T4 has no native bfloat16. Plain float16 can produce black images from NaN latents (Z-Image issue #14), so float32 compute is the safe default on T4. Ada and newer GPUs use bfloat16.
- **Black-image check:** Every generated image is checked. If a black image appears, Z-Image retries once with float32 compute, then the pipeline falls back to FLUX.2 klein 4B if needed.
- **Fallback:** [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), Apache 2.0, `Flux2KleinPipeline`, 4-bit NF4 attempt, 4 steps, guidance scale 1.0. The fallback is best-effort on a T4: the model is tuned for bfloat16 and needs roughly 13 GB VRAM. If it also runs out of memory, use the printed fix.
- **One shared style suffix** for every image:

  > handmade plasticine clay object, claymation stop-motion style, soft studio light, visible fingerprints and tool marks, pastel colors, plain light background, single centered subject, simple composition, no text, no letters, no words, no numbers, no logos, no watermark, no border

- **Background removal:** `rembg` removes the plain background, then the image is cropped to its alpha bounds. `--mock` skips `rembg`.
- **Cache:** The key is a SHA-256 of the visual prompt + style suffix + fixed seed + image size. It does not include headings, bodies, title, footer, or layout settings. Raw PNGs and cutouts are stored as `art_cache/<name>_<key>_raw.png` and `_cutout.png`. A cached cutout works even when the GPU is not loaded.
- **OOM:** Out-of-memory errors are caught. The message starts with `FIX:` and tells you to restart the Colab runtime, rerun, close other GPU notebooks, and keep the image size at 768.

### Layout

- The HTML template embeds Baloo 2 and Nunito (SIL Open Font License) plus the transparent PNGs as data URIs. The HTML is self-contained; no network is needed while rendering.
- Cards use pastel gradients, thick clay-like lower edges, soft shadows, inset highlights, and fingerprint-like decoration.
- A small script shrinks heading/body fonts and art inside each card, and the hero title if needed, until everything fits. If text still cannot fit, rendering stops with a clear layout error instead of cutting text off.
- Playwright launches Chromium headless with a private temporary font configuration and saves a 1080×1350 or 1080×1920 PNG. The debug HTML is saved next to the PNG.

## 7. Current docs check (2026-12-26)

| Topic | Official source | What Claymaker uses |
|---|---|---|
| Gemini free-tier model | [Gemini 3.8 Flash model page](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash), [pricing](https://ai.google.dev/gemini-api/docs/pricing?model=gemini-3.8-flash), [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) | `gemini-3.8-flash`; free input/output on the free tier; limits shown in AI Studio |
| Gemini API shape | [Text generation](https://ai.google.dev/gemini-api/docs/text-generation), [structured outputs](https://ai.google.dev/gemini-api/docs/structured-output) | `client.interactions.create`, `response_format` with Pydantic JSON schema, `interaction.output_text` |
| Z-Image | [Diffusers Z-Image docs](https://huggingface.co/docs/diffusers/en/api/pipelines/z_image), [model card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | `ZImagePipeline`, Apache 2.0, 8 steps, guidance 0 |
| FP16 black images | [Tongyi-MAI/Z-Image issue #14](https://github.com/Tongyi-MAI/Z-Image/issues/14) | Detect black output; float32 compute on T4 |
| 4-bit loading | [Diffusers bitsandbytes guide](https://huggingface.co/docs/diffusers/main/en/quantization/bitsandbytes) | `PipelineQuantizationConfig` / NF4 for transformer + text encoder |
| FLUX.2 klein 4B | [Model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [BFL docs](https://docs.bfl.ai/flux_2/flux2_overview) | Apache 2.0, `Flux2KleinPipeline`, 4 steps, fallback only |
| Colab rules | [Colab FAQ](https://research.google.com/colaboratory/faq.html) | Notebook cells only; no web UI, tunnels, SSH, remote desktop, or keep-alive tricks |
| Colab Secrets | [Colab Secrets guide](https://colab.research.google.com/notebooks/secrets.ipynb) | `from google.colab import userdata; userdata.get("GEMINI_API_KEY")` |
| Font licences | [Baloo 2](https://fonts.google.com/specimen/Baloo+2), [Nunito](https://fonts.google.com/specimen/Nunito) | SIL OFL; licence texts in `templates/fonts/` |

What changed from the original brief:

- The brief is **not outdated in a blocking way**. One API detail changed: current Gemini docs use the **Interactions API** (`client.interactions.create`), not the older `generate_content` example. Claymaker uses the current API.
- “Gemini API free tier” has no single fixed model name for all time. The current free text model used here is `gemini-3.8-flash`; free-tier rate limits are now shown per project in AI Studio instead of fixed published numbers.
- Free Colab T4 (16 GB) still works, but GPU availability is not guaranteed and free-tier resources are heavily restricted. The official FAQ bans SSH, remote desktops, web UIs that bypass the notebook, remote proxies, and other abuse. It does not list “keep-alive hacks” by name, but they fall under the same rules. Colab Secrets still work as described.

## 8. Verification status and limits

- **Verified locally:** mock mode produces correct 1080×1350 and 1080×1920 PNGs; the JSON path works; tests pass without network or GPU; caching with a fake generator is tested; the notebook's mock cells run and call the download step in a local harness.
- **Verified live (2026-12-26):** the code is pushed to <https://github.com/bayuandikap/infographic>. The repository, `claymaker.ipynb` (11 cells), `README.md`, `requirements.txt`, `LICENSE`, and both sample PNGs return HTTP 200, and the one-click Colab link returns HTTP 200.
- **Verified live (2026-12-26):** the project page at <https://claymaker-project-page-lji4nd.freebuff.site> serves the page, fonts, sample PNGs, and a 404 for missing paths. It renders with no console errors and no horizontal overflow at 1440 px and 390 px.
- **Not verified locally:** a real Z-Image-Turbo or FLUX.2 klein run on a Colab T4, a real Gemini API call with your key, and the Colab download in Google Colab. This development shell has no GPU and no Gemini key. The code handles OOM, black images, and fallback, but you must press Run all in Colab once to confirm the real path.
- **Colab link:** the repo is public, so the one-click link works. If you make it private later, add `GH_TOKEN` and open the notebook another way.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `GEMINI_API_KEY is missing` | Add the secret in Colab (key icon), enable notebook access, rerun. Or set `CONTENT_JSON` to a JSON file. |
| Gemini request failed / quota | Check the key, free-tier limits in AI Studio, and network. Wait, use another free model with `GEMINI_MODEL`, or use a JSON file. |
| `No GPU is available` | In Colab choose Runtime → Change runtime type → T4 GPU. In a CPU shell use `--mock` / `MOCK=True`. |
| GPU out of memory (`FIX:`) | Restart the Colab runtime, close other GPU notebooks, keep 768×768, Run all again. |
| Black images keep coming back | The pipeline retries with float32, then falls back to FLUX.2 klein. If both fail, restart the runtime and rerun. |
| `Text does not fit the canvas` | Shorten the title, headings, or body. Body must be 20 words or fewer. |
| `libglib-2.0.so.0: cannot open shared object file` | Run `sudo python -m playwright install-deps chromium` (or `python -m playwright install-deps chromium` if you do not need sudo). |
| Git clone fails in Colab | Make the repo public, or add `GH_TOKEN` with Contents: Read. Check `BRANCH = "main"`. |
| Notebook clone fails because repo is empty | Push this code first (section 1). |
| Drive cache warning | Free up Drive space to at least `MIN_FREE_GB` (45 GB), or leave the cache off. |
| Google Colab stops after a long time | Free runtimes have no guaranteed duration. Reconnect, Run all again, and keep the weight cache on Drive if needed. Cached images on the local disk are lost when the runtime ends. |

## Licences

- Code in this repository: MIT (see `LICENSE`).
- Z-Image-Turbo and FLUX.2 klein 4B: Apache 2.0 (model weights are downloaded, not included).
- Baloo 2 and Nunito fonts: SIL Open Font License 1.1; licence files are in `templates/fonts/`.
