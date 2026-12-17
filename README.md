# Qwen3.8-Flash-Next Uncensored (EXL3 4.0 bpw v3 + DFlash2, 1M Context) on Apple M5 Ultra

**[Live Telemetry Dossier (`20261217-141828-logic`)](https://recipes.c21r.com/target/qwen38-flashnext-uncensored-exl3-m5/20261217-141828-logic/)** | **[10-Question Logic Gate (Before/After + CoT)](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/)** | **[Recipe Mirror (`recipes.c21r.com`)](https://recipes.c21r.com/recipe/qwen38-flashnext-uncensored-exl3-m5-ultra/)**

Full-Hessian EXL3 (`4.00 bpw`, `mul1` codebook, TensorFold EXL3 quantizer v3) quantization of [`orcarouter/Qwen3.8-Flash-Next-Uncensored`](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) running natively with a **1M (`1,048,576`) context window** on a single **256 GB Apple M5 Ultra** via TensorFold Metal 4 NAX (`0c19d7c5dd` on `feat/qwen38-exl3-metal4-latest`), paired with **DFlash2** speculative drafting ([`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)), native vision, optional PDF rendering (`--vision-pdf`), and disk-mapped FP8 PLE.

## Headline Results (`20261217-141828-logic` vs `dc7a409a` Baseline)

| Metric | Baseline (`dc7a409a`, Q8) | Tuned (`0c19d7c5dd`, Q4_g32 NAX) | Delta |
|---|---:|---:|---:|
| **Speculative drafted (avg)** | `120.8 tok/s` | **`192.8 tok/s`** | **`+59.6%`** |
| **Plain undrafted (avg)** | `78.0 tok/s` | **`93.5 tok/s`** | **`+19.9%`** |
| **Speedup** | `1.55x` | **`2.06x`** | `+0.51x` (`+32.9%`) |
| **Verify round latency** | `25.4 ms/rnd` | **`17.3 ms/rnd`** | **`-31.9%`** |
| **Speculative greedy parity** | `4/4` | **`4/4` exact** | `3.34 tok/rnd`, `62%` acc |
| **Logic (thinking off / on)** | `10/10` / `10/10` | **`10/10` / `10/10`** | `184.0` / `120.2 tok/s` (peak `270.8` on `code-trace`) |
| **GSM8K-50 (thinking off)** | `49/50` (`142.8 tok/s`) | **`49/50` (`194.7 tok/s`)** | **`+36.3%` tok/s** |
| **MMLU-57 (thinking off)** | `50/57` (`105.6 tok/s`) | **`48/57` (`120.4 tok/s`)** | `5` cut vs `3` cut |
| **Prefill (4.4k / 17.5k / 35.0k)** | - | **`3,412 / 3,095 / 2,979 tok/s`** | `1.29s / 5.66s / 11.74s` |
| **Vision / Tools / Structured** | - | **`6/6` / `5/5` / `18/18` (`12/12` parity)** | Hermes PASS (`19.0s`) |

Need 0-ULP bit-exact parity with the Q8 backbone? Set `TF_QWEN4_Q4_BACKBONE=0` and `TF_QWEN4_Q4_NAX=0` while keeping the other flags (retains the concurrent-encoder, unfused EXL3, and DFlash2 draft wins with zero target-logit change).

## Weights & Artifacts

| Artifact | Source / Status | Size on Disk | Pinned Revision |
|---|---|---:|---|
| **Base BF16 model** | [`orcarouter/Qwen3.8-Flash-Next-Uncensored`](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) | `~336 GB` | `32ad330823b0b384ee6fc314a9792c7fc1e97e88` |
| **EXL3 `4.0 bpw` v3 checkpoint** | Reproduce locally via [`run_quant_v3.sh`](run_quant_v3.sh) (not yet uploaded to Hugging Face) | `128.08 GB` (`119.3 GiB`) | `65.90 GB` experts + `62.17 GB` other (`51.2 GB` FP8 PLE) |
| **Drafter (`DFlash2`)** | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) | `~1.1 GiB` | `a22a1744e85c17364dcc54a6a420af7135d4c7f6` |

*(For a pre-uploaded official-base checkpoint using the same v3 quantizer format, see [`BobClawblaw/Qwen3.8-Flash-Next-EXL3-4bpw`](https://huggingface.co/BobClawblaw/Qwen3.8-Flash-Next-EXL3-4bpw).)*

## Quantization Recipe

- **Architecture:** 48 layers (36 GDN linear + 12 QSA sparse attention), `hidden_size = 2560`, 512 routed experts, top-10, `moe_intermediate_size = 640`, `shared_expert_intermediate_size = 640`, `vocab_size = 248320`, native vision tower, FP8 PLE table (`ple_layers = [1]`).
- **Quantizer backend:** `BobClawblaw/TensorFold` branch [`feat/exl3-quant-v3`](https://github.com/BobClawblaw/TensorFold/tree/feat/exl3-quant-v3) (`cab1fa667d8c9bf74ba965dc5daad469c50b3491`, `tools/exl3_quant/bridge_v3.py` + `zig/build/exl3_quant.zig`).
- **Routed experts (`73,728` `mul1` tensors, `65.90 GB`):** EXL3 `4.00 bpw` (`mul1`, `halves=8`), `qep=True`, `exact=True`, `per_group_g=True`, `intra_tile_weights=True`, `block_actorder=True`, `refine_pass=False`, `48 x 1024 = 49,152` calibration tokens.
- **Per-layer quality ([`evidence/conversion_stats.json`](evidence/conversion_stats.json)):** `113.1 min` total on 1x M5 Ultra; `gu_snr` mean `22.50 dB` (range `22.05-22.65 dB`, mean proxy `0.04351`); `dn_snr` mean `22.73 dB` (range `22.50-23.01 dB`, mean proxy `0.05620`).
- **Non-expert weights (`62.17 GB`):** Backbone, MTP head, and vision tower stored verbatim in BF16 (backbone quantized on-the-fly at load); PLE stored as 8 FP8 E4M3 shards (`amax = 0.0894`, quantized in `125.3s`).
- **Context config:** `text_config.max_position_embeddings = 1048576` (native RoPE, no YaRN override).

## Engine Optimizations (`0c19d7c5dd`)

All flags below are opt-in (default `0`) on [`feat/qwen38-exl3-metal4-latest`](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen38-exl3-metal4-latest):

- `TF_QWEN4_CONCURRENT=1`: Switches compute encoder from `.serial` to `.concurrent`, removing 301 full device-flush barriers per round (0-ULP bit-exact).
- `TF_QWEN4_EXL3_UNFUSED=2`: Unfused `m8` EXL3 MoE path (avoids dual-die `coherent(device)` + `seq_cst` stalls, saves `~1.0-1.2 ms/rnd`, 0-ULP bit-exact).
- `TF_QWEN4_Q4_BACKBONE=4`: On-the-fly affine `Q4_1` (`g32`) dense/HC/shared layers with 8-SG `hc_down`, keeping `lm_head`, routers, `k`, `v`, indexer, and `block_inject` in Q8/BF16.
- `TF_QWEN4_Q4_NAX=3`: Metal 4 NAX `matmul2d(16, 32, 16)` tile-major Q4 (`sk16/sk8/sk8`) chosen strictly from `(n, k)` for exact greedy parity between `r=1` and `r=2..16`.
- `TF_QWEN4_DFLASH_Q4=6` + `TF_QWEN4_DFLASH_VOCAB=98304`: Draft-only `Q4_g32` NAX body + Q6 NAX head + 98k vocab cap (lossless to target distribution).
- `TF_METAL4_SPIN_US=2000`, `TF_ADAPTIVE_DEPTH=1`, `TF_INDEXED_SUFFIX=1`, `TF_SUFFIX_VOTE=1`, `TF_PLE_READAHEAD=0`.

## Quick Start

### 1. Raise macOS GPU Wired Memory Limit

On a 256 GB Mac Studio, raise `iogpu.wired_limit_mb` to `235520` (230 GiB) at boot:

```bash
sudo sysctl -w iogpu.wired_limit_mb=235520
```

### 2. Build TensorFold Native (Zig 0.17.0, macOS Metal 4)

```bash
git clone --branch feat/qwen38-exl3-metal4-latest https://github.com/BobClawblaw/TensorFold.git ~/github/TensorFold-qwen38-latest
cd ~/github/TensorFold-qwen38-latest
git checkout 0c19d7c5ddc297836671acf19e8212f7cdb2900b
zig build native -Doptimize=ReleaseFast
```

*(If cloning via the static mirror when GitHub is unavailable, substitute `https://recipes.c21r.com/git/TensorFold.git`.)*

Optional shared libraries placed in `zig-out/native/lib/` (or `~/.local/lib/`) enable extra features automatically in `serve_target.sh`:
- `libtfgrammar.dylib`: JSON schema / regex structured output constraints.
- `libturbojpeg.0.dylib` and `libwebpdecoder.3.dylib`: JPEG and WebP decoding for `--vision` (PNG is built in).
- `libpdfium.dylib`: Inline PDF rendering via `--vision-pdf` (also requires `libturbojpeg.0.dylib`).
- `libtfvideo.dylib`: Video input support (when built).

### 3. Download Drafter & Prepare Checkpoint

```bash
hf download incoai/Qwen3.8-Flash-Next-DFlash2 \
  --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 \
  --local-dir ~/models/Qwen3.8-Flash-Next-DFlash2

hf download orcarouter/Qwen3.8-Flash-Next-Uncensored \
  --revision 32ad330823b0b384ee6fc314a9792c7fc1e97e88 \
  --local-dir ~/models/Qwen3.8-Flash-Next-Uncensored

# Quantize routed experts to EXL3 4.0 bpw v3 (mul1) using run_quant_v3.sh
```

### 4. Serve on `0.0.0.0:8888`

```bash
TENSORFOLD_API_KEY="change-me" ./serve_target.sh up 8888
./serve_target.sh status 8888
```

### 5. Boot on Startup (macOS `LaunchDaemon`)

To start automatically at boot before GUI login (and survive logouts/crashes), copy [`launchd/com.tensorfold.qwen38-exl3.daemon.example.plist`](launchd/com.tensorfold.qwen38-exl3.daemon.example.plist) to `/Library/LaunchDaemons/com.tensorfold.qwen38-exl3.plist`, replace `YOUR_USER` and `YOUR_API_KEY`, and install it owned by `root:wheel` with mode `600`:

```bash
sudo cp launchd/com.tensorfold.qwen38-exl3.daemon.example.plist /Library/LaunchDaemons/com.tensorfold.qwen38-exl3.plist
sudo chown root:wheel /Library/LaunchDaemons/com.tensorfold.qwen38-exl3.plist
sudo chmod 600 /Library/LaunchDaemons/com.tensorfold.qwen38-exl3.plist
sudo launchctl enable system/com.tensorfold.qwen38-exl3
sudo launchctl bootstrap system /Library/LaunchDaemons/com.tensorfold.qwen38-exl3.plist
```

*(Note: The example plist waits up to 15 seconds for `iogpu.wired_limit_mb >= 235520` before launching. If FileVault is enabled, macOS still requires pre-boot unlock unless rebooted with `sudo fdesetup authrestart`.)*

## Qualification (`recipe-harness` Run `20261217-141828-logic`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/) | [Run `20261217-141828-logic` Dossier](https://recipes.c21r.com/target/qwen38-flashnext-uncensored-exl3-m5/20261217-141828-logic/)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **184.0 tok/s** | 12,558 completion tokens | 68.3s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **120.2 tok/s** | 7,551 completion tokens | 21,847 reasoning chars | 62.8s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 150.8 tok/s, 12.02s, 1,813 tok) | **PASS** (`3`, 121.6 tok/s, 19.04s, 2,315 tok, 9,070c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 171.2 tok/s, 3.52s, 602 tok) | **PASS** (`C`, 151.5 tok/s, 1.97s, 299 tok, 958c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 210.8 tok/s, 4.07s, 858 tok) | **PASS** (`Bob`, 159.7 tok/s, 3.29s, 526 tok, 1,316c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 197.4 tok/s, 4.43s, 874 tok) | **PASS** (`Delta`, 159.7 tok/s, 3.19s, 510 tok, 1,372c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 226.3 tok/s, 2.56s, 580 tok) | **PASS** (`25`, 170.2 tok/s, 2.33s, 397 tok, 732c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 250.2 tok/s, 3.01s, 754 tok) | **PASS** (`23`, 193.9 tok/s, 3.06s, 593 tok, 1,161c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 270.8 tok/s, 4.24s, 1,148 tok) | **PASS** (`68`, 207.0 tok/s, 3.51s, 726 tok, 1,172c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 158.0 tok/s, 25.70s, 4,059 tok) | **PASS** (`21`, 111.6 tok/s, 12.34s, 1,377 tok, 4,481c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 219.6 tok/s, 6.11s, 1,341 tok) | **PASS** (`58`, 58.7 tok/s, 8.53s, 501 tok, 768c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 203.7 tok/s, 2.60s, 529 tok) | **PASS** (`100`, 55.3 tok/s, 5.56s, 307 tok, 817c think) | both pass | [Before/After](https://recipes.c21r.com/logic/qwen38-flashnext-uncensored-exl3-m5/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **192.8 tok/s** vs Undrafted **93.5 tok/s** (**2.06x** speedup) | Greedy parity **4/4** exact | Engine **3.34 tok/round**, 62% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 147.6 | 94.0 | **1.57x** | 0.23s | **EXACT** (`e677f8877031`) |
| `code` | 220.8 | 94.0 | **2.35x** | 0.11s | **EXACT** (`d341d34e2cfc`) |
| `structured` | 242.2 | 92.9 | **2.61x** | 0.14s | **EXACT** (`01ed481fac86`) |
| `list` | 160.8 | 92.9 | **1.73x** | 0.18s | **EXACT** (`5ca08c745f23`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **73.2 tok/s** | 220 completion tokens | 3.0s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 32.0 tok/s, 0.56s, 18 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 84.7 tok/s, 0.29s, 25 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 62.7 tok/s, 0.40s, 25 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 37.6 tok/s, 0.43s, 16 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 95.9 tok/s, 0.60s, 58 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 108.6 tok/s, 0.72s, 78 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 10 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 33931 tokens; turn1 13142 tok @ 2867.6 tok/s (4.583s), warm cache 89.6% (avg ttft 1.35s), 19.0 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 1 cut, 194.7 tok/s (93s) |
| mmlu | mmlu (thinking off): 48/57 (84.2%, 57 subj x 1); 0 errors, 5 cut, 120.4 tok/s (221s) |
| prefill | 4402 tokens 3412.4 tok/s (1.29 s), 17517 tokens 3095.4 tok/s (5.659 s), 34980 tokens 2978.8 tok/s (11.743 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |


### 3D voxel diorama benchmarks (opt-in, `0c19d7c5dd`)

Live interactive showcase: [Voxel Modality Gallery](https://recipes.c21r.com/modalities/voxel/) | [Target Dossier](https://recipes.c21r.com/target/qwen38-flashnext-uncensored-exl3-m5/)

Both scenes were run unmodified with `recipe-harness` (`temperature=0.6`, `top_p=0.95`, `seed=42`, `mode=both`, `direct_max_tokens=32768`, `thinking_budget=24576`, `thinking_max_tokens=65536`). All four generations are recorded raw (`0/2` PASS on each scene; `(0px)` in the overview summary badge reflects unmeasured z-fighting because headless Chrome hit a JS error before exposing `window.__VOXEL_HARNESS`).

#### Terraced Aqueduct & Botanical Glasshouse (`20261217-153032-voxel`)

[Interactive Direct Scene](https://recipes.c21r.com/voxel/qwen38-flashnext-uncensored-exl3-m5/terraced-aqueduct-glasshouse.direct.scene.html) | [Interactive Thinking Scene](https://recipes.c21r.com/voxel/qwen38-flashnext-uncensored-exl3-m5/terraced-aqueduct-glasshouse.thinking.scene.html) | [Run Dossier](https://recipes.c21r.com/target/qwen38-flashnext-uncensored-exl3-m5/20261217-153032-voxel/)

| Mode | Status | Themes | Tokens | Reasoning chars | Render | Decode tok/s |
|---|---|---:|---:|---:|---|---:|
| `direct` | **FAIL** | 6/6 | 14,118 | 0 | `err` (`TypeError` reading `push` in `buildTerrain`) | 156.7 |
| `thinking` | **FAIL** | 6/6 | 42,880 | 72,430 | `err` (`SyntaxError`: duplicate `const rad` in `setOrbitAngle`) | 134.3 |

#### Sunken Coral Metro Station (`20261217-153802-voxel-coral`)

[Interactive Direct Scene](https://recipes.c21r.com/voxel/qwen38-flashnext-uncensored-exl3-m5/sunken-coral-metro.direct.scene.html) | [Interactive Thinking Scene](https://recipes.c21r.com/voxel/qwen38-flashnext-uncensored-exl3-m5/sunken-coral-metro.thinking.scene.html) | [Run Dossier](https://recipes.c21r.com/target/qwen38-flashnext-uncensored-exl3-m5/20261217-153802-voxel-coral/)

| Mode | Status | Themes | Tokens | Reasoning chars | Render | Decode tok/s |
|---|---|---:|---:|---:|---|---:|
| `direct` | **FAIL** | 2/6 | 2,193 | 0 | `skipped` (repetition loop on `autoRotateSpeed`) | 252.4 |
| `thinking` | **FAIL** | 6/6 | 40,898 | 75,168 | `err` (`ReferenceError: x0 is not defined` in strict module) | 130.4 |

Notes: The three full-size (`33-38 KB`) scenes each fail on a single-line JS typo emitted by the model: `terraced-aqueduct` `direct` pushes to `root.userData.grass`/`cobble` before initializing them; `terraced-aqueduct` `thinking` redeclares parameter `rad` as `const rad`; `sunken-coral-metro` `thinking` writes `setVoxel(x0=a, ...)` inside a strict ES module. `sunken-coral-metro` `direct` entered a repetition loop on `controls.autoRotateSpeed` and was halted by `--loop-guard`. (For reference, the official-base Q8-backbone v3 build also scored `0/2` on both scenes.)
