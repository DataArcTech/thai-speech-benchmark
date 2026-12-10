# Thai Speech Benchmark (`cal_wer_cer.py` & `zscore_mos.py`)

Open Thai ASR & TTS evaluation scripts and verified benchmark results maintained by **[DataArc](https://www.dataarc.tech/)**.

- **Public Benchmarks Portal:** [www.dataarc.tech/en/benchmarks](https://www.dataarc.tech/en/benchmarks)
- **Speech AI API Docs:** [www.dataarc.tech/en/docs](https://www.dataarc.tech/en/docs)
- **Free Online Audio-to-Text & Thai TTS Tools:** [www.dataarc.tech/en/tools](https://www.dataarc.tech/en/tools)
- **Thai Guides & Comparisons:** [Thai Speech-to-Text](https://www.dataarc.tech/th/speech-to-text) · [Thai TTS](https://www.dataarc.tech/th/text-to-speech) · [Google AI Studio Thai TTS Alternative](https://www.dataarc.tech/th/google-ai-studio-tts-alternative) · [DataArc vs ElevenLabs Thai](https://www.dataarc.tech/en/dataarc-vs-elevenlabs-thai)
- **Machine-Readable Specs:** [`llms.txt`](https://www.dataarc.tech/llms.txt) · [`openapi.json`](https://www.dataarc.tech/openapi.json)

---

## Verified Benchmark Summary (Tested `2026-11-11`)

Raw dataset: [`data/benchmarks-results.csv`](data/benchmarks-results.csv) (also served live at [benchmarks-results.csv](https://www.dataarc.tech/downloads/benchmarks-results.csv)).

### 1. Public Thai ASR Suite (FLEURS · Common Voice 17 · GigaSpeech 2)

| Model | Accuracy (↑) |
| :--- | :---: |
| **`DataArc-ASR-TH`** | **92.79%** |
| `ElevenLabs Scribe v2` | 91.68% |
| `Google Chirp v3` | 91.44% |

### 2. In-House 500-Sample Thai ASR (10 Business Domains + Code-Switching)

| Metric | `DataArc-ASR-TH-async` | `DataArc-ASR-TH-streaming` | `Google Gemini 3.5 Transcribe` | `Cartesia ink-whisper` |
| :--- | :---: | :---: | :---: | :---: |
| **P50 CER (↓)** | 3.68% | 7.46% | **2.82%** | 17.06% |
| **Mean CER (↓)** | **5.88%** | 9.46% | 6.23% | 19.27% |
| **P90 CER (↓)** | **14.68%** | 23.69% | 16.74% | 35.96% |
| **Code-Switching Mean CER (150 clips, ↓)** | **7.00%** | 10.78% | 9.29% | — |
| **Response Latency** | Full-clip upload (1–3s) | **44.03 ms (first-token)** | 4.64 s (P50: 4.57 s) | 0.26 s (P50: 0.23 s) |
| **Self-Hosted Footprint** | 13.4 GB VRAM | **2.3 GB GPU / CPU** | Cloud API only | Cloud API only |

### 3. Thai TTS Subjective Blind Benchmark (100 Utterances, 4 Native Thai Raters, Z-Score Normalized)

| Rank | Model | Weighted Score (/5, ↑) | MOS (/5, ↑) |
| :---: | :--- | :---: | :---: |
| **#1** | **`DataArc-TTS-TH`** | **4.41** | **4.39** |
| #2 | `ElevenLabs v3` | 4.33 | 4.32 |
| #3 | `Google Gemini TTS` | 4.29 | 4.27 |

---

## Quickstart

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Evaluate Thai & Code-Switching ASR (`cal_wer_cer.py`)

Input JSONL format (`{"ref": "...", "hyp": "..."}` per line):

```bash
python cal_wer_cer.py --input predictions.jsonl
```

To compute Character Error Rate (CER) without installing `pythainlp`:

```bash
python cal_wer_cer.py --input predictions.jsonl --skip-wer
```

### Calibrate Multi-Rater Thai TTS MOS (`zscore_mos.py`)

Input CSV format (`annotator,model,score[,dimension]`):

```bash
python zscore_mos.py --input ratings.csv
```

---

## Why CER Is Primary for Thai ASR

Thai is written without spaces between words, so WER depends heavily on which dictionary or neural word segmenter is used (`PyThaiNLP newmm`, DeepCut, etc.). For fair cross-model comparisons, we report space-stripped CER as the primary metric alongside `PyThaiNLP newmm` WER. Read the full engineering breakdown: [Thai has no spaces: how speech recognition handles word segmentation and evaluation](https://www.dataarc.tech/en/blog/thai-no-spaces).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
