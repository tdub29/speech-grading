# orator: speech grading

Orator is a Python CLI that grades spoken transcripts and audio on delivery (fillers, pace, pauses, monotone, energy) and content (vocabulary richness, readability, hedging words, repetitions). It also flags hesitation stumbles where a speaker pauses or uses a filler and reaches for a weak word, suggesting a stronger replacement.

Core transcript analysis runs offline on CPU with no model download. Optional extras add verbatim speech-to-text, acoustic prosody analysis, and LLM word-choice enrichment. Scores are deterministic heuristics for practice and review, not clinical assessments.

## Sample speech report

![Orator report showing seven scoring dimensions and highlighted synthetic transcript](docs/images/orator-synthetic-report.jpg)

A synthetic timestamped transcript, analyzed with the offline lexicon. The report shows dimension scores and highlights fillers, hedges, repetitions, and hesitation-linked word choices. The rendered report is [examples/sample_report.html](examples/sample_report.html); GitHub shows its source, so download it and open it in a browser.

## From recording to feedback

```mermaid
flowchart LR
    A["Audio recording"] --> B["Optional local speech-to-text"]
    B --> D["Transcript analysis"]
    C["Text or timestamped transcript"] --> D
    A --> E["Optional acoustic analysis"]
    D --> F["Scores and highlighted HTML report"]
    E --> F
    D -.-> G["Optional word-choice enrichment"]
    G -.-> F
```

Text-only grading runs offline. Timestamps unlock pace and pause measures; audio adds optional prosody analysis.

## Why verbatim ASR matters

Standard speech-to-text engines delete filler words by default. If a recognizer strips "um" and "uh" during transcription, downstream code cannot count them. Orator configures its ASR backend with a verbatim decode prompt and word-level timestamps so the analysis layer stays engine-agnostic.

## Installation and Quickstart

Requires Python 3.10 or newer.

```bash
# Create a virtual environment
python -m venv .venv

# Unix / macOS: .venv/bin/python -m pip install -e .
# Windows:      .venv\Scripts\python -m pip install -e .
pip install -e .
```

### 1. Grade a transcript offline (no model weights, no network)

```bash
# Grade a canonical word-timestamp JSON fixture (synthetic fixture included)
orator tests/fixtures/sample_transcript.json --offline --html report.html

# Grade a plain-text transcript (.txt, .md, .vtt, .srt)
orator answer.txt --html report.html
```

Plain-text transcripts skip timing-only dimensions (pace, pauses) automatically and redistribute their weight across the remaining dimensions. Inputs under 20 words (`min_words`) are refused rather than graded.

### 2. Grade an audio file (requires `asr` and `acoustic` extras)

```bash
pip install -e ".[asr,acoustic]"
orator talk.wav --backend faster-whisper --acoustic --html report.html
```

### 3. Optional word-choice enrichment (`llm` extra or agent handoff)

Core scoring runs locally without an API key. For deeper word-choice suggestions, use either the Anthropic API (`--llm`, which sends transcript text to Anthropic) or a two-step local JSON handoff:

```bash
# Option A: Anthropic API (requires ANTHROPIC_API_KEY)
pip install -e ".[llm]"
orator talk.wav --llm --effort high --html report.html

# Option B: Key-free JSON handoff
orator answer.txt --emit-request --html report.html
# Fill answer.txt.llm-response.json ({"findings": [...]}), then merge:
orator answer.txt --wordchoice-json answer.txt.llm-response.json --html report.html
```

### 4. Grade a video file (visual cues + audio ASR)

```bash
orator talk.mp4 --mode zoom --html report.html
```

For video, orator pulls a 16 kHz WAV out with ffmpeg (on PATH) for ASR and prosody, and tracks smile, gaze, chin pitch and hand-to-face contact.

Open `report.html` to view the overall score, dimension breakdown, and inline-highlighted transcript. A static sample output is checked in at [sample report](examples/sample_report.html).

## Input formats and video analysis

Orator accepts text transcripts, audio recordings, or video files:

- **Text transcripts (`.txt`, `.md`, `.vtt`, `.srt`):** Runs offline text analysis (fillers, weak words, vocabulary, readability). Skips timing dimensions automatically.
- **Timed transcripts (`.json`):** Canonical word-timestamp fixtures that enable pace and pause measures offline without model dependencies.
- **Audio recordings (`.wav`, `.mp3`, any other extension):** Transcribed locally via ASR. Adding `--acoustic` measures pitch dynamics (F0 variation) and energy contour.
- **Video recordings (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`):** Audio extracted with ffmpeg, transcribed via ASR, and analyzed for visual behavior. Without ffmpeg, ASR reads the video directly where the backend can, and prosody is skipped.

### Multi-speaker transcripts

Grade one speaker with `--speaker`. Labels come from the input (a `speaker` field per word in `.json`, VTT `<v Name>` tags, or `Name:` line prefixes in text, where a name must open at least two lines) or from `--diarize` for one unlabelled recording (see One shared mic). Other speakers' turns never count as pauses, pace time, or prosody.

```bash
orator podcast.json --speaker SPEAKER_00 --html report.html
```

### Group mode (`--group`)

`--group` grades every labelled speaker at once. It writes `<label>.html`/`.json` per speaker (the same report `--speaker <label>` gives) plus `group.html` and `group.json`: a leaderboard with word count and talk share, talk-share bars, the spread per dimension, and floor metrics (floor turns, backchannels, longest/median turn, response latency, overlapping starts, entropy balance). Each metric's exact definition is printed on the page. Speakers under 60 words (`group_min_words`) are listed but not graded. Pace and pauses separate speakers weakly (pauses lean on ASR punctuation, pace cuts any silence over 2 s), and the page footnotes that. `--group` cannot be combined with `--speaker`, and the video tier does not run.

Input is any labelled transcript (timing metrics read n/a for VTT and `Name:` text, and share falls back to word share) or a folder with one audio track per speaker, such as a Zoom recording made with "record a separate audio file for each participant". Tracks must share time zero; orator warns when their lengths differ by more than 1 s. Overlap counts only exist for folder input.

```bash
orator "<Zoom recording>/Audio Record" --group --mode zoom --acoustic --asr-model small.en --out-dir out/zoom-demo
# open out/zoom-demo/group.html; re-grade instantly from the saved ASR result:
orator out/zoom-demo/merged.json --group --out-dir out/zoom-demo
```

### One shared mic (`--diarize`)

For a stage panel or room recording on one mic, `--diarize` splits the audio by voice before grading. Silero VAD (bundled with faster-whisper) finds speech, a WeSpeaker ResNet34 speaker model embeds 1.5 s windows, spectral clustering groups them, and each word takes the voice of the windows it overlaps. Pass `--speakers N` when you know the count (otherwise a cosine cut guesses it) and `--names "Ana,Ben,Cy"` to label voices in order of who speaks first. Combine with `--group`, or with `--speaker "Speaker 2"` for one person.

```bash
orator panel.mp4 --diarize --speakers 3 --names "Ana,Ben,Cy" --group --acoustic --asr-model small.en --out-dir out/panel
```

Model: `wespeaker_en_voxceleb_resnet34_LM.onnx` (26.5 MB, sha256 `e9848563...9c39012`) from the [sherpa-onnx speaker-recognition release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models), saved to `~/.orator/models/`. Trained by [WeSpeaker](https://github.com/wenet-e2e/wespeaker) on VoxCeleb; licensed CC BY 4.0.

Measured on synthetic panels built from the speech corpus: about 3 minutes each, speech-only turns cut out of different speeches, each voice RMS-matched on its speech, scored one-to-one so a merged or extra speaker counts as wrong. The automatic-count threshold (0.7) was picked on one 3-voice mix (94.8%; any value from 0.5 to 0.8 gave the same result) and then held fixed for the others: 3 voices, 6 to 25 s turns: 99.7% of speech time, 99.8% of 405 small.en words; 4 voices, 5 to 20 s turns: 98.9%; 5 voices, 2 to 8 s turns: 96.9%. In every mix, the automatic count found the right number of speakers. These are easy cases, because each voice comes from a different recording, so room and mic differences help. Real panels on one mic, crosstalk and one-word interjections will score lower, and no public diarization benchmark has been run. When two people talk at once, each word still gets only one speaker label.

### Video speaking modes (`--mode`)

Different settings require different cue thresholds:

Each mode picks which cues run and how strict they are (see `PROFILES` in `speech_grading/analysis/visual_events.py`):

- `default`: self-touch, chin up, smile right after a sentence; on-camera gaze share at 0.5.
- `zoom`: same cues; gaze share threshold 0.6 (screen sits below the lens).
- `phone`: same cues; looser self-touch distance (0.20), chin threshold (10 deg) and smile rise (0.30) for a close camera.
- `stage`: speeches and addresses. Pace band 110 to 150 wpm (any input, audio too); self-touch and chin up only; tighter self-touch distance (0.12); gaze share threshold 0.8.
- `interview`: same as default with gaze share threshold 0.7 (speaker looks at the interviewer).

`--av-offset SEC` shifts transcript times by SEC before matching them to video frames; use it when the transcript or audio was supplied separately and is out of sync (audio extracted from the same video needs none).

Chin up runs only with `--camera-level`, since camera height alone changes how head angle reads. None of these cues is evidence of confidence or nerves: the research behind that call is the `nonverbal-confidence-cues` skill. Glancing away when a sentence ends is normal turn-taking and is never flagged.

Gaze on camera counts a frame only when the eyes face forward and the head is turned under 25 degrees. Posture (unscored) needs `pose_landmarker_lite.task` in the models folder ([download](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)): `gesture_pct` is the share of frames with a wrist moving over half a shoulder width per second, `sway_sw` the shoulder-midpoint spread in shoulder widths, `shoulder_tilt_deg` the median shoulder tilt. Model file hashes are pinned in `visual.MODEL_SHA256`.

Video cues are reported as counts, plus per-minute rates for clips of 60s or more. They do not change the overall score. Chin up and smile are measured against the speaker's own first 30 seconds, so a habit held from the start is never flagged. The visual tier tracks one face; `--speaker` does not choose which face.

### Visual models location

The visual tier loads MediaPipe models from `~/.orator/models` (or the `$ORATOR_MODELS` environment variable):

- `face_landmarker.task`: 478 face landmarks, blendshapes, and transformation matrix.
- `hand_landmarker.task`: 21 hand landmarks for face-touch detection.

### Feature export for training

To export windowed visual feature records for training or calibration:

```bash
orator talk.mp4 --visual-rows features.jsonl
```

## What it measures

| Dimension | What it catches | Inputs required |
|---|---|---|
| Fillers | um, uh, like, you know, basically (pause-gated, context-aware). Stock Whisper drops many fillers, so the rate is a lower bound | text + timestamps |
| Pace | words per minute against a target band, plus consistency over time | text + timestamps |
| Pauses and fluency | mid-clause pauses, repetitions, false starts | text + timestamps |
| Word choice / tripped-up | hesitation co-occurring with a weak word, plus replacement candidates | text + timestamps (+ optional LLM) |
| Vocabulary | length-robust lexical diversity (MATTR / MTLD) | text |
| Hedging | maybe, I think, kind of, very, really (density) | text |
| Readability | spoken grade level | text |
| Prosody (optional) | pitch range, energy dynamics, acoustic filled pauses | audio + `acoustic` extra |

### How "tripped-up" detection works

A weak word alone is not flagged as a stumble. Orator fuses signals on a shared time axis:

```text
event_score = w*hedge + w*vague + w*pause_before + w*(low ASR confidence)
            + w*(filler just before) + w*(repetition or restart just before)
```

A weak word surfaces as a stumble only when it co-occurs with a hesitation signal (a pause, low ASR confidence, a filler, or a phrase restart).

## Privacy and network boundaries

- **Core transcript mode (`pip install -e .`):** Runs 100% locally and offline.
- **ASR mode (`pip install -e ".[asr]"`):** Downloads `faster-whisper` model weights on first run, then transcribes locally.
- **LLM mode (`--llm`):** Sends transcript text to the Anthropic API.
- **Data hygiene:** `tests/fixtures/sample_transcript.json` and `examples/sample_report.html` are synthetic fixtures. Keep personal audio recordings and private transcripts outside the repository.

## Development

```bash
pip install -e ".[dev]"
python tests/_build_fixture.py     # regenerate the synthetic fixture
pytest -q                          # run the offline test suite
```

## License

This project is released under the [MIT License](LICENSE). Optional dependencies carry their own licenses: `faster-whisper`, `lexicalrichness`, `textstat`, `proselint`, `nltk`, `jinja2`, and `librosa` use permissive licenses (MIT/BSD/Apache/ISC); the optional `acoustic` extra includes `praat-parselmouth` (GPL-3.0); the opt-in `crisper-whisper` backend (`--allow-noncommercial`) uses CC BY-NC weights.

## References

Open-source projects that informed the design:

- [nyrahealth/CrisperWhisper](https://github.com/nyrahealth/CrisperWhisper): verbatim ASR that emits `[UM]`/`[UH]` with disfluency-robust timestamps
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper): CTranslate2 Whisper implementation with word-level probabilities
- [linto-ai/whisper-timestamped](https://github.com/linto-ai/whisper-timestamped): word timestamps and disfluency detection
- [m-bain/whisperX](https://github.com/m-bain/whisperX): wav2vec2 forced alignment for word timestamps
- [SharathKumar787/AI-Transcript-Scoring-Tool](https://github.com/SharathKumar787/AI-Transcript-Scoring-Tool): filler-rate, WPM-band, and lexical diversity rubrics
- [unruli/Real-Time-Feedback-System-for-Student-Presentations](https://github.com/unruli/Real-Time-Feedback-System-for-Student-Presentations): presentation feedback pipeline design
- [Averylamp/SpeakEZ](https://github.com/Averylamp/SpeakEZ): spoken word-choice and complexity scoring

## Repository layout

- `speech_grading/`: transcript schema, analysis, ASR adapters, and report rendering.
- `tests/`: offline tests and synthetic fixtures.
- [examples/](examples/README.md): synthetic transcript, sample reports, and word-choice request/response packets.
- `orate.ps1`: optional PowerShell wrapper for local grading.

Install and test with `pip install -e ".[dev]"` and `python -m pytest`.

## More projects

More of my work and contact details are at [twhite.dev](https://twhite.dev).
