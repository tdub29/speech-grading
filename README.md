# orator: speech grading

Orator is a Python CLI that gives a speech two separate scores:

- **Content:** what was said. Clarity, structure, argument and evidence, wording, rhetorical effectiveness and relevance, judged from the words alone.
- **Physical delivery:** how it was said. Pace, hesitation and vocal variety, measured from the recording.

The two never mix. Adding an "um" cannot change the content score, and swapping the argument for an irrelevant one cannot change the delivery score. There is no combined score, because nothing here tests what one would mean. A signal that is missing (no audio, no video, no content judge) is reported as not measured and never guessed.

Analysis runs offline on CPU with no model download. Optional extras add local speech-to-text, pitch and loudness measures, and video cues.

## Sample speech report

![Orator report showing separate content and physical delivery scores above a highlighted synthetic transcript](docs/images/orator-synthetic-report.jpg)

A computer voice reading a short script, transcribed and scored by Orator; the content scores come from an example reply. The report shows both scores, with one change to make per criterion, and highlights fillers, hedges, repetitions, and hesitation-linked word choices. The rendered report is [examples/sample_report.html](examples/sample_report.html); GitHub shows its source, so download it and open it in a browser.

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

### 3. Score the content (an agent or a person reads the words)

Content needs a reader, so orator writes a packet, and an agent or person fills it in. No API key is involved.

```bash
orator talk.wav --content-request --occasion "budget hearing" --audience "city council"
# Fill in talk.wav.content-request.json as described inside it, save as reply.json, then:
orator talk.wav --content-json reply.json --acoustic --html report.html
```

The packet holds only the words: no ums or uhs, pauses, timings or delivery scores. Every scored criterion must quote the transcript word for word and name one change. Quotes that are not in the transcript are dropped and flagged. With `--group`, one packet per speaker goes to `--out-dir`, and `--content-json` takes a folder of `<speaker>.json` replies.

### 4. Optional word-choice enrichment (`llm` extra or agent handoff)

For deeper word-choice suggestions, use either the Anthropic API (`--llm`, which sends transcript text to Anthropic) or a two-step local JSON handoff:

```bash
# Option A: Anthropic API (requires ANTHROPIC_API_KEY)
pip install -e ".[llm]"
orator talk.wav --llm --effort high --html report.html

# Option B: Key-free JSON handoff
orator answer.txt --emit-request --html report.html
# Fill answer.txt.llm-response.json ({"findings": [...]}), then merge:
orator answer.txt --wordchoice-json answer.txt.llm-response.json --html report.html
```

### 5. Grade a video file (visual cues + audio ASR)

```bash
orator talk.mp4 --mode zoom --html report.html
```

For video, orator pulls a 16 kHz WAV out with ffmpeg (on PATH) for ASR and prosody, and tracks smile, gaze, chin pitch and hand-to-face contact.

Open `report.html` to view the scores, the criteria behind them, and the highlighted transcript. A static sample output is checked in at [sample report](examples/sample_report.html).

## Input formats and video analysis

Orator accepts text transcripts, audio recordings, or video files:

- **Text transcripts (`.txt`, `.md`, `.vtt`, `.srt`):** Runs offline text analysis (fillers, weak words, vocabulary, readability). Physical delivery is not scored without timestamps.
- **Timed transcripts (`.json`):** Canonical word-timestamp fixtures that enable pace and pause measures offline without model dependencies.
- **Audio recordings (`.wav`, `.mp3`, any other extension):** Transcribed locally via ASR. With the `acoustic` extra installed, Orator also measures pitch and loudness. The physical delivery total needs that; without it, or from a transcript alone, you get pace and hesitation but no total. Formats such as `.m4a` also need ffmpeg on PATH.
- **Video recordings (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`):** Audio extracted with ffmpeg, transcribed via ASR, and analyzed for visual behavior. Without ffmpeg, ASR reads the video directly where the backend can, and prosody is skipped.

### Multi-speaker transcripts

Grade one speaker with `--speaker`. Labels come from the input (a `speaker` field per word in `.json`, VTT `<v Name>` tags, or `Name:` line prefixes in text, where a name must open at least two lines) or from `--diarize` for one unlabelled recording (see One shared mic). Other speakers' turns never count as pauses, pace time, or prosody.

```bash
orator podcast.json --speaker SPEAKER_00 --html report.html
```

### Group mode (`--group`)

`--group` grades every labelled speaker at once. It writes `<label>.html`/`.json` per speaker (the same report `--speaker <label>` gives) plus `group.html` and `group.json`: each speaker's content and physical scores with word count and talk share, in order of talk share, talk-share bars, the spread per dimension, and floor metrics (floor turns, backchannels, longest/median turn, response latency, overlapping starts, entropy balance). Each metric's exact definition is printed on the page. Speakers under 60 words (`group_min_words`) are listed but not graded. Transcription tends to add punctuation where people pause, so some hesitations may go uncounted; the page footnotes that. `--group` cannot be combined with `--speaker`, and the video tier does not run.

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

Video cues are reported as counts, plus per-minute rates for clips of 60s or more. They do not change either score. Chin up and smile are measured against the speaker's own first 30 seconds, so a habit held from the start is never flagged. The visual tier tracks one face; `--speaker` does not choose which face.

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

| Physical criterion | Weight | How it is measured | Inputs required |
|---|---|---|---|
| Pace | .25 | syllables per second of actual talking; full points from 3.5 to 5.5. Pauses do not count as slow talking | timestamps |
| Hesitation | .45 | ums and uhs, pauses inside a clause and restarts, per 100 words. One charge per spot, plus a quarter for each extra signal there, so an "um" inside a pause costs 1.25, not 2. A stall costs more the longer it lasts, up to a full charge. Pauses at commas and sentence ends are free | timestamps |
| Vocal variety | .30 | spread of pitch and loudness while voiced, after removing recording level | audio + `acoustic` extra |

| Content criterion | Question |
|---|---|
| Clarity | Can a listener follow each point? |
| Structure | Does the order build toward something? |
| Argument and evidence | Do the reasons and examples support the claim? |
| Word choice | Are the words precise and right for the purpose? |
| Rhetorical effectiveness | Do the devices serve the message? |
| Relevance | Does it fit the occasion, audience or purpose? |

An "um", a restart or an unwanted pause is delivery. A "you know", a hedge, a vague word or a deliberate repetition is wording, so it belongs to content.

The JSON report also keeps `overall_score` and the older per-dimension scores so existing scripts keep working. That number mixes both axes and is not validated.

### How far to trust the scores

The old delivery score is the comparison; no outside product was tested. Rows marked *previous* were measured with the version before this one and not run again.

| Check | Result |
|---|---|
| Physical delivery against people's ratings of 26 conference talks | rank correlation .51 (95% range .18 to .76), counting a repair one of these talks prompted (.50 before it). The previous version reached .62 on the same talks and the old delivery score .32. The limit was a drop of .05, so this check **failed**, though 26 talks cannot settle a gap this size (95% range of the change -.42 to +.23). Hesitation alone follows the raters' scores for fillers more closely than before, .77 against .60, but that gain is unsettled too (-.17 to +.55). Words per minute alone reached .60, so this score is **not** shown to rank speakers better than speaking rate does |
| *Previous:* physical delivery against experts' fluency and prosody ratings of 125 Mandarin speakers reading English | .60 (.46 to .72). The old delivery score reached .65 and words per minute .68, so the gain over the old score on conference talks did **not** repeat here |
| *Previous:* content against 15 raters on 72 short debate openings | .69 (.52 to .81). Word count reached -.01, the old wording score -.05. Part of this comes from telling types of speech apart: within one type it is .50 |
| *Previous:* added pause or "um", words and timing known exactly | lowered the physical score on 12 of 12 clips and never moved content |
| Edits to 12 talks never used before, audio transcribed again, limits set beforehand, the one for volume loosened after earlier trials | **passed**. A 1.5 s pause inside a clause cost 1.3 to 2.6 points on 12 of 12 (the previous version charged 14 of 24 on other talks). With an "um" inside that pause, 10 of 12 lost points, mostly for the pause: the "um" itself was written down in 4. One talk rose by 0.9. A volume change alone moved 11 of 12 by less than 1 point and one by 1.9 |
| A bare "um" added to the same 12 talks | charged on only 2 of 12. It never raised the score by more than 0.9. One talk fell 5.2, about 4 of it because other words were transcribed differently |
| *Previous:* 26 older test edits (speed, pitch, loudness, pauses) | 22 moved the right measure: all 20 for speed, pitch and loudness, 2 of 5 pauses, 0 of 1 "um". One pause that used to register no longer does, so this check **failed** too |

What that means in use:

- Transcribing the same or nearly the same recording twice can move a score by 3 to 4 points. Two real takes will probably differ by more, so ignore changes under about 5.
- This version hears more ums and stalls than the one before, so its scores run lower: 7.0 points on average on the 26 conference talks. Do not compare scores across versions.
- Use the scores to find what to practise: where you stalled, how fast you talk, how flat you sound, which claim lacks support. Do not use them to rank people.
- The transcript can contain words, repeats or ums you did not say. On 1 of 26 conference talks, 20 seconds of speech became 10 invented ums; runs like that are now caught and transcribed again, but shorter ones can get through. That second pass can also drop real ums, so a stretch with four or more ums in six words may score too well. Play back a highlighted spot before acting on it.
- Pace can read too fast, by about 0.4 syllables per second on 12 meeting clips, which cost 3 points on average and 21 at worst. Treat a result just past the fast limit with care.
- Transcription often drops a bare "um" and sometimes adds one, and can move a stall to a nearby comma or sentence end, where pauses are free. Read both counts as estimates.
- Not tested: interviews, meetings, and any language but English.

### How "tripped-up" detection works

A weak word alone is not flagged as a stumble. Orator fuses signals on a shared time axis:

```text
event_score = w*hedge + w*vague + w*pause_before + w*(low ASR confidence)
            + w*(filler just before) + w*(repetition or restart just before)
```

A weak word surfaces as a stumble only when it co-occurs with a hesitation signal (a pause, low ASR confidence, a filler, or a phrase restart).

## Privacy and network boundaries

- **Core transcript mode (`pip install -e .`):** Runs 100% locally and offline.
- **ASR mode (`pip install -e ".[asr]"`):** Downloads the `faster-whisper` model and a 95 MB word-timing model on first run, then transcribes locally.
- **LLM mode (`--llm`):** Sends transcript text to the Anthropic API.
- **Data hygiene:** `tests/fixtures/sample_transcript.json` and `examples/sample_report.html` are synthetic. Keep personal audio recordings and private transcripts outside the repository.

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
