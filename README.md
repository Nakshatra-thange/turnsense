# TurnSense: Evaluating End-of-Turn Detection in Hindi and Hinglish

TurnSense investigates whether voice-agent end-of-turn (EOT) detectors can distinguish between a speaker who has finished talking and one who is pausing before continuing.

The central problem is simple: **if an agent responds too early, it interrupts the user; if it waits too long, the conversation feels slow.**

This is especially challenging in multilingual and code-switched speech, where speakers naturally mix Hindi and English, use fillers, hesitate, and vary their speaking patterns.

TurnSense evaluates existing EOT approaches across Hindi and Hinglish datasets, with a focus on understanding what the benchmarks actually measure and where their limitations lie.

## Research question

Can dedicated turn detectors identify when a speaker has finished speaking more reliably than a simple silence-based endpointing policy, particularly in Hindi and Hinglish speech?

## Key findings

- On the Hindi EoT-Bench validation set (400 recordings, 952 scored silence spans), LiveKit Turn Detector v1-mini achieved an ROC-AUC of **0.842**.
- An initial Hinglish conversational pilot contained 116 scored pause boundaries, including only 16 HOLD examples. Results were unstable and close to chance.
- A larger Hinglish evaluation using 518 HiACC clips produced an ROC-AUC of **0.736** for Smart Turn v3.2 and **0.667** for LiveKit v1-mini.
- The larger dataset revealed an important protocol limitation: its clips end at utterance-segmentation boundaries and do not contain the following conversational pause or continuation. It therefore supports clip-level utterance-completion evaluation, not real-time endpointing evaluation.
- At a 10% HOLD false-cutoff budget in speaker-disjoint cross-validation, Smart Turn detected 30% of EOT clips and LiveKit detected 19%. Neither model was sufficiently reliable to act as a sole endpointer under this protocol.

These results are dataset- and protocol-specific. They do not establish general performance across Hinglish speakers or real-world voice calls.

## 1. The problem

A voice agent needs to decide when the user has finished speaking.

Consider:

> "I want to book a flight from Pune..."

The user may have finished, or they may simply be pausing before saying the destination or date.

A silence-only policy cannot reliably distinguish these cases. A finished-sounding sentence is not necessarily the end of a conversational turn either.

TurnSense studies three labels:

- **EOT:** The speaker has finished their turn.
- **HOLD:** The speaker is pausing or has not finished.
- **AMBIGUOUS:** The available audio does not provide enough evidence for a confident decision.

The project focuses on evaluating existing approaches rather than claiming to have developed a new production-ready turn detector.

## 2. Evaluation stages

### Stage A: Hindi EoT-Bench

**Dataset:** LiveKit `eot-bench-data`, Hindi validation split.

- 400 recordings.
- 8,212 causal prediction points.
- 1,074 candidate silence spans.
- 952 scored spans after filtering.
- 552 HOLD and 400 EOT examples.
- Models evaluated progressively, without access to future audio.
- Predictions evaluated 200 ms into candidate silence spans.
- A 500 ms transcript delay was simulated.

Models:
- LiveKit Turn Detector v1-mini.
- Smart Turn v3.2.
- Silero VAD with a silence-duration baseline.

| Model | ROC-AUC |
|---|---:|
| LiveKit v1-mini | **0.842** |
| Smart Turn v3.2 | 0.719 |
| Silero + silence | 0.530 |

LiveKit v1-mini was strongest on this Hindi benchmark.

The results are specific to this dataset and evaluation protocol. They should not be interpreted as evidence of equivalent performance on spontaneous Hinglish conversations.

### Stage B: Initial Hinglish conversational pilot

The initial pilot used three two-speaker recordings covering general conversation, cricket and movies.

- 123 candidate pauses were identified.
- Human labels were assigned as EOT, HOLD or AMBIGUOUS.
- The final binary evaluation contained 116 boundaries: 100 EOT and 16 HOLD.
- A targeted audit of 31 EOT labels confirmed 30 and changed one to HOLD.

| Model | ROC-AUC |
|---|---:|
| Smart Turn v3.2 | 0.516 |
| LiveKit v1-mini | 0.450 |

At a 0.5 threshold:

- Smart Turn falsely cut off 4 of 16 HOLD examples.
- LiveKit falsely cut off 11 of 16 HOLD examples.

The high average precision values from this pilot were not evidence of strong performance: EOT represented 86.2% of the scored examples, making the random-ranking AP baseline approximately 0.862.

This was an exploratory pilot with very few HOLD examples. Its results are retained for reproducibility, not treated as a definitive comparison.

### Stage C: Larger Hinglish clip-level evaluation

**Dataset:** `abhishek-040010/smart-turn-hinglish-val`, based on the HiACC validation split.

- 518 clips.
- 245 incomplete clips (47.3%).
- 273 complete clips (52.7%).
- 44 speakers: 24 adults and 20 children.
- Audio: 16 kHz mono FLAC.
- Source labels: `endpoint_bool`.

This became the main Hinglish evaluation because it provides substantially more labelled examples than the original pilot.

#### Important dataset discovery

Inspection showed that 517 of the 518 clips are byte-for-byte whole HiACC validation utterances.

The incomplete label means the original segmentation process ended an utterance before the speaker finished. The clips do not contain the subsequent audio, interlocutor response or conversational pause.

Most clips also have no trailing silence: the median trailing silence is zero seconds, and only six clips contain at least 200 ms of trailing silence.

This changes what can be claimed:

- A silence-duration baseline has almost no silence to measure.
- Models are evaluated at the clip ending, rather than at their intended post-silence invocation point.
- Real-time endpoint latency and the decision trade-off after a 200 ms pause cannot be measured.

The experiment is therefore described as a **clip-level utterance-completion evaluation**, not a real-time conversational endpointing benchmark.

#### Main results

Reference labels, clip-level protocol, 95% speaker-bootstrap confidence intervals.

| Model | ROC-AUC | Average Precision |
|---|---:|---:|
| Smart Turn v3.2 | **0.736** [0.689, 0.779] | 0.697 [0.625, 0.780] |
| LiveKit v1-mini | 0.667 [0.612, 0.715] | 0.656 [0.590, 0.722] |
| Silero VAD + silence | 0.505 [0.495, 0.519] | 0.529 [0.482, 0.579] |

EOT prevalence is 52.7%, which is also the random-ranking AP baseline.

At a 0.5 threshold:

| Model | HOLD false-cutoff rate | EOT detection rate |
|---|---:|---:|
| Smart Turn v3.2 | 18.4% | 50.5% |
| LiveKit v1-mini | 57.1% | 82.8% |
| Silero + silence | 0.0% | 0.0% |

Smart Turn had stronger ranking performance and fewer false cutoffs at this threshold. LiveKit detected more EOT clips but also incorrectly classified substantially more HOLD clips as EOT.

Neither model should be treated as a reliable sole endpointer based on these results.

#### Threshold selection and speaker-disjoint validation

Thresholds were also evaluated using five-fold speaker-disjoint cross-validation.

| HOLD false-cutoff budget | Smart Turn EOT detection | LiveKit EOT detection |
|---|---:|---:|
| 10% | 30% | 19% |
| 20% | 53% | 36% |

The thresholds were selected using other speakers rather than the evaluation speakers in each fold.

A length-control experiment found that duration and word count alone achieved an AUC of 0.568. Adding the Smart Turn score increased the AUC to 0.723, suggesting that its signal was not explained by clip length alone.

The paired Smart Turn minus LiveKit ROC-AUC difference was 0.069, with a 95% speaker-bootstrap confidence interval of [0.013, 0.126]. The reported paired comparisons did not apply a multiplicity correction.

#### Internal-pause analysis

An additional analysis examined pauses inside recordings where the speaker subsequently resumed.

At threshold 0.5, the models fired EOT on:

- LiveKit v1-mini: 64% of these internal pauses, even 200 ms into the pause.
- Smart Turn v3.2: 21%.

This is relevant to the real endpointing problem, but the listening queue has not yet been fully audited. These figures should be treated as exploratory rather than independently validated conversational error rates.

## 3. Annotation and label reliability

The larger Hinglish evaluation currently uses the dataset curator's `endpoint_bool` labels.

Independent double annotation is pending.

The repository includes a blinded workflow for two independent annotators:

1. Generate an annotation packet.
2. Annotator A1 independently labels the clips.
3. Annotator A2 independently labels the clips.
4. Calculate Cohen's kappa.
5. Review disagreements with a third reviewer.
6. Produce adjudicated labels and rerun the evaluation.

No inter-annotator agreement score is reported until the independent annotation is completed.

Source labels, individual annotator labels and adjudicated labels are kept separate.

## 4. Limitations

The experiments have different limitations, and their results should not be merged into a single ranking.

**Hindi EoT-Bench**
- One validation split and one language.
- Results depend on the benchmark's causal evaluation protocol.
- A failed cloud inference run due to a 429 quota error is not treated as a model result.

**Initial Hinglish pilot**
- Only three recordings.
- Limited speaker diversity.
- Only 16 HOLD examples.
- Results are sensitive to the evaluation protocol and timing choices.

**Larger Hinglish clip-level evaluation**
- One source corpus and 44 speakers.
- Read and elicited speech rather than representative spontaneous travel conversations.
- No following audio or conversational pause for most clips.
- Source-label reliability has not yet been independently established.
- Possible overlap between HiACC and Smart Turn training data is unknown.
- No external development set for threshold selection.
- Linguistic error tags are heuristic, and the listening queue still needs manual review.

The larger dataset is a stronger clip-level evaluation, but it does not replace a properly collected causal conversational benchmark.

## 5. Reproduction

### Environment

The project uses Python 3.11.

Example project environment:

```bash
PY=~/miniforge3-arm64/envs/turnsense/bin/python
```

### Existing experiments

Use the corresponding experiment scripts and configurations in the repository to reproduce the Hindi EoT-Bench and original Hinglish pilot results.

### Larger Hinglish evaluation

Download and validate the gated dataset:

```bash
$PY tools/hg.py download
$PY tools/hg.py validate
```

The Hugging Face token can be provided through `HF_TOKEN`, `.env` using `HUGGINGFACE_API_KEY`, or `hf auth login`.

Generate VAD features, score models and evaluate:

```bash
$PY tools/hg.py features
$PY tools/hg.py score --model all
$PY tools/hg.py evaluate
```

Generate reports:

```bash
$PY tools/hg.py analyze
$PY tools/hg.py errors
$PY tools/hg.py compare
```

Run tests:

```bash
$PY -m pytest tests -q
```

The current test suite contains 68 tests: 29 pre-existing and 39 added for the Hinglish evaluation.

### Independent annotation

Each annotator should work independently:

```bash
$PY tools/hg.py packet

$PY tools/hg.py annotate --annotator A1
$PY tools/hg.py annotate --annotator A2

$PY tools/hg.py agreement
$PY tools/hg.py review
$PY tools/hg.py adjudicate

$PY tools/hg.py evaluate --labels adjudicated
```

The annotation workflow supports replay, notes, undo and resuming work.

## 6. Repository layout

| Path | Purpose |
|---|---|
| `tools/hg.py` | Hinglish evaluation CLI |
| `tools/hgold/` | Hinglish evaluation implementation |
| `experiments/hinglish_gold/v1/features/` | Per-clip VAD features |
| `experiments/hinglish_gold/v1/predictions/` | Raw model scores and latency |
| `experiments/hinglish_gold/v1/results/reference/` | Reference-label metrics and operating curves |
| `experiments/hinglish_gold/v1/errors/` | Per-clip decisions and listening queue |
| `reports/hinglish_gold/` | Results, dataset analysis and error reports |
| `data/hinglish_gold/` | Downloaded dataset, manifests and annotations; excluded from Git |

The raw gated dataset, transcripts and annotation files are intentionally excluded from Git.

**Before making the repository public, review the dataset licence and terms.** In particular, the error-analysis report contains short transcript excerpts from a gated dataset. Remove or obtain permission for any material that cannot be redistributed.

## 7. Current status

TurnSense has:
- A Hindi benchmark evaluation.
- An exploratory Hinglish conversational pilot.
- A larger Hinglish clip-level evaluation.
- Model scoring, metrics, confidence intervals and operating-point analysis.
- A reproducible evaluation pipeline and automated tests.
- A prepared independent annotation workflow.

Still pending:
- Independent double annotation and adjudication.
- Manual review of the Hinglish error-analysis queue.
- A larger causal Hinglish conversational dataset containing actual pauses and continuations.
- Evaluation at realistic post-silence decision points.

**The main conclusion so far:** benchmark performance alone is not enough to establish that a voice agent can handle real conversational turn-taking. Dataset construction, speaker diversity, annotation quality and the timing of model invocation all affect what an evaluation can legitimately claim.
