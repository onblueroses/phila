# phila in detail

This file keeps the detail from the earlier README. The [README](../README.md) gives the short version. The full research log and method are in [FINDINGS.md](../FINDINGS.md).

## The loop

Phila runs a continuous observe-decide-act-learn loop:

```
               ┌─────────────────────────────────────────┐
               │            OBSERVE                       │
               │  iMessage watcher polls for new messages │
               │  batcher collects burst, waits 3s quiet  │
               └──────────────┬──────────────────────────┘
                              │
               ┌──────────────▼──────────────────────────┐
               │            DECIDE                        │
               │  speak gate: local LLM evaluates batch   │
               │  95.2% accuracy (custom fine-tuned 3B)   │
               └──────┬─────────────────┬────────────────┘
                      │                 │
               SILENT (95%)        SPEAK (5%)
                      │                 │
               ┌──────▼────┐    ┌───────▼───────────────┐
               │  RECALL   │    │       ACT              │
               │  semantic  │    │  verify claim against  │
               │  memory    │    │  external sources      │
               │  search    │    │  voice filter: enforce │
               │  (embed +  │    │  personality           │
               │  cosine)   │    │  send response         │
               └──────┬─────┘    └───────────────────────┘
                      │
               has relevant facts?
                yes → respond from memory
                 no → stay silent
                              │
               ┌──────────────▼──────────────────────────┐
               │            LEARN                         │
               │  extract facts → embed → store in SQLite │
               │  detect feedback → adjust speak bias     │
               │  prune old messages → summarize context  │
               └─────────────────────────────────────────┘
```

The gate evaluates every batch of messages and almost always returns SILENT. It speaks only in these cases:

- A factual claim is wrong and nobody corrected it.
- A factual question got no answer.
- Someone spoke to phila directly.

Everything else gets silence: emotional conversations, jokes, banter, small talk, gossip and opinions. It never says "great question." It does not give advice that nobody asked for.

This is harder than it sounds. Language models are trained to respond. The design challenge is to teach one not to respond: to see that the best action now is no action.

## Tool use

Phila uses two tools in its decision loop.

**Semantic memory recall.** When the gate says SILENT, phila checks whether someone asks about something from earlier in the chat. It embeds the message with `nomic-embed-text` and computes cosine similarity against stored fact embeddings in SQLite. If it finds relevant facts, it responds from memory. This catches questions like "where are we meeting?" or "who said they'd drive?" without hardcoded patterns. The similarity search generalizes to any recall query.

**Fact verification.** When the gate says SPEAK for a wrong-fact correction, phila verifies the claim against external sources (DuckDuckGo Instant Answer API, Wikipedia) before it responds:

- If the search confirms the correction, it responds with confidence.
- If the search contradicts the LLM's answer, it uses the verified information.
- If the search returns nothing, it uses the LLM response.

The verification never blocks for more than 3 seconds.

## The stack

TypeScript, `@photon-ai/imessage-kit`, Ollama, `better-sqlite3`

| Infrastructure | Value |
|----------------|-------|
| Test scenarios | 146 original + 174 independent + 82 adversarial |
| Unit + integration tests | 224 |
| Architecture iterations | 8 (3 hierarchical, 4 dual-pass, 1 monolithic winner) |
| Optimizer generations | 750+ |
| Fine-tune versions | 5 (v1-v5), 4,780 gate-only examples (v5) |
| Fine-tune GPU | Vast.ai RTX 4090, QLoRA r=16 a=32 |
| Fine-tuned model | [onblueroses/phila-ft-v5-GGUF](https://huggingface.co/onblueroses/phila-ft-v5-GGUF) |
| Optimal inference params | temperature 0.1, topP 0.52, numPredict 64 |

## Social learning

Your work chat and your college friends chat have different norms. Phila learns these norms without configuration, prompts or instructions.

When someone says "thanks phila" or "good one," phila gets slightly more willing to speak in that group. When someone says "not now" or "shut up," that signal has 2.5x the weight. This asymmetry is deliberate. People say "thanks" casually. They do not say "shut up" casually.

```
jordan: phila shut up nobody asked
                        → speak bias: -0.05 (quieter in this group)

...later...

alex: thanks phila that was helpful
                        → speak bias: +0.02 (slightly more willing)
```

Over time each group chat gets its own version of phila. The one in your cooking group might speak about recipes. The one in your sports chat might learn to stay quiet during game threads.

Phila also extracts and stores facts from conversations (logistics, commitments, preferences). It builds summarized group notes from pruned message history. Each group collects its own context, and this context informs future decisions.

All of this stays in local SQLite. There is no cloud and no sync.

## Privacy

Phila runs a local language model through Ollama. Messages never leave your device. There are no API calls to OpenAI, no cloud and no telemetry. The only external calls are fact verification lookups against DuckDuckGo and Wikipedia when phila detects a wrong-fact claim. Those queries contain only the factual claim, never the conversation or the participants.

Trust comes from the architecture, not from a privacy policy.

## Building the gate

### The capability wall

The hardest failure was the buried-thread case. Someone asks a factual question, five people change the subject, and nobody answers. Phila should speak, but it did not.

We validated the speak gate against 146 test scenarios in 9 categories, with a strict train/holdout split. An automated optimizer mutated the prompt and inference parameters over 750+ generations. It used statistical significance gating (p < 0.10). A reward-hacking detector rolled back any change that improved train accuracy but degraded holdout by more than 3%.

Nothing beat the baseline. A dedicated probe across 4 models, 4 prompt variants and 30 generated scenarios gave a 0% pass rate on buried-thread for every combination. No rephrasing changed the result.

The 3B models do not scan the full conversation history when the relevant signal is several messages back and the recent context is unrelated noise. This is a limit of model capability, not a prompt problem.

### Fine-tuning

Fine-tuning fixed it.

QLoRA on a first dataset of 755 targeted examples moved the buried-thread category from 0% to 100%. But the model regressed on three cases that it handled correctly before: standalone unanswered questions, unanswered history questions and sarcastic wrong-fact detection. All three dropped from 100% to 0%. The model specialized too far in one direction.

The second fine-tune (v2) added 383 examples for exactly those three failures, on top of the original 755. That made 1,138 in total. All four regression scenarios came back to 100%.

But v2 had a problem. The dual-pass v2 gate reached 80.9% across three rounds on 174 independent scenarios. Claude Opus generated these scenarios from category definitions alone. The 11pp gap between the hand-crafted and independent suites showed that the model learned our specific test patterns, not the general skill.

**v3 fixed the root cause.** We rebuilt the training data from the start: 3,799 gate-only examples with a 59.3% speak ratio. The data used Opus-generated scenarios that match the distribution of the independent suite. The generalization gap disappeared.

| Metric | llama3.2 (base) | phila-ft-v2 | **phila-ft-v3** |
|--------|----------------|-------------|-----------------|
| Original suite accuracy | 86.3% | 90.3% | **93.6%** |
| Independent suite accuracy | 67.0% | 76.7% | **93.3%** |
| Generalization gap | -19.3pp | -13.6pp | **-0.3pp** |
| Recall | 0.446 | 0.612 | **0.890** |
| Precision | 0.983 | 0.984 | **0.994** |

**v5 targeted the last known limitation:** "already corrected" scenarios, where someone states a wrong fact but another person already corrected it. We added 70 targeted examples to the v3 dataset. Then a 93-generation prompt optimizer found the best example count (7 worked examples). Research into system prompt patterns from major AI labs led us to restructure the rules as flat NEVER SPEAK / ALWAYS SPEAK blocks instead of nested conditionals.

| Metric | v3 (production baseline) | **v5 + restructured prompt** |
|--------|------------------------|------------------------------|
| Holdout accuracy | 93.6% | **95.2%** |
| Holdout 95% CI | - | **[90.1%, 99.0%]** |
| Precision | 0.957 | **0.983** |
| Recall | 0.865 | **0.912** |
| F1 | 0.909 | **0.946** |
| False speaks | - | **4** |
| "Already corrected" pass rate | flaky | **100%** |

### Cross-suite validation (15 runs per scenario per round)

| Configuration | Original suite | Independent suite | Generalization gap |
|---------------|---------------|-------------------|-------------------|
| Monolithic (base) | 86.3% | 67.0% | -19.3pp |
| Monolithic ft-v2 | 90.3% | 76.7% | -13.6pp |
| Dual-pass ft-v2 | 91.9% | 80.9% | -11.0pp |
| **Monolithic ft-v3** | **93.6%** | **93.3%** | **-0.3pp** |

The independent suite uses 174 scenarios that Claude Opus generated from category definitions alone, with no examples from the original test set. v3 closed almost all of the generalization gap because it trained on data that matches the independent distribution.

### Measurement sources

The percentages above cover different measurements:

- **83.7%**: [the April 2 holdout report](../FINDINGS.md#fine-tuning-deep-eval--2026-04-02) records 41 unseen scenarios with 3 runs each. This gives 123 decisions. The repository retains the report but no raw output for this measurement.
- **86.3%**: monolithic llama3.2 made 1,813 correct decisions out of 2,100 in the [first original-suite round](../overnight-results/original-monolithic-llama3-2-15runs.json). It covers all 140 scenarios with 15 runs each, including training scenarios.
- **80.8%**: dual-pass phila-ft-v2 made 2,109 correct decisions out of 2,610 in the [first independent-suite round](../overnight-results/20260404-2058/independent-dual-phila-ft-v2-15runs.json).
- **80.9%**: combine that round with [round 2](../overnight-results/20260404-2058/independent-dual-phila-ft-v2-r2.json) and [round 3](../overnight-results/20260404-2058/independent-dual-phila-ft-v2-r3.json). They record 2,106 and 2,121 correct decisions. The total is 6,336 out of 7,830 across 174 scenarios with 15 runs per round.

For the same three rounds, dual-pass v2 records 5,788 correct decisions out of 6,300 on the original suite: **91.9%**. The difference is **11.0 percentage points**. The [retained directory](../overnight-results/20260404-2058/) contains each round. Top-level copies of round 1 and round 2 duplicate those files and do not add evaluations.

### What I learned

Silence is easy. Talking at the right time is hard.

When I ran llama3.2 against the test scenarios, it passed every silence case on the first try: small talk, emotions, jokes, opinions and questions with an answer. It never talked too much. The problem was the opposite. A model that hears "your default is silence" must override that default when it sees a factual error.

A simpler prompt made things worse. Smaller models need more structure, not less. Priority ordering ("ALWAYS SPEAK for these, STAY SILENT for everything else") did better than percentage framing ("stay silent 95% of the time"). Clear rules did better than vague guidance. The default of silence on a parse failure is important. When the model outputs malformed JSON, phila treats it as silence. Thus the worst failure is to be too quiet, never too loud.

**Decomposition does not work at 3B.** I tried to split the monolithic gate into stages: a fast classifier ("is this social or does it need attention?") and then a specialized handler. I benchmarked three iterations. The classifier at numPredict=4 collapsed to 26% recall, because it chose "social" when uncertain. A binary filter with the full monolithic prompt as fallback got to 78% accuracy, but it still lost 16pp against the monolithic gate. At 3B scale, classification and reasoning are coupled in one pass. Separate stages break the connection that the small model relies on.

**Your test suite is lying to you.** Across three rounds, dual-pass v2 scored 91.9% on our hand-crafted scenarios. It scored 80.9% on an independent suite of 174 scenarios. A different model generated that suite from category definitions alone. That is an 11pp gap. The hand-crafted scenarios were easier because they came from the same distribution as the gate prompt and the fine-tuning data. Cross-suite validation should be standard for any agent eval. Single-source test sets overstate real-world performance.

**Small models need examples, not descriptions.** Abstract instructions ("correct wrong facts") fail. Concrete worked examples in the system prompt make 3B models work. We tested 5 layers (3 to 11 examples), and 7 is the best count. Below 7, false speaks are high. Above 7, the model is too silent.

**Flat rules beat nested conditionals.** "Rule 2: correct wrong facts BUT if already corrected STAY SILENT" confused the model. Two separate rules, "NEVER SPEAK: already corrected" and "ALWAYS SPEAK: wrong fact uncorrected", fixed the oldest failure mode.

## Configuration (environment variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `PHILA_MODEL` | `llama3.2` | Ollama model name |
| `PHILA_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model for memory recall |
| `PHILA_OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint |
| `PHILA_BATCH_WINDOW` | `3000` | ms to wait for a message burst to settle |
| `PHILA_MEMORY_WINDOW` | `50` | number of recent messages to include as context |
| `PHILA_DB_PATH` | `phila.db` | SQLite database path |
| `PHILA_PRUNE_DAYS` | `7` | Delete messages older than N days |
| `PHILA_GATE` | `monolithic` | Gate mode: `monolithic` (single pass), `dual` (monolithic + semantic memory recall). `src/config.ts` also accepts `hierarchical`. |

## Research infrastructure

`research/` contains the benchmark and optimization pipeline:

- adversarial scenario generation
- single-elimination tournaments with paired t-tests
- multi-model benchmarking
- prompt injection resilience tests
- context window degradation analysis
- an independent scenario generator

`research/finetune/` has the QLoRA fine-tuning pipeline (Unsloth + Vast.ai). `research/v3-finetune/` has the v3 dataset generation pipeline: corpus transformers, synthetic generators and a merge/dedup/split tool.

The fine-tuning corpora are not in this repository. The v3 set comes partly from the AMI Meeting Corpus (CC BY 4.0) and from television transcripts. The MIT license of this repository does not permit redistribution of those transcripts. [data/README.md](../data/README.md) documents the provenance of each source and how to regenerate the corpora. `data/CHECKSUMS.sha256` pins the exact files behind the published results.

## Future directions

- **Proactive recall.** "Hey, you mentioned wanting to try that restaurant last week, they have a special tonight". This starts from stored context instead of a trigger. It needs a different trust model and a different gate.
- **Implicit context extraction.** Phila does not always extract "I can't eat that" as a dietary restriction. The extraction prompt captures explicit facts well but misses implications.
- **Multi-language support.** The gate prompt and training data are English-only. Code-switching in multilingual group chats is a known failure mode (the 82-scenario adversarial suite confirms this).
- **Larger context windows.** Gate accuracy degrades past 200 messages (tested up to 500). Longer group conversations could benefit from summarization or a sliding window.
