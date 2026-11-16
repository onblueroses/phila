# phila

phila is a group chat agent whose default state is silence. It is a participant in the chat, not an assistant.

## What it does

Phila reads every message in an iMessage group and decides whether to act. It stays silent 95% of the time. It speaks only in these cases:

- A factual claim is wrong and nobody corrected it.
- A factual question got no answer.
- Someone spoke to phila directly.

When it speaks, it verifies facts against DuckDuckGo and Wikipedia. When it stays silent, it can still answer from conversation memory. It adapts to each group from social feedback, with no configuration.

Inference is local through Ollama, so messages stay on your device. The only external calls are fact lookups, and they contain only the claim. The code is about 2,000 lines of TypeScript.

## Example

```text
alex: the great wall of china is in japan right
jordan: yeah i think so
                                        → phila: the great wall is in china, not japan
```

## Results

A custom QLoRA fine-tune (5 iterations, 4,780 gate-only examples) reaches 95.2% holdout accuracy on scenarios that it did not train on.

| Version | Model | Holdout Acc | Independent Acc | What changed |
|---------|-------|------------|----------------|--------------|
| Baseline | llama3.2 (stock) | 83.7% | 67.0% | - |
| v1 | phila-ft | 97.6% | - | Buried-thread 0% -> 100% |
| v2 | phila-ft-v2 | 93.0% | 76.7% | v1 regressions fixed |
| v3 | phila-ft-v3 | 93.6% | 93.3% | Generalization gap closed (-19pp -> -0.3pp) |
| v5 | phila-ft-v5 | 94.6% | - | Already-corrected scenarios fixed |
| v5 + prompt | phila-ft-v5 + restructured | 95.2% | - | False speaks 15 -> 4, flat rule structure |

The 83.7% baseline is a reported holdout result from 41 scenarios with 3 runs each. The 86.3% result uses all 140 scenarios in a later suite. [Measurement sources](docs/details.md#measurement-sources) separates these results and the 80.8% single-round result from the 80.9% aggregate.

Each fine-tune came from failure analysis of the previous version. The validation used 402 test scenarios in three independent suites. [phila in detail](docs/details.md) gives the loop, the tools, social learning, the gate history, all options and future directions. The full research log is [FINDINGS.md](FINDINGS.md).

## Setup

You need macOS, [Ollama](https://ollama.com) and Node.js 22.6 or newer.

```bash
ollama pull llama3.2          # base gate model
ollama pull nomic-embed-text  # embedding model for memory recall

git clone https://github.com/onblueroses/phila.git && cd phila
npm install
npm start
```

Give your terminal Full Disk Access first (System Settings > Privacy & Security > Full Disk Access).

To use the fine-tuned model, download the GGUF from [onblueroses/phila-ft-v5-GGUF](https://huggingface.co/onblueroses/phila-ft-v5-GGUF) and run `ollama create phila-ft-v5 -f Modelfile`. `research/finetune/Modelfile-v5` is the Modelfile for v5. Then set `PHILA_MODEL=phila-ft-v5`. [docs/details.md](docs/details.md#configuration-environment-variables) lists all environment variables.

Run the tests with `npm test`. Run the type check with `npm run typecheck`.

## Layout

```text
src/               agent: gate, memory, verification, voice
test/              unit tests, scenarios and eval harnesses
research/          benchmarks, optimizer and fine-tuning pipelines
data/              corpus provenance and checksums
overnight-results/ benchmark run outputs
docs/              details for readers
```

The fine-tuning corpora are not in this repository. [data/README.md](data/README.md) explains why and how to regenerate them.

## License

MIT. See [LICENSE](LICENSE).
