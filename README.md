# OpenCrunch

Context compression toolkit for LLM conversations. Reduce token usage while preserving conversation quality.

## Features

- **Compressor** — Multiple strategies (trim, dedup, summarize) to reduce token count
- **Pruner** — Score-based removal of low-value messages (filler, acknowledgements)
- **QualityScorer** — Measure compression fidelity (coverage, coherence, information density)
- **Auditor** — Track compression operations and aggregate statistics
- **API Wrappers** — Drop-in wrappers for OpenAI and Anthropic with transparent compression

## Installation

```bash
pip install -e .

# With OpenAI support
pip install -e ".[openai]"

# With Anthropic support
pip install -e ".[anthropic]"

# Everything
pip install -e ".[all]"
```

## Quick Start

```python
from opencrunch import Compressor, Pruner, QualityScorer

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hey, um, I basically need help with Python."},
    {"role": "assistant", "content": "Sure! What do you need help with?"},
    {"role": "user", "content": "ok"},
    {"role": "user", "content": "thanks"},
    {"role": "user", "content": "How do decorators work?"},
]

# Compress
compressor = Compressor(strategy="trim")
compressed = compressor.compress(messages)

# Prune low-value messages
pruner = Pruner(threshold=0.3)
pruned = pruner.prune(compressed)

# Check quality
scorer = QualityScorer()
report = scorer.report(messages, pruned)
print(report)
```

### Using API Wrappers

```python
from opencrunch.wrappers import OpenAIWrapper

wrapper = OpenAIWrapper(api_key="sk-...", strategy="trim")
response = wrapper.send(messages)  # auto-compresses before sending
```

## Compression Strategies

| Strategy    | Description                                       |
|-------------|---------------------------------------------------|
| `trim`      | Remove filler words, collapse punctuation/spaces   |
| `dedup`     | Remove near-duplicate consecutive messages          |
| `summarize` | Replace older messages with a summary placeholder   |

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

## Running Benchmarks

```bash
python benchmarks/run.py
```

## License

MIT
