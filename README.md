# First Folio

A Shakespearean verse studio and deterministic reinforcement learning verifier for 1609 Quarto sonnets.

## What's inside

- `shakespeare_reward.py`: A deterministic Python verifier using CMUdict (`pronouncing`). It enforces exact 14-line structure, strict `ABAB CDCD EFEF GG` vowel-and-coda rhymes (blocking identical and shared-root rhymes like `rise`/`arise`), multi-pronunciation 10-syllable iambic pentameter (allowing 11 syllables only on unstressed feminine endings), a 5-gram anti-plagiarism gate against all 154 real sonnets, an anachronism filter for modern tech words, and an inverse-frequency 1609 vocabulary bonus with the top 50 generic sonnet words stripped.
- `train_shakespeare_tinker.py`: Pure GRPO training loop (`G=8`, zero SFT steps) driven directly by the verifier.
- `bard_app.py`: A letterpress broadside web studio on port `8781` supporting Sonnet, Soliloquy, and Dialogue forms with live scansion metrics and saved folio history.

## Quick start

```bash
uv venv --python 3.12
uv pip install -e .
python bard_app.py
```

Open `http://127.0.0.1:8781` to compose.
