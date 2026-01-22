# Healthcare Intents 120k (Synthetic v1)
Generated: 2025-10-21T04:32:21Z

- 10 intents × 12,000 each = 120,000 rows
- Splits: Train 70%, Val 15%, Test 15% (stratified by intent)
- Noise: level 0/1/2 injected (typos, casing, emojis, fillers, abbreviations, extra whitespace, unicode confusables)

## Columns
- id (int): unique row id
- text (str): user message
- intent (str): one of 10 intents
- source (str): synthetic_v2
- split (str): train|val|test
- notes (str): 'auto_synth'
- noise_level (int): 0 (none), 1 (light), 2 (heavy)

## License
CC BY 4.0 — synthetic data for research/education.

## Suggested Use
- Filter by split; train baselines (TF-IDF + LR/SVM), then fine-tune DistilBERT/BERT-base.
- For safety, route messages that match emergency patterns directly to EMERGENCY.
