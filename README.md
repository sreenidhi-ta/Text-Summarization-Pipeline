# Text Summarization Pipeline

A lightweight, deployment-ready Jupyter Notebook that summarizes raw text with configurable length controls, empty/long-input handling, and automated factual-accuracy evaluation.

## Model & Prompting
- **Model:** [`t5-small`](https://huggingface.co/google-t5/t5-small) via Hugging Face `transformers` (runs locally on CPU or GPU with no API keys required).
- **Prompt Design:** Uses the task-conditioning prefix `"summarize: "` before each input sequence, matching T5's text-to-text pretraining format.
- **Decoding Parameters:** Beam search (`num_beams=4`), `length_penalty=2.0`, and `early_stopping=True` for concise, coherent summaries.

## Handling Edge Cases
- **Empty / Whitespace Input:** Raises a clear `ValueError` immediately before tokenization.
- **Excessively Long Input:** Automatically splits text into sentence-aligned chunks under 480 tokens, summarizes each chunk, and performs a final reduction pass (map-reduce summarization).

## Quickstart