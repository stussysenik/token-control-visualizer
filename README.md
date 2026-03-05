# Token Influence Visualizer

Visualizes how input prompt tokens map to output tokens from an LLM — showing exact, stem/prefix, and fuzzy matches with interactive SVG connection lines.

## Quick Start

```bash
pip install flask tiktoken
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

## Usage

1. Paste your prompt in the left textarea
2. Paste the LLM output in the right textarea
3. Click **Analyze Token Connections**
4. Hover over any token to see its connections highlighted

## Connection Types

| Type | Color | Score | Example |
|------|-------|-------|---------|
| Exact match | Green | 1.0 | "plants" ↔ "plants" |
| Stem/prefix | Blue | 0.6–0.85 | "plant" ↔ "plants" |
| Fuzzy match | Purple | 0.5–0.7 | "photo" ↔ "Photos" |

## Stack

- **Backend**: Flask + tiktoken + difflib (stdlib)
- **Frontend**: HTMX (14KB CDN) + inline vanilla JS
- **Rendering**: Server-generated SVG bezier curves
- No npm, no node_modules, no build step
