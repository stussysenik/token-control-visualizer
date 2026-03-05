"""
Token Precise Influence Visualizer
===================================
Visualizes how input prompt tokens map to output tokens from an LLM.
Shows textual, semantic, and contextual links between what goes in and what comes out.

Uses tiktoken for accurate BPE tokenization (same tokenizer used by GPT models)
and difflib.SequenceMatcher from stdlib for fuzzy string matching — zero heavy deps.
"""

import math
from difflib import SequenceMatcher
from flask import Flask, render_template, request
import tiktoken

app = Flask(__name__)

# Use cl100k_base encoding — the BPE tokenizer for GPT-4 / GPT-3.5-turbo
ENCODING = tiktoken.get_encoding("cl100k_base")

# Minimum token length to consider for matching.
# Filters out punctuation, articles, and single-char noise tokens.
MIN_TOKEN_LEN = 2

# Score thresholds for connection types
EXACT_SCORE = 1.0
STEM_MIN_SCORE = 0.6
FUZZY_MIN_SCORE = 0.5

# Color palette for connection types
COLORS = {
    "exact": "#22c55e",   # green — identical tokens
    "stem": "#3b82f6",    # blue — stem/prefix overlap
    "fuzzy": "#a855f7",   # purple — fuzzy similarity
}


def tokenize(text: str) -> list[str]:
    """
    Tokenize text using tiktoken's BPE encoding.
    Returns a list of decoded token strings, preserving subword splits
    exactly as the model sees them (e.g. "photosynthesis" → ["photo", "synth", "esis"]).
    """
    token_ids = ENCODING.encode(text)
    return [ENCODING.decode([tid]) for tid in token_ids]


def normalize(token: str) -> str:
    """Lowercase and strip whitespace for comparison."""
    return token.strip().lower()


def stem_match_score(a: str, b: str) -> float:
    """
    Check if one token is a prefix/stem of the other.
    Returns a score between 0.6–0.85 based on overlap ratio,
    or 0.0 if there's no stem relationship.

    Example: "plant" vs "plants" → the shorter is a prefix of the longer → score ~0.83
    """
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    # The shorter must be at least 3 chars to count as a meaningful stem
    if len(shorter) < 3:
        return 0.0
    if longer.startswith(shorter):
        ratio = len(shorter) / len(longer)
        # Scale into 0.6–0.85 range
        return 0.6 + ratio * 0.25
    return 0.0


def fuzzy_match_score(a: str, b: str) -> float:
    """
    Compute fuzzy similarity using difflib.SequenceMatcher.
    Uses the Ratcliff/Obershelp algorithm — finds the longest common subsequence
    then recursively matches the remaining parts on both sides.

    Returns the raw ratio (0.0–1.0). Caller applies threshold filtering.
    """
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def compute_connections(
    prompt_tokens: list[str],
    output_tokens: list[str],
) -> list[dict]:
    """
    Find all meaningful connections between prompt and output tokens.

    For each (prompt_token, output_token) pair, checks in priority order:
      1. Exact match → score 1.0, type "exact"
      2. Stem/prefix match → score 0.6–0.85, type "stem"
      3. Fuzzy match → score 0.5–1.0, type "fuzzy"

    Only the highest-priority match type is kept per pair.
    Tokens shorter than MIN_TOKEN_LEN are skipped entirely.
    """
    connections = []

    for i, pt in enumerate(prompt_tokens):
        if len(pt.strip()) < MIN_TOKEN_LEN:
            continue
        for j, ot in enumerate(output_tokens):
            if len(ot.strip()) < MIN_TOKEN_LEN:
                continue

            npt, not_ = normalize(pt), normalize(ot)

            # Priority 1: Exact match
            if npt == not_:
                connections.append({
                    "from": i,
                    "to": j,
                    "score": EXACT_SCORE,
                    "type": "exact",
                    "from_token": pt,
                    "to_token": ot,
                })
                continue

            # Priority 2: Stem/prefix match
            sscore = stem_match_score(pt, ot)
            if sscore >= STEM_MIN_SCORE:
                connections.append({
                    "from": i,
                    "to": j,
                    "score": sscore,
                    "type": "stem",
                    "from_token": pt,
                    "to_token": ot,
                })
                continue

            # Priority 3: Fuzzy match
            fscore = fuzzy_match_score(pt, ot)
            if fscore >= FUZZY_MIN_SCORE:
                connections.append({
                    "from": i,
                    "to": j,
                    "score": fscore,
                    "type": "fuzzy",
                    "from_token": pt,
                    "to_token": ot,
                })

    return connections


def generate_svg_paths(
    connections: list[dict],
    prompt_count: int,
    output_count: int,
    svg_width: int = 300,
    svg_height: int = 600,
    token_height: int = 32,
    padding_top: int = 8,
) -> list[dict]:
    """
    Generate SVG cubic bezier path data for each connection.

    Layout: prompt tokens are on the left edge (x=0), output tokens on the right (x=svg_width).
    Each token occupies `token_height` pixels vertically.
    Bezier control points are placed at 40% and 60% of the width for smooth S-curves.

    Returns a list of dicts with 'path', 'color', 'opacity', 'width', 'from', 'to' keys.
    """
    # Calculate actual SVG height based on the taller column
    max_tokens = max(prompt_count, output_count, 1)
    actual_height = max_tokens * token_height + padding_top * 2

    paths = []
    for conn in connections:
        # Y position: center of each token's row
        y_from = padding_top + conn["from"] * token_height + token_height / 2
        y_to = padding_top + conn["to"] * token_height + token_height / 2

        # X positions: left edge → right edge
        x_from = 0
        x_to = svg_width

        # Control points at 40% and 60% for smooth S-curve
        cx1 = svg_width * 0.4
        cx2 = svg_width * 0.6

        # SVG cubic bezier: M x0,y0 C cx1,cy1 cx2,cy2 x1,y1
        path = f"M {x_from},{y_from} C {cx1},{y_from} {cx2},{y_to} {x_to},{y_to}"

        # Visual weight scales with match score
        opacity = 0.15 + conn["score"] * 0.6  # 0.15 (weak) → 0.75 (strong)
        width = 1 + conn["score"] * 2          # 1px → 3px

        paths.append({
            "path": path,
            "color": COLORS[conn["type"]],
            "opacity": round(opacity, 2),
            "width": round(width, 1),
            "from_idx": conn["from"],
            "to_idx": conn["to"],
            "score": conn["score"],
            "type": conn["type"],
            "from_token": conn["from_token"],
            "to_token": conn["to_token"],
        })

    return paths, actual_height


@app.route("/")
def index():
    """Serve the main page with input textareas."""
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    HTMX endpoint: tokenize both texts, compute connections,
    generate SVG paths, and return an HTML fragment for swap.
    """
    prompt_text = request.form.get("prompt_text", "").strip()
    output_text = request.form.get("output_text", "").strip()

    if not prompt_text or not output_text:
        return '<div id="results" class="results-empty">Please enter both prompt and output text.</div>'

    prompt_tokens = tokenize(prompt_text)
    output_tokens = tokenize(output_text)
    connections = compute_connections(prompt_tokens, output_tokens)

    svg_width = 300
    token_height = 32
    padding_top = 8
    paths, svg_height = generate_svg_paths(
        connections,
        len(prompt_tokens),
        len(output_tokens),
        svg_width=svg_width,
        token_height=token_height,
        padding_top=padding_top,
    )

    # Count connections by type for the summary
    counts = {"exact": 0, "stem": 0, "fuzzy": 0}
    for c in connections:
        counts[c["type"]] += 1

    return render_template(
        "results.html",
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        paths=paths,
        svg_width=svg_width,
        svg_height=svg_height,
        token_height=token_height,
        padding_top=padding_top,
        counts=counts,
        total_connections=len(connections),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001, use_reloader=False)
