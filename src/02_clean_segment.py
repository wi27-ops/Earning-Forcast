import re
from pathlib import Path

import polars as pl
import yaml


def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# Common phrases/patterns that usually indicate call operator boilerplate or safe-harbor disclaimers
NOISE_PATTERNS = [
    r"\b(good morning|good afternoon|good evening),?\s+and welcome to\b.*",
    r"\b(operator|moderator)\s*:\s*.*",
    r"\bthis call is being recorded\b.*",
    r"\bforward-looking statements?\b.*",
    r"\bsafe harbor\b.*",
    r"\bactual results (may|could|might) differ materially\b.*",
    r"\bnon-gaap (financial )?measures?\b.*",
]

# Keywords that suggest a sentence might contain a forecast, guidance, or expectation
FORECAST_CUES = [
    "expect",
    "expects",
    "expected",
    "guidance",
    "guide",
    "guiding",
    "forecast",
    "forecasts",
    "forecasted",
    "outlook",
    "project",
    "projects",
    "projected",
    "anticipate",
    "anticipates",
    "anticipated",
    "estimate",
    "estimates",
    "estimated",
    "target",
    "targets",
    "targeted",
    "aim",
    "aims",
    "aimed",
    "see revenue",
    "see sales",
    "see eps",
    "see earnings",
    "see margin",
]


def clean_transcript_text(text: str) -> str:
    """Remove common call boilerplate/disclaimers and normalize spacing."""
    cleaned = text

    for pattern in NOISE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)

    # Normalize line breaks and multiple spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_sentences(text: str) -> list[str]:
    """
    Split text into sentences while avoiding common splits on decimals (e.g. 4.5%)
    and common abbreviations (e.g. U.S., Inc., Corp., Dr., Mr., Mrs., Ms., vs., etc.).
    """
    if not text:
        return []

    # Protect decimals like 3.5 or 0.25 temporarily
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", text)

    # Protect common abbreviations temporarily
    abbreviations = [
        r"U\.S\.",
        r"U\.K\.",
        r"Inc\.",
        r"Corp\.",
        r"Co\.",
        r"Ltd\.",
        r"Dr\.",
        r"Mr\.",
        r"Mrs\.",
        r"Ms\.",
        r"vs\.",
        r"etc\.",
        r"e\.g\.",
        r"i\.e\.",
        r"approx\.",
    ]
    for abbr in abbreviations:
        protected = re.sub(
            abbr,
            lambda m: m.group(0).replace(".", "<DOT>"),
            protected,
            flags=re.IGNORECASE,
        )

    # Split on sentence-ending punctuation followed by whitespace
    raw_sentences = re.split(r"(?<=[.!?])\s+", protected)

    sentences = []
    for sent in raw_sentences:
        restored = sent.replace("<DOT>", ".").strip()
        # Skip tiny fragments or pure punctuation
        if len(restored) >= 15:
            sentences.append(restored)

    return sentences


def find_forecast_cues(sentence: str) -> list[str]:
    """Return matching forecast cue words/phrases found in a sentence."""
    lower = sentence.lower()
    return [cue for cue in FORECAST_CUES if cue in lower]


def main() -> None:
    cfg = load_config()
    raw_path = Path(cfg["ingestion"]["output_dir"]) / "sp500_14_tickers_raw.parquet"
    interim_dir = Path("data/interim")
    interim_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pl.read_parquet(raw_path)

    # Keep only non-truncated transcripts with non-empty text
    df_valid = df_raw.filter((~pl.col("is_truncated")) & (pl.col("raw_text").str.len_chars() > 0))
    print(f"Kept {df_valid.height} / {df_raw.height} transcripts after dropping truncated rows.")

    sentence_rows = []
    for row in df_valid.iter_rows(named=True):
        cleaned_text = clean_transcript_text(row["raw_text"])
        sentences = split_sentences(cleaned_text)

        for idx, sent in enumerate(sentences):
            cues = find_forecast_cues(sent)
            sentence_rows.append(
                {
                    "ticker": row["ticker"],
                    "company": row["company"],
                    "year": row["year"],
                    "quarter": row["quarter"],
                    "date": row["date"],
                    "sentence_idx": idx,
                    "sentence": sent,
                    "is_candidate": len(cues) > 0,
                    "matched_cues": ", ".join(cues),
                }
            )

    df_sentences = pl.DataFrame(sentence_rows)
    out_path = interim_dir / "sentences_candidates.parquet"
    df_sentences.write_parquet(out_path)

    total_sents = df_sentences.height
    total_cands = df_sentences.filter(pl.col("is_candidate")).height
    pct = (total_cands / total_sents * 100) if total_sents else 0.0

    print(f"Saved {total_sents} total sentences ({total_cands} candidates = {pct:.1f}%) to {out_path}")

    per_ticker = (
        df_sentences.group_by("ticker")
        .agg(
            pl.len().alias("sentences"),
            pl.col("is_candidate").sum().alias("candidates"),
        )
        .sort("candidates", descending=True)
    )
    print("\n--- Candidate sentences per ticker ---")
    print(per_ticker)


if __name__ == "__main__":
    main()
