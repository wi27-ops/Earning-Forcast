import re
from pathlib import Path

import polars as pl


# Montants, pourcentages, bps ou chiffres financiers
NUMBER_PATTERN = re.compile(
    r"(?:[$€£]\s*)?\d+(?:[.,]\d+)?\s*(?:%|billion|million|thousand|bn|mn|m|k|bps|basis points?)?",
    re.IGNORECASE,
)

# Fourchettes chiffrées : "10% to 12%", "between 2.5 and 3.0", "$1.10 - $1.20"
RANGE_PATTERN = re.compile(
    r"\b(?:between\s+)?[$€£]?\d+(?:[.,]\d+)?\s*%?\s*(?:to|and|-|–)\s*[$€£]?\d+(?:[.,]\d+)?\s*%?",
    re.IGNORECASE,
)

# Fourchettes qualitatives typiques des earnings calls ("mid-single digits", "low teens")
QUAL_RANGE_PATTERN = re.compile(
    r"\b(?:low|mid|high)[\s-]+(?:single|double)[\s-]+digits?\b|\b(?:low|mid|high)[\s-]+teens\b",
    re.IGNORECASE,
)

# Périodes fiscales (Q1-Q4, FY25, fiscal 2026, next quarter, full year...)
PERIOD_PATTERN = re.compile(
    r"\b(?:q[1-4](?:\s*(?:fy)?\d{2,4})?|fy\s*\d{2,4}|fiscal\s+(?:year\s+)?\d{2,4}"
    r"|(?:first|second|third|fourth)\s+(?:quarter|half|year))\b"
    r"|\b(?:next|upcoming|full|current|rest of the)\s+(?:quarter|year|fiscal\s+year|half)\b",
    re.IGNORECASE,
)

# Indices que la phrase parle du passé plutôt que d'une prévision future
PAST_CUE_PATTERN = re.compile(
    r"\b(?:last quarter|last year|prior year|a year ago|in the prior quarter|compared to last year)\b",
    re.IGNORECASE,
)


def is_standalone_year(token: str) -> bool:
    """Vérifie si un extrait est juste une année civile/fiscale (ex: '2020') sans unité."""
    cleaned = token.strip()
    if re.fullmatch(r"20\d{2}", cleaned):
        return True
    return False


def extract_refined(sentence: str) -> dict:
    """Extrait les chiffres nettoyés, fourchettes (chiffrées ou qualitatives) et périodes."""
    raw_nums = [m.group(0).strip() for m in NUMBER_PATTERN.finditer(sentence)]
    numbers = [
        n for n in raw_nums
        if re.search(r"\d", n) and not is_standalone_year(n)
    ]

    num_ranges = [m.group(0).strip() for m in RANGE_PATTERN.finditer(sentence)]
    qual_ranges = [m.group(0).strip() for m in QUAL_RANGE_PATTERN.finditer(sentence)]
    periods = [m.group(0).strip() for m in PERIOD_PATTERN.finditer(sentence)]
    has_past_cue = bool(PAST_CUE_PATTERN.search(sentence))

    has_num = len(numbers) > 0
    has_range = (len(num_ranges) + len(qual_ranges)) > 0
    has_period = len(periods) > 0

    return {
        "numbers_found": " | ".join(dict.fromkeys(numbers)),
        "ranges_found": " | ".join(dict.fromkeys(num_ranges + qual_ranges)),
        "periods_found": " | ".join(dict.fromkeys(periods)),
        "has_number": has_num,
        "has_range": has_range,
        "has_period": has_period,
        "has_past_cue": has_past_cue,
        "is_strong_forecast": (has_num or has_range) and has_period and not has_past_cue,
    }


def main() -> None:
    in_path = Path("data/interim/sentences_candidates.parquet")
    out_path = Path("data/interim/candidates_with_numbers.csv")

    df = pl.read_parquet(in_path)
    df_cand = df.filter(pl.col("is_candidate"))

    rows = []
    for row in df_cand.iter_rows(named=True):
        rows.append({**row, **extract_refined(row["sentence"])})

    df_out = pl.DataFrame(rows)
    df_out.write_csv(out_path)

    total = df_out.height
    with_num = df_out.filter(pl.col("has_number")).height
    with_range = df_out.filter(pl.col("has_range")).height
    strong = df_out.filter(pl.col("is_strong_forecast")).height

    print(f"Candidates totales     : {total}")
    print(f"Avec chiffre (hors an) : {with_num} ({with_num / total * 100:.1f}%)")
    print(f"Avec fourchette        : {with_range} ({with_range / total * 100:.1f}%)")
    print(f"Prévisions fortes      : {strong} ({strong / total * 100:.1f}%)")
    print(f"Sauvegardé dans        : {out_path}")


if __name__ == "__main__":
    main()
