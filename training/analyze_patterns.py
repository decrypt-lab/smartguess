"""
training/analyze_patterns.py
Extrae patrones estructurales estadísticos del dataset de contraseñas.
Genera models/patterns.json con la distribución de patrones y sus parámetros.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


# ─────────────────────────── Clasificación de tokens ────────────────────────

def classify_char(c: str) -> str:
    """Clasifica un carácter en su categoría morfológica."""
    if c.isdigit():
        return "D"          # Digit
    if c.isalpha() and c.islower():
        return "l"          # lowercase letter
    if c.isalpha() and c.isupper():
        return "u"          # uppercase letter
    return "S"              # Symbol / special


def password_to_pattern(password: str) -> str:
    """
    Convierte una contraseña en su patrón comprimido.
    Ejemplo: "victor2023!" → "lllllllDDDDS"
    Comprimido: "lDdS" (run-length no se aplica, se colapsan runs del mismo tipo)
    """
    if not password:
        return ""
    pattern = [classify_char(c) for c in password]
    # Colapsar runs consecutivos del mismo tipo
    collapsed = [pattern[0]]
    for ch in pattern[1:]:
        if ch != collapsed[-1]:
            collapsed.append(ch)
    return "".join(collapsed)


# ───────────────────────────── Análisis principal ───────────────────────────

YEAR_RE    = re.compile(r"(19|20)\d{2}")
LEET_MAP   = str.maketrans("aeiost", "431057")


def has_leet(word: str) -> bool:
    """Detecta si la contraseña contiene sustituciones leet comunes."""
    return any(c in "431057" for c in word)


def analyze_patterns(wordlist_path: str) -> dict:
    """
    Analiza el dataset y retorna un dict con:
        patterns        — Frecuencia de cada patrón morfológico
        lengths         — Distribución de longitudes
        year_suffix     — % de contraseñas que terminan en año
        digit_suffix    — % de contraseñas que terminan en dígitos
        symbol_suffix   — % de contraseñas que terminan en símbolo
        common_suffixes — Top-50 sufijos más frecuentes
        leet_rate       — % de contraseñas con substitución leet
    """
    pattern_counter: Counter[str] = Counter()
    length_counter:  Counter[int] = Counter()
    suffix_counter:  Counter[str] = Counter()

    total = 0
    year_count   = 0
    digit_suffix = 0
    sym_suffix   = 0
    leet_count   = 0

    with open(wordlist_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            pwd = line.strip()
            if not pwd:
                continue
            total += 1

            pattern_counter[password_to_pattern(pwd)] += 1
            length_counter[len(pwd)] += 1

            # Sufijos
            if YEAR_RE.search(pwd[-6:]):
                year_count += 1
            if pwd[-1].isdigit():
                digit_suffix += 1
            if not pwd[-1].isalnum():
                sym_suffix += 1

            # Sufijos literales (últimos 1–4 chars)
            for n in range(1, min(5, len(pwd))):
                suffix_counter[pwd[-n:]] += 1

            if has_leet(pwd):
                leet_count += 1

    top_patterns = [
        {"pattern": pat, "count": cnt, "pct": round(cnt / total * 100, 2)}
        for pat, cnt in pattern_counter.most_common(100)
    ]

    length_dist = {
        str(ln): cnt for ln, cnt in sorted(length_counter.items())
    }

    top_suffixes = [
        {"suffix": suf, "count": cnt}
        for suf, cnt in suffix_counter.most_common(50)
    ]

    return {
        "total_passwords":   total,
        "top_patterns":      top_patterns,
        "length_distribution": length_dist,
        "rates": {
            "year_suffix":   round(year_count   / total * 100, 2),
            "digit_suffix":  round(digit_suffix / total * 100, 2),
            "symbol_suffix": round(sym_suffix   / total * 100, 2),
            "leet":          round(leet_count   / total * 100, 2),
        },
        "top_suffixes": top_suffixes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analiza patrones en el dataset")
    parser.add_argument("--input",  default="data/processed/train.txt")
    parser.add_argument("--output", default="models/patterns.json")
    args = parser.parse_args()

    print(f"[patterns] Analizando {args.input}…")
    result = analyze_patterns(args.input)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[patterns] Guardado: {args.output}")
    print(f"  Total contraseñas: {result['total_passwords']:,}")
    print(f"  Patrones únicos:   {len(result['top_patterns'])}")
    print(f"  Tasas:")
    for k, v in result["rates"].items():
        print(f"    {k}: {v}%")


if __name__ == "__main__":
    main()
