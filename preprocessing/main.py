import json
import os
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from app.models.schemas import (
    FoodInput,
    IngredientNutrientRequest,
    IngredientNutrientRequestList,
)
from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from RAG.rag_system import OpenAITextEmbeddings

# Tokenizer for "English-ish" text extraction.
# Include:
# - words starting with a letter (e.g. "Americano", "XLarge")
# - numeric tokens, optionally followed by letters (e.g. "12", "12.5", "12oz")
# This is used by `extract_english_part()` and `detect_language()`.
_EN_TOKEN_RE = re.compile(r"(?:[A-Za-z][A-Za-z0-9']*|\d+(?:\.\d+)?(?:[A-Za-z]+)?)")
_HAS_NON_ASCII_LETTER_RE = re.compile(r"[^\x00-\x7F]")

# Script detection (fast, no models needed)
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u30FF]")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF]")

# Common mojibake markers for UTF-8 that was decoded as Latin-1/CP1252
_MOJIBAKE_HINT_RE = re.compile(r"[ÃÂÐÑØÙÝÞ]|â€™|â€œ|â€\x9d")

_UNITS_RE = re.compile(
    r"\b("
    r"g|gr|gram|grams|kg|kilogram|kilograms|mg|ml|l|liter|litre|"
    r"tbsp|tsp|tablespoon|teaspoon|cup|cups|oz|ounce|ounces|lb|lbs|pound|pounds|"
    r"pcs|pc|piece|pieces|pack|packs|packet|packets"
    r")\b",
    re.IGNORECASE,
)

_SIZES_RE = re.compile(
    r"\b("
    r"xs|s|sm|small|"
    r"m|md|medium|"
    r"l|lg|large|"
    r"xl|x\-?l|xxl|2xl|3xl|"
    r"xlarge|x\-?large|extra\s+large|"
    r"regular|reg"
    r")\b",
    re.IGNORECASE,
)


def _extract_food_name(text: str) -> str:
    """
    Very lightweight normalization to approximate the food name from a free-form label.

    Examples:
      - "2x Chicken Burger 250g" -> "chicken burger"
      - "Coca Cola 330 ml can"   -> "coca cola can"
    """
    s = (text or "").strip().lower()
    if not s:
        return ""

    # Remove bracketed parts (often brand / packaging notes)
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", s)

    # Drop numeric quantities / separators
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " ", s)

    # Remove units
    s = _UNITS_RE.sub(" ", s)

    # Remove common size descriptors (often appear in beverages/menus)
    s = _SIZES_RE.sub(" ", s)

    # Keep letters, digits, spaces, hyphens; collapse whitespace
    s = re.sub(r"[^\w\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _score_scriptiness(s: str) -> int:
    # Prefer candidates that contain “real” non-Latin scripts when present
    return (
        10 * len(_ARABIC_RE.findall(s))
        + 6 * len(_CYRILLIC_RE.findall(s))
        + 6 * len(_HAN_RE.findall(s))
        + 6 * len(_HIRAGANA_KATAKANA_RE.findall(s))
        + 6 * len(_HANGUL_RE.findall(s))
    )


def fix_mojibake(text: str) -> str:
    """
    Repair common mojibake cases like 'Ø§Ù...' (Arabic UTF-8 bytes decoded as Latin-1/CP1252).
    Safe: if it can't confidently improve, it returns the original string.
    """
    if text is None:
        return ""
    s = str(text)
    if not s:
        return s

    # If it already contains Arabic (or other scripts), don't touch it.
    if _score_scriptiness(s) > 0:
        return s

    # Only attempt repair when it looks suspicious
    if not _MOJIBAKE_HINT_RE.search(s):
        return s

    candidates: List[str] = [s]
    for src_enc in ("latin-1", "cp1252"):
        # latin-1 can always roundtrip bytes 0-255; cp1252 can fail on some controls -> ignore
        enc_errors = "strict" if src_enc == "latin-1" else "ignore"
        try:
            b = s.encode(src_enc, errors=enc_errors)
        except Exception:
            continue
        for dst_enc in ("utf-8",):
            try:
                repaired = b.decode(dst_enc, errors="strict")
                candidates.append(repaired)
            except Exception:
                continue

    # Choose the candidate that most increases presence of non-Latin scripts.
    best = s
    best_score = _score_scriptiness(s)
    for c in candidates[1:]:
        sc = _score_scriptiness(c)
        if sc > best_score:
            best, best_score = c, sc
    return best


def detect_language(text: str) -> str:
    """
    Lightweight language detector:
    - Script-based detection for Arabic/Cyrillic/CJK/Korean/Japanese
    - If Latin script: try NLTK stopword scoring if available
    Returns a short code: ar, ru, zh, ja, ko, en, es, fr, de, it, pt, or unknown.
    """
    s = fix_mojibake(text)
    if not s or not s.strip():
        return "unknown"

    if _ARABIC_RE.search(s):
        return "ar"
    if _CYRILLIC_RE.search(s):
        return "ru"
    if _HAN_RE.search(s):
        return "zh"
    if _HIRAGANA_KATAKANA_RE.search(s):
        return "ja"
    if _HANGUL_RE.search(s):
        return "ko"

    # Latin-ish: try NLTK stopwords if installed + corpus available
    tokens = [t.lower() for t in _EN_TOKEN_RE.findall(s)]
    if not tokens:
        return "unknown"

    try:
        from nltk.corpus import stopwords  # type: ignore
    except Exception:
        return "unknown"

    langs = {
        "en": "english",
        "es": "spanish",
        "fr": "french",
        "de": "german",
        "it": "italian",
        "pt": "portuguese",
    }
    best = ("unknown", 0)
    for code, name in langs.items():
        try:
            sw = set(stopwords.words(name))
        except Exception:
            continue
        score = sum(1 for t in tokens if t in sw)
        if score > best[1]:
            best = (code, score)

    # Require some signal; otherwise unknown
    return best[0] if best[1] >= 2 else "unknown"


def _normalize_text(s: str) -> str:
    s = "" if s is None else str(s)
    s = fix_mojibake(s)
    s = unicodedata.normalize("NFKC", s)
    # common separators/symbols to spaces
    s = re.sub(r"[_@#/$\\|]+", " ", s)
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_english_part(text: str) -> str:
    """
    Extract an English-only candidate from the input.
    """
    base = _normalize_text(text)
    tokens = _EN_TOKEN_RE.findall(base)
    candidate = " ".join(tokens).strip().lower()
    # prevent garbage outputs like "x" / "g"
    if len(candidate) < 2:
        return ""
    return candidate


def basic_clean_english(text: str) -> str:
    """
    Clean a string assuming it's English-ish already.
    Uses existing `_extract_food_name` and extra normalization.
    """
    s = _normalize_text(text)
    s = _extract_food_name(s)  # lowercases, removes units/numbers/punct
    # remove leftover underscores etc and collapse
    s = re.sub(r"[_@#/$\\|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def choose_processing_plan(raw: str) -> Tuple[str, bool]:
    """
    Returns (candidate, needs_llm).

    - If there's an English part, use it.
    - If it's mixed language, still prefer English-only part.
    - If there's no English part, mark for LLM translation.
    """
    raw_norm = _normalize_text(raw)
    english_part = extract_english_part(raw_norm)
    if english_part:
        # If mixed language or english already, we keep english tokens and clean further.
        return basic_clean_english(english_part), False

    # No English tokens detected -> needs LLM translation.
    return raw_norm, True


def finalize_processed_name(s: str) -> str:
    """
    Final pass after either English extraction or LLM translation.
    """
    s = basic_clean_english(s)
    # If still contains non-ascii (LLM failure), keep only english tokens
    if _HAS_NON_ASCII_LETTER_RE.search(s):
        s = extract_english_part(s) or s
        s = basic_clean_english(s)
    return s


def prepare_translation_input(name: str) -> Tuple[str, str, str, bool]:
    """
    Single-input helper:
    returns (translation_text, translation_lang, initial_processed, needs_llm).
    """
    candidate, needs_llm = choose_processing_plan(name)
    if needs_llm:
        return candidate, detect_language(candidate), "", True
    return "", "unknown", finalize_processed_name(candidate), False


def prepare_translation_inputs(names: List[str]) -> Tuple[List[str], List[int], List[str], List[str]]:
    """
    For a list of raw names:
    - returns (needs_translation_texts, indices, initial_processed, translation_langs)
    where initial_processed has same length as names (filled with best-effort candidates or "")
    and indices map translation_texts back to the input rows.
    """
    translation_texts: List[str] = []
    translation_indices: List[int] = []
    translation_langs: List[str] = []
    initial_processed: List[str] = [""] * len(names)

    for i, raw in enumerate(names):
        candidate, needs_llm = choose_processing_plan(raw)
        if needs_llm:
            translation_texts.append(candidate)
            translation_indices.append(i)
            translation_langs.append(detect_language(candidate))
        else:
            initial_processed[i] = finalize_processed_name(candidate)

    return translation_texts, translation_indices, initial_processed, translation_langs


def translate_to_english_batch(
    texts: List[str],
    *,
    source_languages: Optional[List[str]] = None,
    cfg: Optional[Dict] = None,
    api_key: Optional[str] = None,
) -> List[str]:
    """
    Translate product names to English via LLM in batches.

    Returns a list aligned to `texts`.
    """
    cfg = cfg or {}
    resolved_key = OpenAITextEmbeddings._resolve_api_key(api_key)

    # Setup LLM (mirrors user's desired snippet)
    model_name = (cfg.get("rag_llm_model") or "gpt-4o-mini")
    chosen_model = model_name or "gpt-4o-mini"
    alias_map = {
        "gpt40": "gpt-4o",
        "gpt-40": "gpt-4o",
        "gpt4o": "gpt-4o",
        "gpt4o-mini": "gpt-4o-mini",
        "gpt-4o-mini": "gpt-4o-mini",
        "gpt5-low": "gpt-5",
        "gpt5-medium": "gpt-5",
        "gpt5-high": "gpt-5",
        "gpt5-nano": "gpt-5-nano",
        "gpt-5-nano": "gpt-5-nano",
    }
    chosen_model = alias_map.get(chosen_model, chosen_model)

    _llm_kwargs = {
        "model": chosen_model,
        "temperature": 0.1,
        "openai_api_key": resolved_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model == "gpt-5":
        _llm_kwargs["reasoning"] = {"effort": "low"}

    llm = ChatOpenAI(**_llm_kwargs)

    def _system_for_lang(lang: str) -> str:
        prefix = "Language hint: unknown.\n"
        if lang and lang != "unknown":
            prefix = f"Language hint: the input is likely {lang}.\n"
            if lang == "ar":
                prefix = "Language hint: the input is likely Arabic (ar).\n"
            elif lang == "ru":
                prefix = "Language hint: the input is likely Russian/Cyrillic (ru).\n"
            elif lang == "zh":
                prefix = "Language hint: the input is likely Chinese (zh).\n"
            elif lang == "ja":
                prefix = "Language hint: the input is likely Japanese (ja).\n"
            elif lang == "ko":
                prefix = "Language hint: the input is likely Korean (ko).\n"

        return (
            "You are a product-name normalizer.\n"
            + prefix
            + "Translate the input to English ONLY.\n"
            "Return a JSON object with exactly one key: \"english\".\n"
            "Rules:\n"
            "- Output only the product name in English.\n"
            "- Remove quantities/units (e.g., 250g, 1L, 2 pcs), packaging notes, and extra symbols.\n"
            "- If the input contains both English and another language, keep only the English meaning.\n"
            "- Do not include explanations.\n"
        )

    if source_languages is None:
        source_languages = ["unknown"] * len(texts)
    elif len(source_languages) != len(texts):
        raise ValueError("source_languages must be the same length as texts (or omitted).")

    message_batches = [
        [
            SystemMessage(content=_system_for_lang(source_languages[i])),
            HumanMessage(content=f'Input: "{t}"\nReturn JSON.'),
        ]
        for i, t in enumerate(texts)
    ]

    responses = llm.batch(message_batches)

    out: List[str] = []
    for i, r in enumerate(responses):
        content = getattr(r, "content", "") or ""
        english = ""
        try:
            obj = json.loads(content) if isinstance(content, str) else {}
            english = str(obj.get("english", "")).strip()
        except Exception:
            english = ""
        out.append(english if english else texts[i])
    return out


def _run_demo(food: FoodInput) -> IngredientNutrientRequestList:
    raw_names = [food.dish_name]
    name = food.dish_name

    print("== Single-input helper ==")

    translation_text, translation_lang, initial_processed, needs_llm = (
        prepare_translation_input(name)
    )
    print(
        f"- raw={name!r} needs_llm={needs_llm} "
        f"translation_text={translation_text!r} "
        f"translation_lang={translation_lang!r} "
        f"initial_processed={initial_processed!r}"
    )

    print("\n== Preprocessor ==")

    processed_name = finalize_processed_name(name)
    processed = IngredientNutrientRequest(
        dish_name=processed_name,
        description=food.description,
    )
    print(f"- raw={name!r} -> dish_name={processed.dish_name!r}")

    print("\n== Batch helper ==")
    translation_texts, translation_indices, initial_processed, translation_langs = (
        prepare_translation_inputs(raw_names)
    )
    rag_llm_model = "gpt-4o-mini"
    translate_with_llm = True
    # Translate only when needed
    if translate_with_llm and translation_texts:
        # cfg format is used to match user's snippet style
        cfg = {"rag_llm_model": rag_llm_model} if rag_llm_model else {"rag_llm_model": "gpt-4o-mini"}
        try:
            translated = translate_to_english_batch(
                translation_texts,
                source_languages=translation_langs,
                cfg=cfg,
                api_key=os.getenv("OPENAI_API_KEY"),
            )
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"LLM translation failed. Ensure OPENAI_API_KEY is set in .env/env vars. Error: {e}",
            )
        for idx, translated_text in zip(translation_indices, translated):
            initial_processed[idx] = finalize_processed_name(translated_text)
    else:
        # no translation: just finalize anything still empty using best-effort extraction
        for i, val in enumerate(initial_processed):
            if not val:
                initial_processed[i] = finalize_processed_name(raw_names[i])
    print("translation_texts:", translation_texts)
    print("translation_indices:", translation_indices)
    print("translation_langs:", translation_langs)
    print("initial_processed:", initial_processed)

    return IngredientNutrientRequestList(items=[processed])


if __name__ == "__main__":
    _run_demo(FoodInput(dish_name="Chicken Tikka Masala 250g", description=None))

