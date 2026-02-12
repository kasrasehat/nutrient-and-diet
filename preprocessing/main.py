import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is on sys.path when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.models.schemas import (  # noqa: E402
    BrandRoutingDetection,
    DemoIngredientNutrientRequest,
    DemoIngredientNutrientRequestList,
    FoodDecomposerRequest,
    FoodInput,
    FoodInputloss,
    IngredientNutrientRequest,
    IngredientNutrientRequestList,
    UnitEnum_all_units,
    WeightFieldLoose,
)
from app.agents.custom_food_decomposer import preprocess_food_decomposer
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from RAG.rag_system import OpenAITextEmbeddings, _heuristic_cook_type
from utils.llm_utils import invoke_llm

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

_BASE_UNITS = [
    "g",
    "gr",
    "gram",
    "grams",
    "kg",
    "kilogram",
    "kilograms",
    "mg",
    "ml",
    "l",
    "ltr",
    "litr",
    "litre",
    "liter",
    "litrs",
    "litres",
    "liters",
    "tbsp",
    "tsp",
    "tablespoon",
    "teaspoon",
    "cup",
    "cups",
    "oz",
    "ounce",
    "ounces",
    "lb",
    "lbs",
    "pound",
    "pounds",
    "pcs",
    "pc",
    "piece",
    "pieces",
    "pack",
    "packs",
    "packet",
    "packets",
]


def _load_extra_units() -> List[str]:
    path = PROJECT_ROOT / "app" / "models" / "unit_enum_extra_units.json"
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return [str(x) for x in data if x]
    except Exception:
        return []


def _normalize_unit_pattern(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())
    if not s:
        return ""
    return re.escape(s).replace(r"\ ", r"\s+")


_EXTRA_UNITS = _load_extra_units()
_UNITS_PATTERNS = [re.escape(u) for u in _BASE_UNITS]
_UNITS_PATTERNS += [
    p for p in (_normalize_unit_pattern(u) for u in _EXTRA_UNITS) if p
]

_UNITS_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(_UNITS_PATTERNS) + r")(?!\w)",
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

_MEASURE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:" + "|".join(_BASE_UNITS) + r")\b",
    re.IGNORECASE,
)

_SIZE_PART_RE = re.compile(
    r"(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>[a-zA-Z]+)",
    re.IGNORECASE,
)


def _extract_food_name(text: str) -> Tuple[str, str]:
    """
    Very lightweight normalization to approximate the food name from a free-form label.

    Examples:
      - "2x Chicken Burger 250g" -> "chicken burger"
      - "Coca Cola 330 ml can"   -> "coca cola can"
    """
    s = (text or "").strip().lower()
    if not s:
        return "", ""

    # Remove bracketed parts (often brand / packaging notes)
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", s)

    sizes = [m.group(0).strip() for m in _MEASURE_RE.finditer(s)]
    size = " ".join(sizes).strip()
    s = _MEASURE_RE.sub(" ", s)

    # Drop numeric quantities / separators
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " ", s)

    # Remove units
    s = _UNITS_RE.sub(" ", s)

    # Remove common size descriptors (often appear in beverages/menus)
    s = _SIZES_RE.sub(" ", s)

    # Keep letters, digits, spaces, hyphens; collapse whitespace
    s = re.sub(r"[^\w\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s, size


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
    # base = _normalize_text(text)
    tokens = _EN_TOKEN_RE.findall(text)
    candidate = " ".join(tokens).strip().lower()
    # prevent garbage outputs like "x" / "g"
    if len(candidate) < 2:
        return ""
    return candidate


def basic_clean_english(text: str) -> Tuple[str, str]:
    """
    Clean a string assuming it's English-ish already.
    Uses existing `_extract_food_name` and extra normalization.
    """
    s = _normalize_text(text)
    s, size = _extract_food_name(s)  # lowercases, removes units/numbers/punct
    # remove leftover underscores etc and collapse
    s = re.sub(r"[_@#/$\\|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s, size


def choose_processing_plan(raw: str) -> Tuple[str, str, bool]:
    """
    Returns (english_part, non_english_part, needs_llm).

    - If English exists and non-English exists, we translate the non-English part.
    - If only English exists, no translation needed.
    - If only non-English exists, translation needed.
    """
    raw_norm = _normalize_text(raw)
    english_part = extract_english_part(raw_norm)
    english_clean, _ = basic_clean_english(english_part) if english_part else ("", "")
    non_english_part = raw_norm.replace(english_clean, "").strip()

    has_non_english = bool(_HAS_NON_ASCII_LETTER_RE.search(raw_norm))
    if english_clean and has_non_english:
        return english_clean, raw_norm, True
    if english_clean:
        return english_clean, "", False
    if has_non_english:
        return "", raw_norm, True

    # No English tokens detected -> needs LLM translation.
    return "", raw_norm, True
 

def finalize_processed_name(s: str) -> Tuple[str, str]:
    """
    Final pass after either English extraction or LLM translation.
    """
    s, _ = basic_clean_english(s)
    # If still contains non-ascii (LLM failure), keep only english tokens
    if _HAS_NON_ASCII_LETTER_RE.search(s):
        s = extract_english_part(s) or s
    return s, _


def _parse_size_to_amount_unit(size: str) -> Tuple[Optional[float], Optional[str]]:
    if not size:
        return None, None
    match = _SIZE_PART_RE.search(size)
    if not match:
        return None, None

    amount = float(match.group("amount"))
    unit_raw = match.group("unit").lower()

    unit_map = {
        "g": "g",
        "gr": "g",
        "gram": "g",
        "grams": "g",
        "kg": "g",
        "kilogram": "g",
        "kilograms": "g",
        "mg": "mg",
        "ml": "ml",
        "l": "l",
        "ltr": "l",
        "litr": "l",
        "litre": "l",
        "liter": "l",
        "litrs": "l",
        "litres": "l",
        "liters": "l",
        "tbsp": "tbsp",
        "tablespoon": "tbsp",
        "tsp": "tsp",
        "teaspoon": "tsp",
        "cup": "cup",
        "cups": "cup",
        "oz": "oz",
        "ounce": "oz",
        "ounces": "oz",
        "lb": "lb",
        "lbs": "lb",
        "pound": "lb",
        "pounds": "lb",
        "pc": "piece",
        "pcs": "piece",
        "piece": "piece",
        "pieces": "piece",
        "pack": "package",
        "packs": "package",
        "packet": "packet",
        "packets": "packet",
    }

    unit = unit_map.get(unit_raw)
    if unit == "g" and unit_raw in {"kg", "kilogram", "kilograms"}:
        amount *= 1000.0
    if unit == "l" and unit_raw in {"l", "ltr", "litr", "liter", "litre", "liters", "litres", "litrs"}:
        amount *= 1000.0
        unit = "ml"

    allowed_units = {e.value for e in UnitEnum_all_units}
    if unit not in allowed_units:
        return None, None
    return amount, unit


def _normalize_serving_size(serving_size: Optional[WeightFieldLoose]) -> Optional[WeightFieldLoose]:
    if serving_size is None:
        return None
    unit_raw = str(serving_size.unit or "").strip()
    if not unit_raw:
        return serving_size
    unit_norm = unit_raw.lower()

    if unit_norm in {"l", "ltr", "litr", "lit", "liter", "litre", "liters", "litres"}:
        return WeightFieldLoose(value=float(serving_size.value) * 1000.0, unit="ml")

    if unit_norm in {"kg", "kilogram", "kilograms"}:
        return WeightFieldLoose(value=float(serving_size.value) * 1000.0, unit="g")

    return serving_size


def _detect_brand_and_item_type(name: str) -> BrandRoutingDetection:
    cleaned = (name or "").strip()
    if not cleaned:
        return BrandRoutingDetection()

    system_prompt = (
        "You are a classifier for food names. Return JSON with keys:\n"
        "- brand_hint: string or null. Detect brand if present in the name. Examples include "
        "7up, sprite, redbull, san pellegrino, fentimans, vimto, kfc, subway, tim hortons.\n"
        "- item_type: one of beverage, food, ingredient.\n"
        "Use case-insensitive matching. If unsure, set brand_hint to null. "
        "Use beverage for packaged drinks, ingredient for raw single items, otherwise food."
    )
    user_payload = {"name": cleaned}
    try:
        result_json, _ = invoke_llm(
            system_prompt=system_prompt,
            user_payload=user_payload,
            model_name="gpt-4o-mini",
            output_schema=BrandRoutingDetection,
        )
        return BrandRoutingDetection.model_validate_json(result_json)
    except Exception:
        return BrandRoutingDetection()


def _build_usda_route(brand_hint: Optional[str], item_type: Optional[str]) -> List[str]:
    if brand_hint:
        return ["branded", "sr"]
    if item_type == "ingredient":
        return ["foundation", "sr"]
    if item_type in {"food", "beverage"}:
        return ["fndds"]
    return []


def prepare_translation_input(name: str) -> Tuple[str, str, str, bool]:
    """
    Single-input helper:
    returns (translation_text, translation_lang, initial_processed, needs_llm).
    """
    english_part, non_english_part, needs_llm = choose_processing_plan(name)
    if needs_llm:
        translation_text = non_english_part
        translation_lang = detect_language(non_english_part)
        initial_processed, size = finalize_processed_name(english_part) if english_part else ("", "")
        return translation_text, translation_lang, initial_processed, True
    return "", "unknown", finalize_processed_name(english_part)[0], False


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
        "top_p": 1,
        "openai_api_key": resolved_key,
        "model_kwargs": {"response_format": {"type": "json_object"}},
    }
    if chosen_model == "gpt-5":
        _llm_kwargs["reasoning"] = {"effort": "minimal"}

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
            "- Output the product name in English, including quantities/units (e.g., 250g, 1L, 2 pcs), packaging notes, and extra symbols.\n"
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


def preprocess_single(food: FoodInput) -> DemoIngredientNutrientRequest:
    raw_names = [food.dish_name]
    name = food.dish_name
    print(f"name: {name}")
    size = ""

    print("== Single-input helper ==")

    translation_text, translation_lang, initial_processed, needs_llm = (
        prepare_translation_input(name)
    )
    translation_texts = [translation_text] if translation_text else []
    translation_indices = [0] if translation_text else []
    translation_langs = [translation_lang] if translation_text else []
    initial_processed = [initial_processed]
    print(
        f"- raw={name!r} needs_llm={needs_llm} "
        f"translation_text={translation_text!r} "
        f"translation_lang={translation_lang!r} "
        f"initial_processed={initial_processed!r}"
    )

    rag_llm_model = "gpt-4o-mini"
    translate_with_llm = True
    # Translate only when needed
    if translate_with_llm and translation_texts:
        # cfg format is used to match user's snippet style
        cfg = {"rag_llm_model": rag_llm_model} if rag_llm_model else {"rag_llm_model": "gpt-4o-mini"}
        try:
            translated_texts = translate_to_english_batch(
                translation_texts,
                source_languages=translation_langs,
                cfg=cfg,
                api_key=os.getenv("OPENAI_API_KEY"),
            )
            translated_text = translated_texts[0] if translated_texts else ""
            _, size = basic_clean_english(translated_text)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"LLM translation failed. Ensure OPENAI_API_KEY is set in .env/env vars. Error: {e}",
            )
        if translation_indices:
            initial_processed[translation_indices[0]] = finalize_processed_name(translated_text)[0]
            
    else:
        # no translation: just finalize anything still empty using best-effort extraction
        for i, val in enumerate(raw_names):
            if val:
                initial_processed[i] = finalize_processed_name(raw_names[i])[0]
                size = finalize_processed_name(raw_names[i])[1]

    print("\n== Preprocessor ==")

    amount, unit = _parse_size_to_amount_unit(size)
    print(f"- extracted size={size!r} amount={amount!r} unit={unit!r}")

    processed_name = initial_processed[0]
    cook_type = _heuristic_cook_type(processed_name)
    brand_detection = _detect_brand_and_item_type(processed_name)
    usda_route = _build_usda_route(brand_detection.brand_hint, brand_detection.item_type)
    processed = DemoIngredientNutrientRequest(
        dish_name=processed_name,
        description=food.description,
        cook_method=cook_type,
        brand_hint=brand_detection.brand_hint,
        route_usda_branded_first=usda_route,
        item_type=brand_detection.item_type,
    )
    if amount and unit:
        processed.serving_size = _normalize_serving_size(WeightFieldLoose(value=amount, unit=unit))
    else:
        processed.serving_size = _normalize_serving_size(food.serving_size)
    print(f"- raw={name!r} -> dish_name={processed.dish_name!r}")
    print(f"- detected cook_type={cook_type!r} from processed_name")
    print(
        "- detected brand_hint={!r} item_type={!r} route_usda_branded_first={!r}".format(
            brand_detection.brand_hint,
            brand_detection.item_type,
            usda_route,
        )
    )
    return processed


def preprocess_food(food: FoodInput) -> DemoIngredientNutrientRequestList:
    # Minimal schema for decomposition: dish_name + description only.
    request = FoodDecomposerRequest(
        dish_name= _normalize_text(food.dish_name),
        description= _normalize_text(food.description),
    )
    try:
        decomposed_requests, _ = preprocess_food_decomposer(request)
    except Exception:
        decomposed_requests = IngredientNutrientRequestList(
            items=[
                IngredientNutrientRequest(
                    dish_name=request.dish_name,
                    description=request.description,
                    cuisine_type=None,
                    source="USDA",
                    serving_size=food.serving_size,
                )
            ]
        )

    decomposed_items = decomposed_requests.items
    is_combo = len(decomposed_items) > 1
    if is_combo:
        def _run_item_sync(item: IngredientNutrientRequest) -> DemoIngredientNutrientRequest:
            sub_food = FoodInputloss(
                dish_name=item.dish_name,
                description=item.description,
                serving_size=item.serving_size,
            )
            return preprocess_single(sub_food)

        with ThreadPoolExecutor(max_workers=min(8, len(decomposed_items))) as executor:
            futures = [executor.submit(_run_item_sync, item) for item in decomposed_items]
            results = [f.result() for f in futures]
            print(DemoIngredientNutrientRequestList(items=results, is_combo=True))
        return DemoIngredientNutrientRequestList(items=results, is_combo=True)

    processed = preprocess_single(decomposed_items[0])
    print(processed.model_dump_json())
    return DemoIngredientNutrientRequestList(items=[processed], is_combo=False)


if __name__ == "__main__":
    preprocess_food(FoodInput(dish_name="7up 1.5Litr", description=""))

