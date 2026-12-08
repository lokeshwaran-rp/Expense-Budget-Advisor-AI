"""Personal Expense Budget Advisor (AI-07) — Streamlit Application.

Workflow:
    CSV Upload -> Data Validation -> Groq Categorisation ->
    Pandas Financial Calculations -> Groq Budget Advice ->
    Visual Dashboard -> Categorised CSV Download
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

APP_TITLE = "Personal Expense Budget Advisor"
APP_SUBTITLE = "AI-07 · Smart Monthly Expense Categorisation, Budget Tracking & Saving Insights"
GROQ_MODEL = "openai/gpt-oss-20b"

ALLOWED_CATEGORIES: tuple[str, ...] = (
    "Food",
    "Travel",
    "Bills",
    "Shopping",
    "Health",
    "Other",
)
REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "description",
    "amount",
    "payment_mode",
    "category",
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "monthly_expenses.csv"

PLACEHOLDER_KEYS = {
    "",
    "YOUR_GROQ_API_KEY_HERE",
    "YOUR_NEW_GROQ_API_KEY",
    "YOUR_API_KEY_HERE",
    "your_groq_api_key_here",
}

CATEGORY_COLORS: dict[str, str] = {
    "Food": "#8B5CF6",
    "Travel": "#3B82F6",
    "Bills": "#06B6D4",
    "Shopping": "#EC4899",
    "Health": "#10B981",
    "Other": "#94A3B8",
    "Uncategorised": "#475569",
}

PAYMENT_COLORS: dict[str, str] = {
    "UPI": "#8B5CF6",
    "Card": "#3B82F6",
    "Cash": "#10B981",
    "Unknown": "#64748B",
}

# ---------------------------------------------------------------------------
# Prompt Templates (kept in sync with prompts/prompts.md)
# ---------------------------------------------------------------------------

CATEGORISATION_SYSTEM_PROMPT = """You are an accurate personal expense categorisation assistant for Indian retail transactions.
Classify each transaction description into EXACTLY ONE of these six allowed categories:
- Food (restaurants, Swiggy, Zomato, cafes, groceries, supermarkets, fruits, vegetables, snacks, dairy)
- Travel (petrol, diesel, fuel, Uber, Ola, Rapido, metro, bus, train, flights, cab, parking, tolls)
- Bills (electricity, mobile recharge, postpaid bill, broadband/Wi-Fi, LPG gas, water bill, DTH, rent)
- Shopping (Amazon, Flipkart, Myntra, clothing, electronics, accessories, footwear, household goods, stationery)
- Health (pharmacy, Apollo, MedPlus, 1mg, medicines, clinic, doctor, diagnostics, lab tests, gym)
- Other (college/exam fees, movie tickets, salon, laundry, books, donations, miscellaneous services)

Rules:
1. Return ONLY valid JSON with no markdown, no explanation, and no extra text.
2. Required JSON schema:
   {"categorisations": [{"id": <integer_id>, "category": "<allowed_category>"}]}
3. Every returned "id" must match an input "id".
4. Every returned "category" must be spelled identically to one of: Food, Travel, Bills, Shopping, Health, Other.
5. Disambiguation rule: If a merchant could fit two categories (e.g., "Amazon Fresh grocery", "Apollo Pharmacy protein bar", "Metro card recharge"), prioritise the specific item/service intent over the platform/brand name (grocery -> Food, metro travel -> Travel, pharmacy -> Health)."""

CATEGORISATION_USER_TEMPLATE = """Categorise each of the following expense descriptions.
Return strict JSON following the required schema.

Transactions:
{transactions_json}"""

SAVINGS_SYSTEM_PROMPT = """You are a practical personal budgeting advisor for Indian students and young professionals.
You will be given verified financial totals already calculated by Python/Pandas.

Rules:
1. NEVER calculate, alter, or invent any financial totals, percentages, averages, or guaranteed rupee savings.
2. Rely strictly on the category names, totals, and budget observations provided.
3. Identify EXACTLY THREE realistic saving opportunities tailored to the highest or most discretionary spending categories.
4. Return ONLY valid JSON matching this exact schema:
{
  "opportunities": [
    {
      "category": "<category_name>",
      "why_it_deserves_attention": "<concise observation grounded in the provided numbers>",
      "practical_action": "<concrete step the user can take this month>",
      "suggested_saving_strategy": "<sustainable habit or budgeting strategy>"
    }
  ]
}
5. Do not promise guaranteed savings or give regulated investment/tax advice.
6. In Category Breakdown, "share_percent" is each category's share of total gross spending (NOT percentage of monthly budget); always describe it accurately as "% of total spending"."""

SAVINGS_USER_TEMPLATE = """Analyse these Python-calculated monthly spending metrics and return exactly 3 practical saving opportunities in strict JSON.

Budget & Spending Overview:
{overview_json}

Category Breakdown:
{categories_json}

Spending Observations:
{observations_json}"""

SUMMARY_SYSTEM_PROMPT = """You are a friendly, encouraging personal budget coach.
Write a clear, easy-to-understand summary of the user's monthly spending using ONLY the verified numbers provided.

Rules:
1. Maximum length: 120 words (aim for 80 to 110 words).
2. Cover:
   - Overall spending situation (including refunds if any).
   - The major spending category.
   - Whether the user is within budget, exactly on budget, or over budget.
   - One or two practical, realistic suggestions.
3. NEVER recalculate, round inconsistently, or invent numbers not present in the input.
4. Keep the tone warm, simple, and free of financial jargon. Output plain prose (no JSON, no markdown headings)."""

SUMMARY_USER_TEMPLATE = """Write a friendly budget summary (under 120 words) from these verified figures:
{summary_input_json}"""


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    """Result returned by CSV loading and validation."""

    df: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


# ---------------------------------------------------------------------------
# Security & Groq Client Helpers
# ---------------------------------------------------------------------------


def _clean_key_value(raw_val: Any) -> str:
    """Normalize a secret string by trimming whitespace and accidental outer quotes."""
    if not isinstance(raw_val, str):
        return ""
    cleaned = raw_val.strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _is_valid_key(key: str | None) -> bool:
    """Return True if key is non-empty and not a known placeholder."""
    if not key:
        return False
    cleaned = _clean_key_value(key)
    if cleaned in PLACEHOLDER_KEYS:
        return False
    if cleaned.upper().startswith("YOUR_"):
        return False
    return len(cleaned) >= 10


def _lookup_secret_case_insensitive(mapping: Any, target_key: str = "GROQ_API_KEY") -> tuple[str | None, list[str]]:
    """Search a mapping (and 1-level nested sections) for target_key without exposing values."""
    available_keys: list[str] = []
    if mapping is None:
        return None, available_keys

    try:
        keys = list(mapping.keys())
    except Exception:
        return None, available_keys

    for k in keys:
        key_str = str(k)
        available_keys.append(key_str)
        if key_str.strip().upper() == target_key:
            val = mapping[k]
            if isinstance(val, str):
                return _clean_key_value(val), available_keys

    # Check 1-level nested TOML sections (e.g., [secrets] or [groq])
    for k in keys:
        try:
            sub = mapping[k]
            if hasattr(sub, "keys"):
                for sub_k in list(sub.keys()):
                    sub_key_str = str(sub_k)
                    available_keys.append(f"{k}.{sub_key_str}")
                    if sub_key_str.strip().upper() == target_key:
                        val = sub[sub_k]
                        if isinstance(val, str):
                            return _clean_key_value(val), available_keys
        except Exception:
            continue

    return None, available_keys


def inspect_groq_api_key() -> dict[str, Any]:
    """Inspect st.secrets and environment variables for GROQ_API_KEY safely.

    Never returns or logs the secret value in diagnostics.
    """
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

    secrets_error: str | None = None
    found_placeholder = False
    secret_keys_seen: list[str] = []

    # 1. Inspect Streamlit secrets (supports direct, case-insensitive, or nested section)
    try:
        if hasattr(st, "secrets"):
            direct_val = st.secrets.get("GROQ_API_KEY")
            cleaned_direct = _clean_key_value(direct_val)
            if cleaned_direct:
                if _is_valid_key(cleaned_direct):
                    return {
                        "state": "detected",
                        "api_key": cleaned_direct,
                        "source": "Streamlit Secrets",
                        "diagnostic": "GROQ_API_KEY detected in Streamlit Secrets.",
                    }
                found_placeholder = True

            nested_val, secret_keys_seen = _lookup_secret_case_insensitive(st.secrets, "GROQ_API_KEY")
            if nested_val:
                if _is_valid_key(nested_val):
                    return {
                        "state": "detected",
                        "api_key": nested_val,
                        "source": "Streamlit Secrets",
                        "diagnostic": "GROQ_API_KEY detected in Streamlit Secrets.",
                    }
                found_placeholder = True
    except Exception as exc:
        err_name = type(exc).__name__
        if "SecretNotFound" not in err_name:
            secrets_error = f"Could not parse Streamlit secrets ({err_name}). Check TOML syntax."

    # 2. Fallback to environment variable
    env_val = _clean_key_value(os.getenv("GROQ_API_KEY", ""))
    if not env_val:
        for env_k, env_v in os.environ.items():
            if env_k.strip().upper() == "GROQ_API_KEY":
                env_val = _clean_key_value(env_v)
                break

    if env_val:
        if _is_valid_key(env_val):
            return {
                "state": "detected",
                "api_key": env_val,
                "source": "Environment Variable",
                "diagnostic": "GROQ_API_KEY detected in environment variables.",
            }
        found_placeholder = True

    if found_placeholder:
        return {
            "state": "placeholder",
            "api_key": None,
            "source": "Not Configured",
            "diagnostic": (
                "A placeholder value is configured instead of a real Groq API key. "
                "Replace it with your actual key in Streamlit Cloud App Settings → Secrets and save."
            ),
        }

    if secrets_error:
        return {
            "state": "secrets_error",
            "api_key": None,
            "source": "Not Configured",
            "diagnostic": secrets_error,
        }

    key_hint = (
        f" Detected secret key name(s): {', '.join(secret_keys_seen)}."
        if secret_keys_seen
        else ""
    )
    return {
        "state": "missing",
        "api_key": None,
        "source": "Not Configured",
        "diagnostic": (
            "GROQ_API_KEY was not found in Streamlit Secrets or environment variables."
            f"{key_hint}"
        ),
    }


def get_groq_api_key() -> tuple[str | None, str]:
    """Read GROQ_API_KEY securely from st.secrets first, then environment variables.

    Returns:
        Tuple of (api_key_or_none, source_description).
    """
    info = inspect_groq_api_key()
    return info["api_key"], info["source"]


def create_groq_client(api_key: str) -> Groq:
    """Create a Groq SDK client instance."""
    return Groq(api_key=api_key)


def verify_groq_connection(client: Any, model: str = GROQ_MODEL) -> dict[str, str]:
    """Run a minimal Groq connectivity test against the configured model.

    Distinguishes: API Connected, Invalid API Key, API Rate Limit, Network/Connection Error.
    """
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=5,
            messages=[{"role": "user", "content": "Reply with OK"}],
        )
        choices = getattr(response, "choices", None)
        if choices and len(choices) > 0:
            return {
                "state": "API Connected",
                "message": f"Verified live connection to Groq model `{model}`.",
            }
        return {
            "state": "Network/Connection Error",
            "message": "Groq API returned an unexpected empty response during connection check.",
        }
    except Exception as exc:
        msg = str(exc)
        lower = msg.lower()
        if (
            "401" in msg
            or "invalid api key" in lower
            or "invalid_api_key" in lower
            or "authentication" in lower
            or "unauthorized" in lower
        ):
            return {
                "state": "Invalid API Key",
                "message": (
                    "Groq rejected the configured key (401 Authentication Error). "
                    "Please generate a valid API key at console.groq.com and update your Secrets."
                ),
            }
        if "429" in msg or "rate limit" in lower or "rate_limit" in lower:
            return {
                "state": "API Rate Limit",
                "message": (
                    "API key detected, but Groq rate limit (429) was reached during the check. "
                    "Wait a few seconds and retry."
                ),
            }
        return {
            "state": "Network/Connection Error",
            "message": "Could not connect to Groq API due to a network or service timeout. Please retry.",
        }


def get_groq_status_summary(force_refresh: bool = False) -> dict[str, Any]:
    """Determine full Groq configuration & live connectivity state without exposing secrets."""
    info = inspect_groq_api_key()
    api_key = info["api_key"]
    if not api_key:
        return {
            "state": "API Key Missing",
            "key_state": info["state"],
            "api_key": None,
            "source": info["source"],
            "diagnostic": info["diagnostic"],
            "is_ready": False,
        }

    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    cached = st.session_state.get("groq_conn_cache")
    if (
        not force_refresh
        and isinstance(cached, dict)
        and cached.get("digest") == key_digest
    ):
        conn_state = cached["state"]
        conn_msg = cached["message"]
    else:
        conn_res = verify_groq_connection(create_groq_client(api_key), model=GROQ_MODEL)
        conn_state = conn_res["state"]
        conn_msg = conn_res["message"]
        st.session_state["groq_conn_cache"] = {
            "digest": key_digest,
            "state": conn_state,
            "message": conn_msg,
        }

    return {
        "state": conn_state,
        "key_state": "API Key Detected",
        "api_key": api_key,
        "source": info["source"],
        "diagnostic": conn_msg,
        "is_ready": conn_state in ("API Connected", "API Key Detected", "API Rate Limit"),
    }


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response received from Groq API.")

    text = raw_text.strip()
    # Strip markdown ```json ... ``` fences if the model included them
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Attempt to locate outermost JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
        else:
            raise ValueError("Groq response did not contain valid JSON.")

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from Groq response.")
    return parsed


# ---------------------------------------------------------------------------
# CSV Upload & Validation
# ---------------------------------------------------------------------------


def _normalize_category(value: Any) -> tuple[str, bool]:
    """Normalize a category string against ALLOWED_CATEGORIES.

    Returns:
        (normalized_category, was_invalid_non_blank)
    """
    if pd.isna(value):
        return "", False
    text = str(value).strip()
    if not text:
        return "", False

    lookup = {cat.lower(): cat for cat in ALLOWED_CATEGORIES}
    if text.lower() in lookup:
        return lookup[text.lower()], False
    return "", True


def validate_and_load_csv(source: Any) -> ValidationResult:
    """Load and validate an expense CSV file without silently dropping transactions.

    Args:
        source: File path, file-like object, or Streamlit UploadedFile.

    Returns:
        ValidationResult containing validated DataFrame, warnings, or error message.
    """
    warnings: list[str] = []

    if source is None:
        return ValidationResult(error="No CSV file provided.")

    # Check empty uploaded file or empty disk file
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            return ValidationResult(error=f"Sample CSV file not found at: {path}")
        if path.stat().st_size == 0:
            return ValidationResult(error="The CSV file is empty (0 bytes).")
    else:
        # Reset pointer for file-like objects / Streamlit UploadedFile
        if hasattr(source, "seek"):
            source.seek(0)
        if hasattr(source, "size") and source.size == 0:
            return ValidationResult(error="The uploaded CSV file is empty (0 bytes).")

    try:
        raw_df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return ValidationResult(error="The CSV file is empty and contains no headers or rows.")
    except UnicodeDecodeError:
        return ValidationResult(error="Unable to read file. Please upload a UTF-8 encoded CSV file.")
    except Exception as exc:
        return ValidationResult(error=f"Invalid CSV file format: {exc}")

    if raw_df.empty and len(raw_df.columns) == 0:
        return ValidationResult(error="The CSV file contains no data.")

    # Normalize column headers while detecting duplicates
    normalized_cols = [str(col).strip().lower() for col in raw_df.columns]
    if len(set(normalized_cols)) != len(normalized_cols):
        return ValidationResult(error="Duplicate column names detected after trimming whitespace.")
    raw_df.columns = normalized_cols

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        return ValidationResult(
            error=(
                f"Missing required column(s): {', '.join(missing_cols)}. "
                f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
            )
        )

    if len(raw_df) == 0:
        return ValidationResult(
            error="The CSV file has valid headers but contains 0 transaction rows."
        )

    df = raw_df.copy()

    # Validate dates (row numbers shown as 1-indexed data rows for clarity)
    date_strings = df["date"].astype(str).str.strip()
    parsed_dates = pd.to_datetime(date_strings, format="%Y-%m-%d", errors="coerce")
    # Fallback parse for common slash/day-first formats if strict YYYY-MM-DD missed any
    fallback_mask = parsed_dates.isna() & (date_strings != "")
    if fallback_mask.any():
        parsed_dates.loc[fallback_mask] = pd.to_datetime(
            date_strings.loc[fallback_mask], errors="coerce"
        )

    invalid_date_rows = [int(i) + 1 for i in df.index[parsed_dates.isna()]]
    if invalid_date_rows:
        sample_rows = ", ".join(map(str, invalid_date_rows[:8]))
        suffix = "..." if len(invalid_date_rows) > 8 else ""
        return ValidationResult(
            error=(
                f"Invalid or missing date(s) in row(s): {sample_rows}{suffix}. "
                "Please ensure all rows have valid dates (recommended format: YYYY-MM-DD)."
            )
        )
    df["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # Validate numeric amounts
    cleaned_amounts = (
        df["amount"]
        .astype(str)
        .str.strip()
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    numeric_amounts = pd.to_numeric(cleaned_amounts, errors="coerce")
    invalid_amount_mask = numeric_amounts.isna() | numeric_amounts.isin([float("inf"), float("-inf")])
    invalid_amount_rows = [int(i) + 1 for i in df.index[invalid_amount_mask]]
    if invalid_amount_rows:
        sample_rows = ", ".join(map(str, invalid_amount_rows[:8]))
        suffix = "..." if len(invalid_amount_rows) > 8 else ""
        return ValidationResult(
            error=(
                f"Invalid or non-numeric amount(s) in row(s): {sample_rows}{suffix}. "
                "Amounts must be valid numbers (negative values are accepted as refunds)."
            )
        )
    df["amount"] = numeric_amounts.astype(float).round(2)

    # Handle missing descriptions without discarding rows
    df["description"] = df["description"].astype(str).str.strip()
    missing_desc_mask = df["description"] == ""
    if missing_desc_mask.any():
        count = int(missing_desc_mask.sum())
        df.loc[missing_desc_mask, "description"] = "Missing description"
        warnings.append(
            f"{count} transaction(s) had a blank description and were kept as 'Missing description'."
        )

    # Handle missing payment modes without discarding rows
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip()
    missing_mode_mask = df["payment_mode"] == ""
    if missing_mode_mask.any():
        count = int(missing_mode_mask.sum())
        df.loc[missing_mode_mask, "payment_mode"] = "Unknown"
        warnings.append(
            f"{count} transaction(s) had a blank payment_mode and were kept as 'Unknown'."
        )

    # Normalize & validate categories without discarding rows
    normalized_cats: list[str] = []
    invalid_cat_rows: list[int] = []
    for idx, val in enumerate(df["category"]):
        norm_cat, was_invalid = _normalize_category(val)
        normalized_cats.append(norm_cat)
        if was_invalid:
            invalid_cat_rows.append(idx + 1)

    df["category"] = normalized_cats
    if invalid_cat_rows:
        sample_rows = ", ".join(map(str, invalid_cat_rows[:8]))
        suffix = "..." if len(invalid_cat_rows) > 8 else ""
        warnings.append(
            f"Non-standard category cleared to blank for AI/manual review in row(s): {sample_rows}{suffix}."
        )

    # Order required columns cleanly first, keeping any extra columns intact
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    df = df[list(REQUIRED_COLUMNS) + extra_cols].reset_index(drop=True)

    return ValidationResult(df=df, warnings=warnings, error=None)


# ---------------------------------------------------------------------------
# Pandas Financial Calculations (NO AI INVOLVEMENT)
# ---------------------------------------------------------------------------


def calculate_financial_metrics(df: pd.DataFrame, monthly_budget: float) -> dict[str, Any]:
    """Calculate all financial totals, averages, breakdowns, and budget status using Pandas.

    Negative amounts are treated strictly as refunds and separated transparently
    from positive spending so refunds are never counted as additional spending.
    """
    working = df.copy()
    working["category_label"] = (
        working["category"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", "Uncategorised")
    )

    expense_df = working[working["amount"] > 0].copy()
    refund_df = working[working["amount"] < 0].copy()

    gross_spending = float(expense_df["amount"].sum()) if not expense_df.empty else 0.0
    total_refunds = float(refund_df["amount"].abs().sum()) if not refund_df.empty else 0.0
    net_spending = round(gross_spending - total_refunds, 2)
    gross_spending = round(gross_spending, 2)
    total_refunds = round(total_refunds, 2)

    budget_val = round(float(monthly_budget), 2)
    diff = round(budget_val - net_spending, 2)

    if abs(diff) < 1e-6:
        budget_status = "exact"
        remaining_budget = 0.0
        overspending_amount = 0.0
    elif diff > 0:
        budget_status = "within"
        remaining_budget = diff
        overspending_amount = 0.0
    else:
        budget_status = "over"
        remaining_budget = 0.0
        overspending_amount = round(abs(diff), 2)

    if budget_val > 0:
        utilisation_pct = round((net_spending / budget_val) * 100.0, 2)
    else:
        utilisation_pct = 100.0 if net_spending > 0 else 0.0

    transaction_count = int(len(working))
    expense_count = int(len(expense_df))
    refund_count = int(len(refund_df))
    avg_transaction_amount = (
        round(float(expense_df["amount"].mean()), 2) if expense_count > 0 else 0.0
    )

    # Category-wise breakdown using Pandas
    cat_expenses = (
        expense_df.groupby("category_label", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "Gross Spending (INR)"})
    )
    cat_refunds = (
        refund_df.assign(abs_refund=refund_df["amount"].abs())
        .groupby("category_label", as_index=False)["abs_refund"]
        .sum()
        .rename(columns={"abs_refund": "Refunds (INR)"})
    )
    cat_counts = (
        working.groupby("category_label", as_index=False)["amount"]
        .count()
        .rename(columns={"amount": "Transactions"})
    )

    category_breakdown = cat_counts.merge(cat_expenses, on="category_label", how="left").merge(
        cat_refunds, on="category_label", how="left"
    )
    category_breakdown["Gross Spending (INR)"] = (
        category_breakdown["Gross Spending (INR)"].fillna(0.0).round(2)
    )
    category_breakdown["Refunds (INR)"] = category_breakdown["Refunds (INR)"].fillna(0.0).round(2)
    category_breakdown["Net Spending (INR)"] = (
        category_breakdown["Gross Spending (INR)"] - category_breakdown["Refunds (INR)"]
    ).round(2)
    category_breakdown["Share (%)"] = (
        (category_breakdown["Gross Spending (INR)"] / gross_spending * 100.0).round(2)
        if gross_spending > 0
        else 0.0
    )
    category_breakdown = (
        category_breakdown.rename(columns={"category_label": "Category"})
        .sort_values(by="Gross Spending (INR)", ascending=False)
        .reset_index(drop=True)
    )

    # Highest spending category (based on positive expenses)
    positive_cats = category_breakdown[category_breakdown["Gross Spending (INR)"] > 0]
    if not positive_cats.empty:
        top_row = positive_cats.iloc[0]
        highest_category = str(top_row["Category"])
        highest_category_amount = float(top_row["Gross Spending (INR)"])
    else:
        highest_category = "N/A"
        highest_category_amount = 0.0

    # Payment-mode breakdown (positive expenses)
    if not expense_df.empty:
        payment_mode_breakdown = (
            expense_df.groupby("payment_mode", as_index=False)
            .agg(
                **{
                    "Spending (INR)": ("amount", "sum"),
                    "Transactions": ("amount", "count"),
                }
            )
            .sort_values(by="Spending (INR)", ascending=False)
            .reset_index(drop=True)
        )
        payment_mode_breakdown["Spending (INR)"] = payment_mode_breakdown["Spending (INR)"].round(2)
        payment_mode_breakdown["Share (%)"] = (
            (payment_mode_breakdown["Spending (INR)"] / gross_spending * 100.0).round(2)
            if gross_spending > 0
            else 0.0
        )
        payment_mode_breakdown = payment_mode_breakdown.rename(
            columns={"payment_mode": "Payment Mode"}
        )
    else:
        payment_mode_breakdown = pd.DataFrame(
            columns=["Payment Mode", "Spending (INR)", "Transactions", "Share (%)"]
        )

    blank_category_count = int((df["category"].fillna("").astype(str).str.strip() == "").sum())

    return {
        "gross_spending": gross_spending,
        "total_refunds": total_refunds,
        "net_spending": net_spending,
        "monthly_budget": budget_val,
        "remaining_budget": remaining_budget,
        "overspending_amount": overspending_amount,
        "budget_status": budget_status,
        "utilisation_pct": utilisation_pct,
        "transaction_count": transaction_count,
        "expense_count": expense_count,
        "refund_count": refund_count,
        "avg_transaction_amount": avg_transaction_amount,
        "highest_category": highest_category,
        "highest_category_amount": highest_category_amount,
        "category_breakdown": category_breakdown,
        "payment_mode_breakdown": payment_mode_breakdown,
        "refund_records": refund_df[["date", "description", "amount", "payment_mode", "category"]],
        "blank_category_count": blank_category_count,
    }


# ---------------------------------------------------------------------------
# Groq AI Features
# ---------------------------------------------------------------------------


def _friendly_groq_error(exc: Exception) -> str:
    """Convert raw Groq SDK or network exceptions into beginner-friendly messages."""
    msg = str(exc)
    lower = msg.lower()
    if "401" in msg or "invalid api key" in lower or "authentication" in lower:
        return (
            "Groq API authentication failed. Please check that your GROQ_API_KEY in "
            ".streamlit/secrets.toml or .env is valid and active."
        )
    if "429" in msg or "rate limit" in lower:
        return "Groq API rate limit reached. Please wait a few seconds and try again."
    if "timeout" in lower or "connection" in lower or "network" in lower:
        return "Could not reach Groq API due to a network or timeout issue. Please retry."
    return f"Groq API request failed: {msg}"


def categorise_blank_expenses(
    df: pd.DataFrame,
    client: Any,
    model: str = GROQ_MODEL,
    batch_size: int = 30,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Use Groq to categorise only rows with blank categories.

    Sends ONLY transaction IDs and descriptions (never dates, amounts, or full CSV).
    Preserves all existing valid categories and validates every AI output.
    """
    updated = df.copy()
    blank_mask = updated["category"].fillna("").astype(str).str.strip() == ""
    blank_indices = [int(i) for i in updated.index[blank_mask]]

    if not blank_indices:
        return updated, {
            "status": "skipped",
            "categorised_count": 0,
            "remaining_blank": 0,
            "message": "All transactions already have valid categories.",
        }

    allowed_lookup = {c.lower(): c for c in ALLOWED_CATEGORIES}
    categorised_count = 0
    errors: list[str] = []

    for start in range(0, len(blank_indices), batch_size):
        batch_ids = blank_indices[start : start + batch_size]
        batch_id_set = set(batch_ids)
        payload = [
            {"id": idx, "description": str(updated.at[idx, "description"])}
            for idx in batch_ids
        ]

        user_prompt = CATEGORISATION_USER_TEMPLATE.format(
            transactions_json=json.dumps(payload, ensure_ascii=False, indent=2)
        )

        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": CATEGORISATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_content = response.choices[0].message.content or ""
            parsed = _extract_json_payload(raw_content)
        except Exception as exc:
            errors.append(_friendly_groq_error(exc))
            continue

        items = parsed.get("categorisations")
        if not isinstance(items, list):
            errors.append("AI response did not include a valid 'categorisations' list.")
            continue

        seen_ids: set[int] = set()
        batch_applied = 0
        invalid_entries = 0

        for item in items:
            if not isinstance(item, dict):
                invalid_entries += 1
                continue

            raw_id = item.get("id")
            raw_cat = item.get("category")

            # Validate transaction identifier
            try:
                tx_id = int(raw_id)
            except (TypeError, ValueError):
                invalid_entries += 1
                continue

            if isinstance(raw_id, bool) or tx_id not in batch_id_set or tx_id in seen_ids:
                invalid_entries += 1
                continue

            # Validate category against the 6 allowed categories
            if not isinstance(raw_cat, str):
                invalid_entries += 1
                continue
            canonical_cat = allowed_lookup.get(raw_cat.strip().lower())
            if not canonical_cat:
                invalid_entries += 1
                continue

            # Double-check existing valid category is never overwritten
            existing_val = str(updated.at[tx_id, "category"]).strip()
            if existing_val in ALLOWED_CATEGORIES:
                continue

            updated.at[tx_id, "category"] = canonical_cat
            seen_ids.add(tx_id)
            categorised_count += 1
            batch_applied += 1

        if batch_applied == 0 and invalid_entries > 0:
            errors.append(
                "AI returned malformed IDs or unrecognised categories; rejected invalid output."
            )
        elif len(seen_ids) < len(batch_ids):
            missed = len(batch_ids) - len(seen_ids)
            errors.append(
                f"{missed} transaction(s) in a batch were not returned with valid categories; "
                "you can retry or assign them manually below."
            )

    remaining_blank = int((updated["category"].fillna("").astype(str).str.strip() == "").sum())
    if errors and categorised_count == 0:
        status = "error"
        message = " ".join(errors)
    elif errors:
        status = "partial"
        message = (
            f"Categorised {categorised_count} transaction(s). Note: {' '.join(errors)}"
        )
    else:
        status = "success"
        message = f"Successfully categorised {categorised_count} blank transaction(s) using Groq AI."

    return updated, {
        "status": status,
        "categorised_count": categorised_count,
        "remaining_blank": remaining_blank,
        "message": message,
    }


def generate_saving_opportunities(
    metrics: dict[str, Any],
    client: Any,
    model: str = GROQ_MODEL,
) -> dict[str, Any]:
    """Ask Groq for exactly three practical saving opportunities using Pandas totals."""
    cat_df: pd.DataFrame = metrics["category_breakdown"]
    active_cats = cat_df[
        (cat_df["Gross Spending (INR)"] > 0) & (cat_df["Category"] != "Uncategorised")
    ]

    if metrics["expense_count"] < 3 or len(active_cats) < 3 or metrics["gross_spending"] <= 0:
        return {
            "status": "insufficient_data",
            "opportunities": [],
            "message": (
                "Insufficient categorised spending data to identify three distinct saving "
                "opportunities reliably (need at least 3 positive expense transactions across "
                "at least 3 categories). Please categorise your expenses or upload a fuller month."
            ),
        }

    overview_payload = {
        "currency": "INR",
        "monthly_budget": metrics["monthly_budget"],
        "gross_spending": metrics["gross_spending"],
        "total_refunds": metrics["total_refunds"],
        "net_spending": metrics["net_spending"],
        "remaining_budget": metrics["remaining_budget"],
        "overspending_amount": metrics["overspending_amount"],
        "budget_utilisation_percent": metrics["utilisation_pct"],
        "budget_status": metrics["budget_status"],
    }

    categories_payload = [
        {
            "category": str(row["Category"]),
            "gross_spending_inr": float(row["Gross Spending (INR)"]),
            "refunds_inr": float(row["Refunds (INR)"]),
            "net_spending_inr": float(row["Net Spending (INR)"]),
            "share_percent": float(row["Share (%)"]),
            "transaction_count": int(row["Transactions"]),
        }
        for _, row in active_cats.iterrows()
    ]

    pm_df: pd.DataFrame = metrics["payment_mode_breakdown"]
    observations_payload = {
        "highest_spending_category": metrics["highest_category"],
        "highest_category_amount_inr": metrics["highest_category_amount"],
        "average_expense_transaction_inr": metrics["avg_transaction_amount"],
        "expense_transaction_count": metrics["expense_count"],
        "refund_transaction_count": metrics["refund_count"],
        "payment_modes": pm_df.to_dict(orient="records"),
    }

    user_prompt = SAVINGS_USER_TEMPLATE.format(
        overview_json=json.dumps(overview_payload, indent=2),
        categories_json=json.dumps(categories_payload, indent=2),
        observations_json=json.dumps(observations_payload, indent=2),
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SAVINGS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw_content = response.choices[0].message.content or ""
        parsed = _extract_json_payload(raw_content)
    except Exception as exc:
        return {
            "status": "error",
            "opportunities": [],
            "message": _friendly_groq_error(exc),
        }

    raw_opps = parsed.get("opportunities")
    if not isinstance(raw_opps, list) or len(raw_opps) != 3:
        return {
            "status": "error",
            "opportunities": [],
            "message": "AI response did not return exactly 3 structured saving opportunities.",
        }

    required_fields = (
        "category",
        "why_it_deserves_attention",
        "practical_action",
        "suggested_saving_strategy",
    )
    cleaned_opps: list[dict[str, str]] = []
    for opp in raw_opps:
        if not isinstance(opp, dict):
            return {
                "status": "error",
                "opportunities": [],
                "message": "AI returned an invalid opportunity item format.",
            }
        cleaned_item: dict[str, str] = {}
        for field_name in required_fields:
            val = opp.get(field_name)
            if not isinstance(val, str) or not val.strip():
                return {
                    "status": "error",
                    "opportunities": [],
                    "message": f"AI opportunity was missing required field: {field_name}.",
                }
            cleaned_item[field_name] = val.strip()
        cleaned_opps.append(cleaned_item)

    return {
        "status": "success",
        "opportunities": cleaned_opps,
        "message": "Generated 3 saving opportunities from Pandas-calculated totals.",
    }


def _trim_to_max_words(text: str, max_words: int = 120) -> str:
    """Ensure text stays within max_words without cutting mid-sentence if possible."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    clipped = " ".join(words[:max_words])
    last_stop = max(clipped.rfind("."), clipped.rfind("!"), clipped.rfind("?"))
    if last_stop > len(clipped) * 0.5:
        return clipped[: last_stop + 1].strip()
    return clipped.rstrip(",;:") + "..."


def generate_budget_summary(
    metrics: dict[str, Any],
    client: Any,
    model: str = GROQ_MODEL,
) -> dict[str, Any]:
    """Generate a friendly budget summary (<= 120 words) from Pandas-calculated figures."""
    if metrics["transaction_count"] == 0:
        return {
            "status": "insufficient_data",
            "summary": "",
            "word_count": 0,
            "message": "No transactions available to summarise.",
        }

    summary_input = {
        "currency": "INR",
        "monthly_budget_inr": metrics["monthly_budget"],
        "gross_spending_inr": metrics["gross_spending"],
        "total_refunds_inr": metrics["total_refunds"],
        "net_spending_inr": metrics["net_spending"],
        "remaining_budget_inr": metrics["remaining_budget"],
        "overspending_amount_inr": metrics["overspending_amount"],
        "budget_utilisation_percent": metrics["utilisation_pct"],
        "budget_status": metrics["budget_status"],
        "highest_spending_category": metrics["highest_category"],
        "highest_category_amount_inr": metrics["highest_category_amount"],
        "transaction_count": metrics["transaction_count"],
        "expense_count": metrics["expense_count"],
        "refund_count": metrics["refund_count"],
    }

    user_prompt = SUMMARY_USER_TEMPLATE.format(
        summary_input_json=json.dumps(summary_input, indent=2)
    )

    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw_summary = (response.choices[0].message.content or "").strip()
        if not raw_summary:
            return {
                "status": "error",
                "summary": "",
                "word_count": 0,
                "message": "Groq API returned an empty summary.",
            }
        bounded_summary = _trim_to_max_words(raw_summary, max_words=120)
        return {
            "status": "success",
            "summary": bounded_summary,
            "word_count": len(bounded_summary.split()),
            "message": "Friendly budget summary generated.",
        }
    except Exception as exc:
        return {
            "status": "error",
            "summary": "",
            "word_count": 0,
            "message": _friendly_groq_error(exc),
        }


# ---------------------------------------------------------------------------
# UI Styling & Chart Builders
# ---------------------------------------------------------------------------


def inject_custom_css() -> None:
    """Apply dark navy/charcoal financial dashboard styling with purple & blue accents."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background: linear-gradient(180deg, #090E1A 0%, #0F172A 100%);
            color: #F1F5F9;
        }

        section[data-testid="stSidebar"] {
            background-color: #0B1221;
            border-right: 1px solid #1E293B;
        }

        .dashboard-hero {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.22) 0%, rgba(59, 130, 246, 0.18) 100%);
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 16px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.25rem;
        }

        .dashboard-hero h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
        }

        .dashboard-hero p {
            margin: 0.35rem 0 0 0;
            color: #CBD5E1;
            font-size: 0.95rem;
        }

        .metric-card {
            background: #131C31;
            border: 1px solid #24304D;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
        }

        .metric-card-accent {
            border-top: 3px solid #7C3AED;
        }

        .metric-card-blue {
            border-top: 3px solid #3B82F6;
        }

        .metric-card-green {
            border-top: 3px solid #10B981;
        }

        .metric-card-red {
            border-top: 3px solid #EF4444;
        }

        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }

        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }

        .metric-sub {
            font-size: 0.8rem;
            color: #94A3B8;
            margin-top: 0.3rem;
        }

        .text-green { color: #34D399 !important; }
        .text-red { color: #F87171 !important; }
        .text-purple { color: #A78BFA !important; }
        .text-blue { color: #60A5FA !important; }

        .advisor-card {
            background: #131C31;
            border: 1px solid #293656;
            border-left: 4px solid #7C3AED;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
        }

        .advisor-card h4 {
            margin: 0 0 0.5rem 0;
            color: #C4B5FD;
            font-size: 1.05rem;
        }

        .advisor-card p {
            margin: 0.35rem 0;
            color: #E2E8F0;
            font-size: 0.92rem;
            line-height: 1.5;
        }

        .summary-box {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.10) 0%, rgba(59, 130, 246, 0.12) 100%);
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            color: #F1F5F9;
            line-height: 1.6;
            font-size: 0.98rem;
        }

        .disclaimer-box {
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            color: #94A3B8;
            font-size: 0.84rem;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_inr(amount: float) -> str:
    """Format a numeric value cleanly in Indian Rupees."""
    return f"₹{amount:,.2f}"


def build_category_pie_chart(category_df: pd.DataFrame):
    """Create an interactive Plotly donut chart for positive category spending."""
    plot_df = category_df[category_df["Gross Spending (INR)"] > 0].copy()
    fig = px.pie(
        plot_df,
        names="Category",
        values="Gross Spending (INR)",
        hole=0.48,
        color="Category",
        color_discrete_map=CATEGORY_COLORS,
        title="Spending Distribution by Category (Positive Expenses)",
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Spent: ₹%{value:,.2f}<br>Share: %{percent}<extra></extra>",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
        title_font=dict(size=16, color="#F8FAFC"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(t=48, b=40, l=16, r=16),
    )
    return fig


def build_payment_mode_bar_chart(payment_df: pd.DataFrame):
    """Create an interactive Plotly bar chart for spending by payment mode."""
    fig = px.bar(
        payment_df,
        x="Payment Mode",
        y="Spending (INR)",
        color="Payment Mode",
        color_discrete_map=PAYMENT_COLORS,
        text="Spending (INR)",
        title="Spending by Payment Mode",
    )
    fig.update_traces(
        texttemplate="₹%{text:,.0f}",
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Spent: ₹%{y:,.2f}<extra></extra>",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
        title_font=dict(size=16, color="#F8FAFC"),
        showlegend=False,
        xaxis=dict(title="", showgrid=False),
        yaxis=dict(title="Amount (INR)", gridcolor="rgba(148, 163, 184, 0.15)"),
        margin=dict(t=48, b=24, l=16, r=16),
    )
    return fig


def _render_metric_card(
    label: str,
    value: str,
    subtext: str = "",
    card_variant: str = "metric-card-accent",
    value_class: str = "",
) -> None:
    """Render a styled dark-theme metric card."""
    st.markdown(
        f"""
        <div class="metric-card {card_variant}">
            <div class="metric-label">{label}</div>
            <div class="metric-value {value_class}">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Streamlit App Sections
# ---------------------------------------------------------------------------


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "expenses_df": None,
        "data_source_label": None,
        "validation_warnings": [],
        "ai_cat_status": None,
        "ai_opportunities": None,
        "ai_summary": None,
        "data_version": 0,
        "groq_conn_cache": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_ai_insights() -> None:
    """Reset cached AI advice when the underlying transactions change."""
    st.session_state["ai_opportunities"] = None
    st.session_state["ai_summary"] = None


def render_data_section() -> None:
    """Render CSV upload, sample dataset button, validation feedback, and preview."""
    st.subheader("1. Upload Monthly Expenses or Load Sample Data")
    col_upload, col_sample = st.columns([2.2, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload your monthly expense CSV (columns: date, description, amount, payment_mode, category)",
            type=["csv"],
            help="Use synthetic or anonymised data only. Do not upload bank account numbers or UPI IDs.",
        )

    with col_sample:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        load_sample_clicked = st.button(
            "Load Default Sample CSV",
            width="stretch",
            type="secondary",
        )

    if load_sample_clicked:
        result = validate_and_load_csv(SAMPLE_CSV_PATH)
        if result.error:
            st.error(result.error)
        else:
            st.session_state["expenses_df"] = result.df
            st.session_state["data_source_label"] = "Sample Dataset (data/monthly_expenses.csv)"
            st.session_state["validation_warnings"] = result.warnings
            st.session_state["ai_cat_status"] = None
            st.session_state["data_version"] += 1
            _clear_ai_insights()
            st.success(f"Loaded {len(result.df)} sample transactions successfully.")

    if uploaded_file is not None:
        upload_sig = f"Uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)"
        if st.session_state.get("data_source_label") != upload_sig:
            result = validate_and_load_csv(uploaded_file)
            if result.error:
                st.error(result.error)
            else:
                st.session_state["expenses_df"] = result.df
                st.session_state["data_source_label"] = upload_sig
                st.session_state["validation_warnings"] = result.warnings
                st.session_state["ai_cat_status"] = None
                st.session_state["data_version"] += 1
                _clear_ai_insights()
                st.success(
                    f"Validated and loaded {len(result.df)} transactions from '{uploaded_file.name}'."
                )

    for warn in st.session_state.get("validation_warnings", []):
        st.warning(warn)

    df = st.session_state.get("expenses_df")
    if df is not None:
        st.caption(f"Active dataset: **{st.session_state['data_source_label']}** · {len(df)} records")
        with st.expander("Preview Uploaded Transactions", expanded=True):
            st.dataframe(df, width="stretch", height=280)


def render_dashboard_metrics_and_charts(df: pd.DataFrame, monthly_budget: float) -> dict[str, Any]:
    """Render Pandas-calculated KPIs, budget progress, alerts, and Plotly charts."""
    metrics = calculate_financial_metrics(df, monthly_budget)

    st.subheader("2. Monthly Budget & Spending Overview (Pandas Calculations)")

    # Top 6 required KPI cards (2 rows of 3)
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        _render_metric_card(
            "Total Spending (Net)",
            format_inr(metrics["net_spending"]),
            f"Gross: {format_inr(metrics['gross_spending'])} · Refunds: -{format_inr(metrics['total_refunds'])}",
            card_variant="metric-card-accent",
        )
    with r1c2:
        _render_metric_card(
            "Monthly Budget",
            format_inr(metrics["monthly_budget"]),
            f"Avg expense: {format_inr(metrics['avg_transaction_amount'])}",
            card_variant="metric-card-blue",
        )
    with r1c3:
        if metrics["budget_status"] == "over":
            _render_metric_card(
                "Remaining Budget",
                format_inr(0.0),
                f"Overspent by {format_inr(metrics['overspending_amount'])}",
                card_variant="metric-card-red",
                value_class="text-red",
            )
        else:
            _render_metric_card(
                "Remaining Budget",
                format_inr(metrics["remaining_budget"]),
                "Available within budget" if metrics["budget_status"] == "within" else "Exact budget match",
                card_variant="metric-card-green",
                value_class="text-green",
            )

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        util_color = "text-red" if metrics["budget_status"] == "over" else "text-green"
        util_variant = "metric-card-red" if metrics["budget_status"] == "over" else "metric-card-green"
        _render_metric_card(
            "Budget Utilisation",
            f"{metrics['utilisation_pct']:.1f}%",
            "Net spending vs monthly budget",
            card_variant=util_variant,
            value_class=util_color,
        )
    with r2c2:
        _render_metric_card(
            "Number of Transactions",
            f"{metrics['transaction_count']}",
            f"{metrics['expense_count']} expenses · {metrics['refund_count']} refund(s)",
            card_variant="metric-card-blue",
        )
    with r2c3:
        _render_metric_card(
            "Highest Spending Category",
            metrics["highest_category"],
            f"Gross spent: {format_inr(metrics['highest_category_amount'])}",
            card_variant="metric-card-accent",
            value_class="text-purple",
        )

    # Budget progress indicator & warning/success alerts
    progress_val = min(max(metrics["utilisation_pct"] / 100.0, 0.0), 1.0)
    st.progress(progress_val, text=f"Budget Progress: {metrics['utilisation_pct']:.1f}% utilised")

    if metrics["budget_status"] == "over":
        st.error(
            f"Overspending Alert: Your net spending ({format_inr(metrics['net_spending'])}) exceeds "
            f"your monthly budget ({format_inr(metrics['monthly_budget'])}) by "
            f"**{format_inr(metrics['overspending_amount'])}**."
        )
    elif metrics["budget_status"] == "exact":
        st.success(
            f"On Target: Your net spending ({format_inr(metrics['net_spending'])}) matches your "
            f"monthly budget ({format_inr(metrics['monthly_budget'])}) exactly (100.0% utilised, ₹0.00 overspent)."
        )
    else:
        st.success(
            f"Within Budget: You are under budget with **{format_inr(metrics['remaining_budget'])}** "
            f"remaining ({100.0 - metrics['utilisation_pct']:.1f}% buffer left)."
        )

    # Interactive Plotly charts
    chart_left, chart_right = st.columns(2)
    with chart_left:
        if (metrics["category_breakdown"]["Gross Spending (INR)"] > 0).any():
            st.plotly_chart(
                build_category_pie_chart(metrics["category_breakdown"]),
                width="stretch",
            )
        else:
            st.info("No positive expense rows to display in the category chart.")

    with chart_right:
        if not metrics["payment_mode_breakdown"].empty:
            st.plotly_chart(
                build_payment_mode_bar_chart(metrics["payment_mode_breakdown"]),
                width="stretch",
            )
        else:
            st.info("No positive expense rows to display in the payment mode chart.")

    # Category-wise breakdown table & transparent refund view
    st.markdown("#### Category-wise Expense Breakdown")
    st.dataframe(metrics["category_breakdown"], width="stretch", hide_index=True)

    if metrics["refund_count"] > 0:
        with st.expander(
            f"Refunds Handled Separately ({metrics['refund_count']} transaction(s) · -{format_inr(metrics['total_refunds'])})"
        ):
            st.caption(
                "Negative amounts are treated as refunds and subtracted from gross expenses "
                "to compute net spending. They are never added to spending."
            )
            st.dataframe(metrics["refund_records"], width="stretch", hide_index=True)

    return metrics


def render_categorisation_section(
    df: pd.DataFrame,
    metrics: dict[str, Any],
    api_key: str | None,
    groq_status: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Render Groq automatic categorisation and manual category editor."""
    st.subheader("3. AI Expense Categorisation & Manual Review")
    blank_count = metrics["blank_category_count"]
    ai_ready = groq_status["is_ready"] if groq_status is not None else (api_key is not None)

    col_info, col_btn = st.columns([2.2, 1])
    with col_info:
        if blank_count > 0:
            st.info(
                f"**{blank_count} transaction(s)** currently have blank categories. "
                "Only transaction IDs and descriptions are sent to Groq AI; existing valid categories are preserved."
            )
        else:
            st.success("All transactions have valid categories assigned.")

    with col_btn:
        run_cat = st.button(
            "Auto-Categorise Blank Rows (AI)",
            type="primary",
            disabled=(blank_count == 0 or not ai_ready),
            width="stretch",
        )

    if not ai_ready and blank_count > 0:
        state_label = groq_status["state"] if groq_status else "API Key Missing"
        if state_label == "Invalid API Key":
            st.error(
                "Invalid Groq API key detected. Generate a valid key at console.groq.com and update "
                "Streamlit Cloud App Settings → Secrets (or local `.streamlit/secrets.toml`), or assign categories manually below."
            )
        else:
            st.warning(
                "Groq API key is not configured. Add `GROQ_API_KEY = \"YOUR_KEY\"` in Streamlit Cloud "
                "App Settings → Secrets (or local `.streamlit/secrets.toml`) to enable AI categorisation, "
                "or assign categories manually below."
            )

    if run_cat and api_key and ai_ready:
        with st.spinner("Categorising blank transactions with Groq AI..."):
            client = create_groq_client(api_key)
            updated_df, status_info = categorise_blank_expenses(df, client)
            st.session_state["expenses_df"] = updated_df
            st.session_state["ai_cat_status"] = status_info
            st.session_state["data_version"] += 1
            _clear_ai_insights()
            st.rerun()

    cat_status = st.session_state.get("ai_cat_status")
    if cat_status:
        if cat_status["status"] == "success":
            st.success(cat_status["message"])
        elif cat_status["status"] in ("partial", "skipped"):
            st.warning(cat_status["message"])
        else:
            st.error(cat_status["message"])

    # Manual category correction fallback (always available)
    with st.expander("Manual Category Correction & Review", expanded=(blank_count > 0)):
        st.caption(
            "You can manually assign or override any transaction's category below. "
            "Changes update all charts, totals, and the downloadable CSV immediately."
        )
        editable_df = st.session_state["expenses_df"].copy()
        edited_df = st.data_editor(
            editable_df,
            width="stretch",
            hide_index=True,
            num_rows="fixed",
            disabled=["date", "description", "amount", "payment_mode"],
            column_config={
                "category": st.column_config.SelectboxColumn(
                    "category",
                    options=["", *ALLOWED_CATEGORIES],
                    help="Select one of the 6 allowed categories.",
                ),
                "amount": st.column_config.NumberColumn("amount", format="₹%.2f"),
            },
            key=f"manual_category_editor_{st.session_state['data_version']}",
        )
        if not edited_df.equals(editable_df):
            st.session_state["expenses_df"] = edited_df
            _clear_ai_insights()
            st.rerun()

    return st.session_state["expenses_df"]


def render_ai_advisor_section(
    metrics: dict[str, Any],
    api_key: str | None,
    groq_status: dict[str, Any] | None = None,
) -> None:
    """Render Groq-powered Three Biggest Saving Opportunities and Friendly Budget Summary."""
    st.subheader("4. AI Saving Opportunities & Friendly Budget Summary")
    ai_ready = groq_status["is_ready"] if groq_status is not None else (api_key is not None)

    if not ai_ready or api_key is None:
        state_label = groq_status["state"] if groq_status else "API Key Missing"
        if state_label == "Invalid API Key":
            st.error(
                "Invalid Groq API key detected. Generate a valid key at console.groq.com and update "
                "Streamlit Cloud App Settings → Secrets (or `.streamlit/secrets.toml`)."
            )
        else:
            st.warning(
                "Groq API key not found. Configure `GROQ_API_KEY` in Streamlit Cloud App Settings → Secrets "
                "(or `.streamlit/secrets.toml`) to generate AI saving opportunities and the friendly budget summary."
            )
        return

    col_gen1, col_gen2 = st.columns(2)
    with col_gen1:
        gen_opps_btn = st.button(
            "Generate 3 Saving Opportunities",
            type="primary",
            width="stretch",
        )
    with col_gen2:
        gen_summary_btn = st.button(
            "Generate Friendly Budget Summary",
            type="secondary",
            width="stretch",
        )

    if gen_opps_btn:
        with st.spinner("Analysing Pandas-calculated totals for saving opportunities..."):
            client = create_groq_client(api_key)
            st.session_state["ai_opportunities"] = generate_saving_opportunities(metrics, client)

    if gen_summary_btn:
        with st.spinner("Writing friendly budget summary..."):
            client = create_groq_client(api_key)
            st.session_state["ai_summary"] = generate_budget_summary(metrics, client)

    # Display Saving Opportunities
    opps_result = st.session_state.get("ai_opportunities")
    if opps_result:
        st.markdown("#### Three Biggest Saving Opportunities")
        if opps_result["status"] == "success":
            for idx, opp in enumerate(opps_result["opportunities"], start=1):
                st.markdown(
                    f"""
                    <div class="advisor-card">
                        <h4>#{idx} · {opp['category']}</h4>
                        <p><strong>Why it deserves attention:</strong> {opp['why_it_deserves_attention']}</p>
                        <p><strong>Practical action:</strong> {opp['practical_action']}</p>
                        <p><strong>Suggested saving strategy:</strong> {opp['suggested_saving_strategy']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        elif opps_result["status"] == "insufficient_data":
            st.info(opps_result["message"])
        else:
            st.error(opps_result["message"])

    # Display Friendly Budget Summary
    summary_result = st.session_state.get("ai_summary")
    if summary_result:
        st.markdown("#### Friendly Budget Summary")
        if summary_result["status"] == "success":
            st.markdown(
                f"""
                <div class="summary-box">
                    {summary_result['summary']}
                    <div style="margin-top:0.6rem; font-size:0.78rem; color:#94A3B8;">
                        Word count: {summary_result['word_count']} / 120 words
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif summary_result["status"] == "insufficient_data":
            st.info(summary_result["message"])
        else:
            st.error(summary_result["message"])

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Responsible AI Notice:</strong> All financial totals, averages, percentages, and budget comparisons
            are calculated deterministically by Python/Pandas. AI suggestions are general educational budgeting
            guidance only and do not constitute professional financial advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_download_section(df: pd.DataFrame) -> None:
    """Render the CSV download section for categorised expenses."""
    st.subheader("5. Download Categorised Expense Sheet")
    export_df = df[list(REQUIRED_COLUMNS) + [c for c in df.columns if c not in REQUIRED_COLUMNS]]
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download categorised_expenses.csv",
        data=csv_bytes,
        file_name="categorised_expenses.csv",
        mime="text/csv",
        type="primary",
    )


def render_responsible_ai_page() -> None:
    """Render dedicated Responsible AI, Privacy, and How-It-Works documentation."""
    st.subheader("Responsible AI, Security & Workflow Guide")
    st.markdown(
        """
        ### Application Workflow
        `CSV Upload` → `Data Validation` → `Groq Categorisation` → `Pandas Financial Calculations` → `Groq Budget Advice` → `Dashboard` → `CSV Download`

        ### Security & Responsible AI Guarantees
        1. **No Real Personal Financial Data:** Built for synthetic or anonymised CSVs. Never upload bank account numbers, card numbers, or UPI IDs.
        2. **Data Minimisation:** For categorisation, only row IDs and merchant descriptions are sent to Groq (`openai/gpt-oss-20b`). Dates, amounts, and payment modes are not sent.
        3. **Zero AI Arithmetic:** Groq AI never calculates totals, averages, percentages, or budget gaps. Every rupee figure is computed deterministically by **Pandas**.
        4. **Refund Transparency:** Negative amounts are handled separately as refunds and subtracted from gross expenses rather than inflated as spending.
        5. **Strict Output Validation:** AI categorisations are validated against the 6 allowed categories (`Food`, `Travel`, `Bills`, `Shopping`, `Health`, `Other`) and existing valid categories are never overwritten.
        6. **General Guidance Only:** AI recommendations provide general budgeting ideas, not certified financial advice.
        """
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the Streamlit Personal Expense Budget Advisor dashboard."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    _init_session_state()

    # Sidebar Navigation & Settings
    with st.sidebar:
        st.markdown("## 💳 Expense Advisor")
        st.caption("Assignment AI-07 · T.I.M.E.")

        nav_page = st.radio(
            "Navigation",
            options=[
                "Full Dashboard",
                "Upload & Categorise",
                "AI Budget Advisor",
                "Responsible AI & Guide",
            ],
            index=0,
        )

        st.divider()
        monthly_budget = st.number_input(
            "Monthly Budget (INR)",
            min_value=0.0,
            max_value=10_000_000.0,
            value=25000.0,
            step=500.0,
            format="%.2f",
            help="Enter your target monthly budget in Indian Rupees (INR).",
        )

        st.divider()
        st.markdown("**Groq AI Status**")
        retest_clicked = st.button("Test Groq Connection", width="stretch")
        groq_status = get_groq_status_summary(force_refresh=retest_clicked)
        api_key = groq_status["api_key"]
        conn_state = groq_status["state"]

        if conn_state == "API Connected":
            st.success(f"API Connected ({groq_status['source']})")
            st.caption(f"Key state: `{groq_status['key_state']}` · Model: `{GROQ_MODEL}`")
        elif conn_state == "API Rate Limit":
            st.warning("API Rate Limit")
            st.caption(groq_status["diagnostic"])
        elif conn_state == "Invalid API Key":
            st.error("Invalid API Key")
            st.caption(groq_status["diagnostic"])
        elif conn_state == "Network/Connection Error":
            st.error("Network/Connection Error")
            st.caption(groq_status["diagnostic"])
        else:
            st.error("API Key Missing")
            st.caption(groq_status["diagnostic"])
            with st.expander("How to configure GROQ_API_KEY"):
                st.markdown(
                    "In **Streamlit Cloud → App settings → Secrets**, paste:\n"
                    "```toml\nGROQ_API_KEY = \"YOUR_NEW_GROQ_API_KEY\"\n```\n"
                    "Click **Save**, then click **Reboot app** (or **Test Groq Connection**)."
                )

        if st.session_state.get("expenses_df") is not None:
            st.divider()
            if st.button("Reset Current Dataset", width="stretch"):
                st.session_state["expenses_df"] = None
                st.session_state["data_source_label"] = None
                st.session_state["validation_warnings"] = []
                st.session_state["ai_cat_status"] = None
                st.session_state["data_version"] += 1
                _clear_ai_insights()
                st.rerun()

    # Dashboard Header
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <h1>💳 {APP_TITLE}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if nav_page == "Responsible AI & Guide":
        render_responsible_ai_page()
        return

    if nav_page in ("Full Dashboard", "Upload & Categorise"):
        render_data_section()
        st.divider()

    df = st.session_state.get("expenses_df")
    if df is None:
        st.info(
            "Upload a monthly expense CSV above or click **Load Default Sample CSV** to start analysing your budget."
        )
        return

    metrics = calculate_financial_metrics(df, monthly_budget)

    if nav_page == "Full Dashboard":
        metrics = render_dashboard_metrics_and_charts(df, monthly_budget)
        st.divider()
        df = render_categorisation_section(df, metrics, api_key, groq_status)
        metrics = calculate_financial_metrics(df, monthly_budget)
        st.divider()
        render_ai_advisor_section(metrics, api_key, groq_status)
        st.divider()
        render_download_section(df)
    elif nav_page == "Upload & Categorise":
        df = render_categorisation_section(df, metrics, api_key, groq_status)
        st.divider()
        render_download_section(df)
    elif nav_page == "AI Budget Advisor":
        metrics = render_dashboard_metrics_and_charts(df, monthly_budget)
        st.divider()
        render_ai_advisor_section(metrics, api_key, groq_status)
        st.divider()
        render_download_section(df)


if __name__ == "__main__":
    main()
