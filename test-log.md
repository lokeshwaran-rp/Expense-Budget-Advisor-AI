# Test Log — Personal Expense Budget Advisor (AI-07)

**Environment:** Windows 11 · Python 3.14.6 · Streamlit 1.68.0 · Pandas 3.1.2 · Groq SDK 1.7.0 (`openai/gpt-oss-20b`) · Plotly 7.2.0  
**Execution Scope:** All CSV validation, Pandas financial calculations, Plotly chart builders, CSV export round-trips, Streamlit `AppTest` UI flows, local HTTP server startup, AND live Groq `openai/gpt-oss-20b` API calls (86-row categorisation, 3 saving opportunities, and ≤ 120-word budget summary) were executed directly against the final code.

---

## Executed Test Cases

### Test 1: Valid CSV Upload (Default Sample Dataset)
- **Test Number:** 1
- **Test Input:** `data/monthly_expenses.csv` (115 synthetic Indian expense rows across `2026-11-01` to `2026-11-30`).
- **Expected Result:** File passes validation with 0 errors, preserves all 115 rows and 5 required columns (`date`, `description`, `amount`, `payment_mode`, `category`), and loads into the dashboard preview.
- **Actual Result:** Loaded 115 rows cleanly (`columns=['date', 'description', 'amount', 'payment_mode', 'category']`, `warnings=0`). Verified both in `run_tests.py` and via `AppTest` clicking `Load Default Sample CSV`.
- **Pass/Fail:** **Pass**
- **Notes:** Sample dataset contains 86 blank categories, 29 pre-filled categories, 4 refunds, and 4 ambiguous descriptions.

### Test 2: Invalid CSV Upload (Bad Amount & Bad Date)
- **Test Number:** 2
- **Test Input:**
  - Case A: CSV row with `amount = "NOT_A_NUMBER"`
  - Case B: CSV row with `date = "2026-99-99"`
- **Expected Result:** Both files are rejected with clear, row-specific error messages instead of crashing or silently dropping rows.
- **Actual Result:**
  - Case A returned: `"Invalid or non-numeric amount(s) in row(s): 1. Amounts must be valid numbers (negative values are accepted as refunds)."`
  - Case B returned: `"Invalid or missing date(s) in row(s): 1. Please ensure all rows have valid dates (recommended format: YYYY-MM-DD)."`
- **Pass/Fail:** **Pass**
- **Notes:** Executed via `validate_and_load_csv()`.

### Test 3: Empty CSV
- **Test Number:** 3
- **Test Input:**
  - Case A: 0-byte empty file (`b""`)
  - Case B: Header-only CSV (`date,description,amount,payment_mode,category\n`)
- **Expected Result:** Both files are rejected with descriptive error messages.
- **Actual Result:**
  - Case A returned: `"The CSV file is empty and contains no headers or rows."`
  - Case B returned: `"The CSV file has valid headers but contains 0 transaction rows."`
- **Pass/Fail:** **Pass**
- **Notes:** Executed via `validate_and_load_csv()`.

### Test 4: Missing Required Columns
- **Test Number:** 4
- **Test Input:** CSV containing only `date,description,payment_mode` (missing `amount` and `category`).
- **Expected Result:** Rejected with an error naming the exact missing columns and required columns.
- **Actual Result:** Returned: `"Missing required column(s): amount, category. Required columns are: date, description, amount, payment_mode, category."`
- **Pass/Fail:** **Pass**
- **Notes:** Executed via `validate_and_load_csv()`.

### Test 5: Blank Expense Categories (Live Groq AI Categorisation & Preservation)
- **Test Number:** 5
- **Test Input:**
  - Unit check: 3-row CSV with 2 blank rows and 1 pre-filled `"Travel"` row.
  - Live integration check: Full 115-row `data/monthly_expenses.csv` (86 blank rows, 29 pre-filled) executed against live Groq `openai/gpt-oss-20b`.
- **Expected Result:** Only blank rows are sent as `{id, description}` (no dates, amounts, or payment modes); existing valid categories are preserved; all 86 blank rows receive valid categories from the 6 allowed labels.
- **Actual Result:**
  - Unit check verified minimal payload and preserved `"Travel"`.
  - Live Groq run returned `status='success'`, `categorised_count=86`, `remaining_blank=0`. Final category counts: `{'Food': 35, 'Travel': 23, 'Health': 15, 'Bills': 14, 'Shopping': 14, 'Other': 14}`.
- **Pass/Fail:** **Pass**
- **Notes:** Verified both with deterministic payload inspection and live Groq API execution.

### Test 6: Negative Amount Representing Refund
- **Test Number:** 6
- **Test Input:** `data/monthly_expenses.csv` containing 4 negative refund rows (`-185.0`, `-549.0`, `-95.0`, `-140.0`; total refunds = `969.00`).
- **Expected Result:** Pandas treats negative amounts strictly as refunds, subtracts them from gross spending (`64,537.00`) to yield net spending (`63,568.00`), and displays refunds separately rather than adding them to spending.
- **Actual Result:** `refund_count=4`, `total_refunds=969.00`, `gross_spending=64537.00`, `net_spending=63568.00`.
- **Pass/Fail:** **Pass**
- **Notes:** Executed via `calculate_financial_metrics()`.

### Test 7: Ambiguous Transaction Description
- **Test Number:** 7
- **Test Input:** The 4 ambiguous transactions in `data/monthly_expenses.csv` sent live to `openai/gpt-oss-20b`:
  1. `"Apollo Pharmacy protein nutrition bar"`
  2. `"Metro card auto-recharge payment"`
  3. `"Campus bookstore coffee and project notebook"`
  4. `"Amazon Fresh grocery and pantry order"`
- **Expected Result:** Model classifies each into one of the 6 allowed categories using valid JSON without crashing or inventing categories.
- **Actual Result:** Live `openai/gpt-oss-20b` output: `id:0 -> Health`, `id:1 -> Travel`, `id:2 -> Shopping`, `id:3 -> Food` (all 4 valid allowed categories; `Amazon Fresh` correctly mapped to `Food` instead of `Shopping`, and `Metro card auto-recharge` to `Travel` instead of `Bills`).
- **Pass/Fail:** **Pass**
- **Notes:** Verified live with `openai/gpt-oss-20b`.

### Test 8: Budget Exactly Equal to Spending
- **Test Number:** 8
- **Test Input:** 2-row CSV totalling `₹5,000.00` with `monthly_budget = 5000.0`, and Streamlit `AppTest` with `monthly_budget = 63568.0` matching sample net spending `₹63,568.00`.
- **Expected Result:** `budget_status = "exact"`, `utilisation_pct = 100.0%`, `remaining_budget = 0.0`, `overspending_amount = 0.0`, and dashboard displays `"On Target"` confirmation without overspending warning.
- **Actual Result:** `status=exact, util=100.0%, remaining=0.0, over=0.0`; `AppTest` confirmed `"On Target"` alert displayed with zero exceptions.
- **Pass/Fail:** **Pass**
- **Notes:** Verified both in unit test and Streamlit UI test.

### Test 9: Budget Lower Than Total Spending
- **Test Number:** 9
- **Test Input:** `data/monthly_expenses.csv` (`net_spending = ₹63,568.00`) compared against `monthly_budget = 10000.0` (unit test), `50000.0` (live test), and `25000.0` (default UI in `AppTest`).
- **Expected Result:** `budget_status = "over"`, `overspending_amount > 0`, `remaining_budget = ₹0.00`, `utilisation_pct > 100%`, and dashboard shows clear red Overspending Alert.
- **Actual Result:** At ₹10,000 budget: `Overspent=INR 53568.00, Util=635.68%`. At ₹50,000 budget: `Overspent=INR 13568.00, Util=127.14%`. `AppTest` confirmed `"Overspending Alert"` rendered cleanly at default ₹25,000 budget.
- **Pass/Fail:** **Pass**
- **Notes:** Verified in unit tests, live test, and Streamlit UI test.

### Test 10: Groq API Unavailable or Invalid Response
- **Test Number:** 10
- **Test Input:**
  - 10a: Placeholder/empty API keys (`"YOUR_GROQ_API_KEY_HERE"`, `""`)
  - 10b: Simulated `429 Rate limit exceeded` exception from Groq SDK
  - 10c: Malformed non-JSON string (`"not json at all"`)
  - 10d: Invalid category (`"Entertainment"`) and invalid transaction ID (`999`)
- **Expected Result:** Placeholder keys are rejected before making calls; API exceptions produce friendly error messages without crashing; malformed JSON, hallucinated categories, and invalid IDs are rejected without corrupting the DataFrame.
- **Actual Result:** `_is_valid_key` returned `False` for placeholders; `429` returned `"Groq API rate limit reached..."`; malformed JSON returned `status="error"`; hallucinated category and ID `999` were rejected (`categorised_count=0`).
- **Pass/Fail:** **Pass**
- **Notes:** Manual category correction via `st.data_editor` remains available as fallback.

### Test 11: Missing Descriptions/Payment Modes, Plotly Charts & CSV Download
- **Test Number:** 11
- **Test Input:** CSV containing a row with blank `description` and blank `payment_mode`, followed by Plotly chart generation and CSV export round-trip.
- **Expected Result:** Missing fields are filled (`"Missing description"`, `"Unknown"`) with visible warnings without dropping the row; Plotly pie & bar charts build without errors; exported CSV preserves all rows.
- **Actual Result:** All 3 rows preserved (`warnings=2`), `build_category_pie_chart` and `build_payment_mode_bar_chart` returned valid figures, and CSV export round-trip preserved all 3 rows.
- **Pass/Fail:** **Pass**
- **Notes:** Executed via `run_tests.py`.

### Test 12: Live Saving Opportunities & Friendly Budget Summary (`openai/gpt-oss-20b`)
- **Test Number:** 12
- **Test Input:**
  - 12a: 1-row dataset (`Food` only) passed to `generate_saving_opportunities()` (insufficient data guard)
  - 12b: Categorised 115-row dataset (`monthly_budget = 50000.0`) passed live to `generate_saving_opportunities()` and `generate_budget_summary()`
- **Expected Result:** Insufficient data triggers a limitation message; full dataset returns exactly 3 structured opportunities referencing Pandas totals accurately, and summary is `<= 120` words.
- **Actual Result:**
  - 12a returned `status="insufficient_data"`.
  - 12b live `openai/gpt-oss-20b` returned 3 valid opportunities (`Food` 25.49% / ₹16,451; `Shopping` 21.23% / ₹13,704; `Travel` 14.85% / ₹9,585) and an 86-word friendly summary (`<= 120` words) matching Pandas figures (`₹50,000` budget, `₹64,537` gross, `₹969` refunds, `₹63,568` net, `₹13,568` over, `127.14%` utilised).
- **Pass/Fail:** **Pass**
- **Notes:** Verified both edge-case guardrails and live Groq output.

### Test 13: Local Streamlit Server Startup & HTTP Probe
- **Test Number:** 13
- **Test Input:** `python -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false`
- **Expected Result:** Server starts without Python errors and returns HTTP `200` on `/_stcore/health` and `/`.
- **Actual Result:** `/_stcore/health` returned `200 ok`, `/` returned `200` (`Len: 7863`), Uvicorn started on port `8501` with zero errors.
- **Pass/Fail:** **Pass**
- **Notes:** Verified local execution readiness.

### Test 14: Live Groq Connectivity Verification & Key Diagnostics
- **Test Number:** 14
- **Test Input:**
  - 14a: Live key via `verify_groq_connection()` against `openai/gpt-oss-20b`
  - 14b: Intentionally invalid key (`"invalid_test_key_12345"`) sent to live Groq API
  - 14c: Simulated `429` rate limit and `TimeoutError`, plus nested/case-insensitive TOML secret `{"secrets": {"groq_api_key": "..."}}`
  - 14d: Public deployed app check at `https://lokeshwaran-rp-expense-budget-advisor-ai-app-yvw3r7.streamlit.app/`
- **Expected Result:** Only a verified live completion displays `API Connected`; 401 returns `Invalid API Key`; 429 returns `API Rate Limit`; timeout returns `Network/Connection Error`; nested/lowercase keys are detected cleanly; public app loads without login.
- **Actual Result:**
  - 14a returned `{'state': 'API Connected', 'message': 'Verified live connection to Groq model `openai/gpt-oss-20b`.'}`.
  - 14b returned `{'state': 'Invalid API Key', 'message': 'Groq rejected the configured key (401 Authentication Error)...'}`.
  - 14c returned `API Rate Limit`, `Network/Connection Error`, and detected `secrets.groq_api_key`.
  - 14d loaded publicly with no login wall; confirmed Cloud Secrets still needs the user's real key saved & rebooted in Streamlit Cloud App Settings → Secrets.
- **Pass/Fail:** **Pass**
- **Notes:** Sidebar now includes a `Test Groq Connection` button and safe TOML configuration instructions.

---

## Prompt Improvement & Re-Test Record

1. **Weak Prompt Identified (Original v1 — `SAVINGS_SYSTEM_PROMPT`):**
   - When testing `generate_saving_opportunities()` live against `openai/gpt-oss-20b` on `data/monthly_expenses.csv` (budget `₹50,000`, gross spending `₹64,537`), the JSON payload passed `"share_percent"` (e.g., `25.49` for Food, `14.85` for Travel), which is each category's share of **total gross spending**.
   - **Original Result (v1):** The model mislabelled those percentages as percentages of the **monthly budget**:
     - Food: `"Food spending is 25.49% of the total budget..."` (inaccurate—`₹16,451 / ₹50,000` would be `32.9%` of budget, whereas `25.49%` is its share of total gross spending `₹64,537`).
     - Travel: `"Travel spending is 14.85% of the budget..."` (same confusion).

2. **Single Instruction Improved (v2 — Added Rule 6):**
   Added one clarifying instruction to `SAVINGS_SYSTEM_PROMPT`:
   > `6. In Category Breakdown, "share_percent" is each category's share of total gross spending (NOT percentage of monthly budget); always describe it accurately as "% of total spending".`

3. **Re-Test Result (v2 — Live `openai/gpt-oss-20b`):**
   Re-ran `live_groq_test.py` against `openai/gpt-oss-20b` with the exact same Pandas dataset and budget:
   - Food: `"Food spending is the highest category, accounting for 25.49% of total spending (₹16,451)."`
   - Shopping: `"Shopping is the second largest discretionary spend, 21.23% of total spending (₹13,704) with a net spend of ₹13,155."`
   - Travel: `"Travel accounts for 14.85% of total spending (₹9,585) and involves many transactions, indicating frequent short trips."`

4. **Honest Assessment:**
   Yes—this single instruction fix directly eliminated the metric-labelling error in live output. All three opportunities switched from misreporting `"% of the budget"` to accurately citing `"% of total spending"` alongside exact Pandas rupee totals.
