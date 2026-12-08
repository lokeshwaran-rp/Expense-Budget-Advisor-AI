# Personal Expense Budget Advisor (AI-07)

**Assignment ID:** AI-07  
**Organisation:** T.I.M.E. Placement Training Programme  
**Tech Stack:** Python, Streamlit, Pandas, Groq API (`openai/gpt-oss-20b`), Plotly  
**Deployment Target:** Streamlit Community Cloud  

---

## 1. Project Overview

The **Personal Expense Budget Advisor** is an AI-powered financial budgeting dashboard built for students and young professionals. Users can upload a monthly expense CSV (or load the included 115-row synthetic Indian transaction dataset), automatically categorise blank transactions with Groq AI, inspect deterministic financial analytics computed by Pandas, compare spending against a monthly INR budget, receive three practical saving opportunities plus a friendly budget summary, and download the completed `categorised_expenses.csv`.

---

## 2. Problem Statement

Students and first-time earners often track expenses across UPI apps, cards, and cash without unified categories. Manually sorting dozens of monthly entries is tedious, while trusting an LLM to compute rupee totals or percentages risks arithmetic hallucinations. This project separates **language understanding** (Groq AI) from **financial arithmetic** (Pandas) so users get both smart categorisation/advice and 100% accurate rupee calculations.

---

## 3. Objectives

- Validate uploaded monthly expense CSVs cleanly without silently dropping transactions.
- Automatically categorise blank transactions into `Food`, `Travel`, `Bills`, `Shopping`, `Health`, or `Other`.
- Compute all financial totals, averages, category shares, refunds, and budget gaps deterministically in Pandas.
- Generate **3 realistic saving opportunities** and a **friendly summary (≤ 120 words)** via Groq.
- Present an interactive dark-theme financial dashboard with Plotly charts and CSV export.

---

## 4. Technologies Used

| Component | Technology |
|---|---|
| Frontend & App Framework | Streamlit (`streamlit`) |
| Data Processing & Calculations | Pandas (`pandas`) |
| Generative AI Integration | Groq Python SDK (`groq`) |
| Groq LLM Model | `openai/gpt-oss-20b` |
| Interactive Visualisations | Plotly (`plotly`) |
| Environment Configuration | `python-dotenv`, Streamlit Secrets |

---

## 5. Features

- **CSV Upload & Validation:** Supports custom CSV uploads or one-click loading of `data/monthly_expenses.csv`, validates all 5 required columns, dates, and numeric amounts, and preserves rows with missing descriptions or payment modes instead of dropping them.
- **Groq Automatic Categorisation:** Sends only `{id, description}` pairs for blank rows, validates strict JSON outputs against the 6 allowed categories, preserves existing valid categories, and supports manual correction via an interactive table editor.
- **Pandas Financial Engine:** Computes Net Spending, Gross Spending, Refunds (handled separately), Remaining Budget, Overspending Amount, Budget Utilisation %, Average Transaction Amount, Category Breakdown, Payment Mode Breakdown, and Highest Spending Category.
- **Interactive Plotly Dashboard:** Donut chart for category spending, bar chart for payment modes, budget progress bar, and clear status alerts (Within Budget / On Target / Overspending Alert).
- **AI Saving Opportunities & Summary:** Generates 3 structured saving opportunities and a ≤ 120-word friendly summary grounded strictly in Pandas-calculated numbers.
- **CSV Export:** One-click download of `categorised_expenses.csv`.

---

## 6. Project Folder Structure

```text
Personal-Expense-Budget-Advisor/
│
├── app.py                      # Main Streamlit application & AI/Pandas pipeline
├── generate_data.py            # Synthetic Indian monthly expense generator (115 rows)
├── requirements.txt            # Python package dependencies
├── README.md                   # Complete project documentation
├── .gitignore                  # Excludes secrets.toml, .env, and cache files
├── .env.example                # Safe placeholder template for GROQ_API_KEY
├── test-log.md                 # Executed test cases and prompt improvement log
│
├── data/
│   └── monthly_expenses.csv    # Synthetic 115-row Indian monthly dataset
│
├── prompts/
│   └── prompts.md              # Documented system & user prompts
│
└── .streamlit/
    └── secrets.toml            # Local secrets placeholder (excluded from Git)
```

---

## 7. Dataset Description and Source

- **File:** `data/monthly_expenses.csv` (generated synthetically by `generate_data.py`; contains **no real personal or financial data**).
- **Records:** 115 realistic Indian monthly transactions across November 2026 (`2026-11-01` to `2026-11-30`).
- **Columns:**
  1. `date` (`YYYY-MM-DD`)
  2. `description` (Indian merchants such as Swiggy, Zomato, DMart, IndianOil, Uber, Rapido, BESCOM, Jio, Amazon, Apollo Pharmacy, College fees, PVR/INOX)
  3. `amount` (INR; includes 4 negative refund amounts totalling `₹969.00`)
  4. `payment_mode` (`UPI`, `Card`, `Cash`)
  5. `category` (`Food`, `Travel`, `Bills`, `Shopping`, `Health`, `Other` — 86 rows initially blank for AI categorisation, including 4 ambiguous descriptions, and 29 pre-filled)

To regenerate the sample dataset:
```bash
python generate_data.py
```

---

## 8. Installation Instructions

1. Clone or open the `Personal-Expense-Budget-Advisor` folder in VS Code / terminal.
2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 9. API Key Configuration

Never hardcode or commit your Groq API key. Configure it using **either** method:

### Option A: Streamlit Secrets (Recommended for Streamlit)
Open `.streamlit/secrets.toml` locally (already listed in `.gitignore`) or **App settings → Secrets** on Streamlit Community Cloud and add:
```toml
GROQ_API_KEY = "YOUR_NEW_GROQ_API_KEY"
```
Click **Save**, then click **Reboot app** (or **Test Groq Connection** in the sidebar).

### Option B: Environment Variable / `.env`
Copy `.env.example` to `.env` and set:
```env
GROQ_API_KEY="YOUR_NEW_GROQ_API_KEY"
```

`app.py` checks `st.secrets` first (supporting direct `GROQ_API_KEY`, case-insensitive keys, and 1-level TOML sections), falls back to `os.getenv("GROQ_API_KEY")`, and verifies live connectivity with `openai/gpt-oss-20b` before displaying **API Connected**.

---

## 10. How to Run the Application

```bash
streamlit run app.py
```
If `streamlit` is not on your Windows `PATH`, run:
```bash
python -m streamlit run app.py
```
Then open your browser at: **http://localhost:8501**

---

## 11. AI Workflow

```text
CSV Upload → Data Validation → Groq Categorisation → Pandas Financial Calculations → Groq Budget Advice → Dashboard → CSV Download
```

1. **CSV Upload & Data Validation:** Validates columns, dates, and numbers; flags missing descriptions/payment modes without dropping rows.
2. **Groq Categorisation:** Sends only `{id, description}` of blank rows to Groq; validates JSON against the 6 allowed categories; preserves existing categories.
3. **Pandas Financial Calculations:** Computes gross spending, refunds, net spending, budget gap, utilisation %, averages, and breakdowns deterministically.
4. **Groq Budget Advice:** Passes verified Pandas figures to Groq to generate 3 saving opportunities and a ≤ 120-word friendly summary.
5. **Dashboard & CSV Download:** Visualises metrics/charts and exports `categorised_expenses.csv`.

---

## 12. Groq Model Used

- **Model ID:** `openai/gpt-oss-20b` (via the official `groq` Python SDK).

---

## 13. Screenshots

> Replace the placeholders below with screenshots captured after running locally with your `GROQ_API_KEY`:

- `[Screenshot Placeholder 1: Dark Navy Dashboard Header, KPI Cards & Budget Progress Bar]`
- `[Screenshot Placeholder 2: Interactive Plotly Category Donut Chart & Payment Mode Bar Chart]`
- `[Screenshot Placeholder 3: AI Expense Categorisation & Manual Review Table]`
- `[Screenshot Placeholder 4: Three Saving Opportunities & Friendly Budget Summary]`

---

## 14. Testing Results

All **13 test cases**—including CSV validation, invalid/empty/missing-column handling, refund subtraction, exact/overspent budget checks, error handling, Plotly charts, CSV download, Streamlit `AppTest` UI verification, local HTTP health checks, and **live `openai/gpt-oss-20b` API execution** (86/86 blank rows categorised, 3 saving opportunities, and an 86-word friendly budget summary)—executed and passed. Full results are documented in [test-log.md](test-log.md).

---

## 15. Prompt Improvement and Re-Test

- **Weakness Identified (v1 Saving Opportunities Prompt):** Live testing showed `openai/gpt-oss-20b` mislabelled category `"share_percent"` of gross spending (`25.49%` Food, `14.85%` Travel) as `"% of the total budget"`.
- **Single Instruction Added (v2):** Added **Rule 6** to `SAVINGS_SYSTEM_PROMPT` clarifying that `"share_percent"` is a share of total gross spending (not monthly budget) and must be cited as `"% of total spending"`.
- **Re-Test Result:** Live re-testing confirmed all three recommendations accurately reported `"25.49% of total spending"`, `"21.23% of total spending"`, and `"14.85% of total spending"` with exact Pandas rupee amounts. See [test-log.md](test-log.md) for the complete log.

---

## 16. Responsible AI Checks

- **Synthetic Data Only:** No real personal financial data, bank account numbers, or UPI IDs are collected or stored.
- **Data Minimisation:** Only row IDs and descriptions are sent for categorisation; never the full CSV.
- **Strict Output Validation:** Malformed JSON, unknown IDs, and unrecognised categories are rejected; existing valid categories are never overwritten.
- **Zero AI Math:** Pandas performs 100% of financial calculations; AI cannot invent or alter totals.
- **Advisory Disclaimer:** Clearly states that AI suggestions are general educational budgeting guidance, not professional financial advice.

---

## 17. Streamlit Community Cloud Deployment Instructions

1. Push this project to a **public GitHub repository** (verify `.streamlit/secrets.toml` and `.env` are NOT committed).
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`).
4. Open **App Settings → Secrets** and add:
   ```toml
   GROQ_API_KEY = "YOUR_NEW_GROQ_API_KEY"
   ```
5. Click **Deploy** and wait for dependencies from `requirements.txt` to install.

---

## 18. Live Application Link

- **Live App URL:** https://lokeshwaran-rp-expense-budget-advisor-ai-app-yvw3r7.streamlit.app/
- **GitHub Repository:** https://github.com/lokeshwaran-rp/Expense-Budget-Advisor-AI
