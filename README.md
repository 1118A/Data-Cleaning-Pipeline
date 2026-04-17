# DataOps Cleaner 🗂️

An enterprise-grade **Streamlit** data cleaning web application with an automated pipeline.

## Features
- 📤 Upload CSV / Excel datasets
- 📊 **Data Overview** — missing values, column types, descriptive stats, outlier analysis
- ✨ **Cleaning Pipeline** — missing-value imputation, type coercion, duplicate removal, outlier filtering, column standardisation
- ⬇️ Export cleaned dataset as CSV

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

| File | Description |
|------|-------------|
| `app.py` | Streamlit UI application |
| `data_cleaning_pipeline.py` | Automated cleaning pipeline |
| `requirements.txt` | Python dependencies |
