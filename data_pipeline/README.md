# Data Pipeline

## Overview

This module scrapes book data from Books to Scrape, cleans the data, converts prices into INR, stores the cleaned data in SQLite, and performs SQL and Pandas analysis.

---

## Dataset

Source:

http://books.toscrape.com/

The dataset contains more than 60 books collected from multiple categories.

---

## Data Cleaning

The following cleaning steps were performed:

- Removed currency symbol (£)
- Converted price into float
- Converted star rating into integer (1–5)
- Converted availability into boolean values
- Converted GBP price into INR

### Missing Value Handling

Rows with invalid or missing values were removed to maintain data quality and ensure reliable analysis.

---

## Currency Conversion

The project uses the required fixed conversion rate:

**1 GBP = 105.50 INR**

---

## Database

SQLite database contains two normalized tables:

- Categories
- Books

These tables are connected using a Primary Key and Foreign Key relationship.

---

## SQL Operations

The project demonstrates:

- SELECT
- WHERE
- ORDER BY
- LIMIT
- DISTINCT
- BETWEEN / IN
- JOIN

---

## Run

```bash
python 01_scrape.py
python 02_clean.py
python 03_database.py
python 04_sql_queries.py
```

---

## Technologies

- Python
- BeautifulSoup
- Requests
- SQLite
- Pandas