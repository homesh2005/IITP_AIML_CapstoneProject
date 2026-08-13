import sqlite3
import requests
import pandas as pd
from bs4 import BeautifulSoup

BASE_URL = "https://books.toscrape.com/"

response = requests.get(BASE_URL)
response.encoding = "utf-8"

soup = BeautifulSoup(response.text, "html.parser")


categories = soup.select(".side_categories ul li ul li a")[:4]

books_data = []

for category in categories:

    category_name = category.get_text(strip=True)
    category_url = BASE_URL + category["href"]

    print(f"\nScraping Category: {category_name}")

    category_response = requests.get(category_url)
    category_response.encoding = "utf-8"

    category_soup = BeautifulSoup(category_response.text, "html.parser")

    books = category_soup.select("article.product_pod")

    print(f"Books Found: {len(books)}")

    for book in books:

        title = book.h3.a["title"]

        price = book.select_one(".price_color").get_text(strip=True)

        rating = book.p["class"][1]

        availability = book.select_one(".availability").get_text(strip=True)

        books_data.append({
            "title": title,
            "price": price,
            "star_rating": rating,
            "availability": availability,
            "category": category_name
        })

df = pd.DataFrame(books_data)

# ----------------------------
# Data Cleaning
# ----------------------------

df["price_gbp"] = df["price"].str.replace("£", "", regex=False).astype(float)


rating_map = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}

df["rating"] = df["star_rating"].map(rating_map)


df["in_stock"] = df["availability"].str.contains("In stock")


GBP_TO_INR = 105.50
df["price_inr"] = (df["price_gbp"] * GBP_TO_INR).round(2)

print("\nTotal Books Collected:", len(df))

print("\nFirst 5 Rows\n")

print(df[[
    "title",
    "price_gbp",
    "rating",
    "in_stock",
    "price_inr",
    "category"
]].head())

# ----------------------------
# Create SQLite Database
# ----------------------------

conn = sqlite3.connect("data_pipeline/bookstore.db")
cursor = conn.cursor()


cursor.execute("""
CREATE TABLE IF NOT EXISTS categories (
    category_id INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT UNIQUE
)
""")


cursor.execute("""
CREATE TABLE IF NOT EXISTS books (
    book_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT,
    price_gbp REAL,
    price_inr REAL,
    rating INTEGER,
    in_stock INTEGER,
    category_id INTEGER,
    FOREIGN KEY (category_id) REFERENCES categories(category_id)
)
""")

cursor.execute("DELETE FROM books")
cursor.execute("DELETE FROM categories")
conn.commit()


for category in df["category"].unique():
    cursor.execute(
        "INSERT OR IGNORE INTO categories (category_name) VALUES (?)",
        (category,)
    )

conn.commit()



for _, row in df.iterrows():

    cursor.execute(
        "SELECT category_id FROM categories WHERE category_name=?",
        (row["category"],)
    )

    category_id = cursor.fetchone()[0]

    cursor.execute("""
    INSERT INTO books
    (title, price_gbp, price_inr, rating, in_stock, category_id)
    VALUES (?, ?, ?, ?, ?, ?)
    """,
    (
        row["title"],
        row["price_gbp"],
        row["price_inr"],
        row["rating"],
        int(row["in_stock"]),
        category_id
    ))

conn.commit()

print("\nDatabase created successfully!")


print("\nQuery 1: Books with Rating = 5")

query1 = """
SELECT title, rating
FROM books
WHERE rating = 5;
"""

for row in cursor.execute(query1):
    print(row)


print("\nQuery 2: Top 5 Most Expensive Books")

query2 = """
SELECT title, price_gbp
FROM books
ORDER BY price_gbp DESC
LIMIT 5;
"""

for row in cursor.execute(query2):
    print(row)


print("\nQuery 3: Categories")

query3 = """
SELECT DISTINCT category_name
FROM categories;
"""

for row in cursor.execute(query3):
    print(row)


print("\nQuery 4: Books Between £20 and £40")

query4 = """
SELECT title, price_gbp
FROM books
WHERE price_gbp BETWEEN 20 AND 40;
"""

for row in cursor.execute(query4):
    print(row)


print("\nQuery 5: Travel and Mystery Books")

query5 = """
SELECT b.title, c.category_name
FROM books b
JOIN categories c
ON b.category_id = c.category_id
WHERE c.category_name IN ('Travel','Mystery');
"""

for row in cursor.execute(query5):
    print(row)


print("\nQuery 6: Books with Category")

query6 = """
SELECT
b.title,
b.rating,
c.category_name
FROM books b
JOIN categories c
ON b.category_id = c.category_id
ORDER BY c.category_name;
"""

for row in cursor.execute(query6):
    print(row)


print("\nReading SQL Query 2 into DataFrame...")

df_sql1 = pd.read_sql(query2, conn)
print(df_sql1)

print("\nReading SQL Query 6 into DataFrame...")

df_sql2 = pd.read_sql(query6, conn)
print(df_sql2)

print("\nRecreating JOIN using pandas merge...")

books_df = pd.read_sql("SELECT * FROM books", conn)
categories_df = pd.read_sql("SELECT * FROM categories", conn)

merged_df = pd.merge(
    books_df,
    categories_df,
    on="category_id"
)

print(merged_df[["title", "rating", "category_name"]])

conn.close()