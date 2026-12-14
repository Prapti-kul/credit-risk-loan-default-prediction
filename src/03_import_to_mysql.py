
import csv
import os
import mysql.connector
from dotenv import load_dotenv

# Project configuration
load_dotenv()

CSV_FILE = "data/raw/credit_risk_dataset.csv"
BATCH_SIZE = 1000

COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_status",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length"
]

connection = None

try:
    print("Starting CSV import...")

    # Check CSV file
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"CSV not found: {CSV_FILE}")

    connection = mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", 3306)),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )

    cursor = connection.cursor()

    # Verify staging table is empty
    cursor.execute(
        "SELECT COUNT(*) FROM loan_applications_staging"
    )
    existing_records = cursor.fetchone()[0]

    if existing_records != 0:
        raise ValueError(
            f"Staging table is not empty: {existing_records} records. "
            "Import stopped to prevent duplicates."
        )

    placeholders = ", ".join(["%s"] * len(COLUMNS))
    column_names = ", ".join(f"`{column}`" for column in COLUMNS)

    insert_query = f"""
        INSERT INTO loan_applications_staging
        ({column_names})
        VALUES ({placeholders})
    """

    total_imported = 0
    batch = []

    # Read CSV and import in batches
    with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != COLUMNS:
            raise ValueError(
                f"Unexpected CSV columns: {reader.fieldnames}"
            )

        for row in reader:
            values = tuple(
                row[column].strip() if row[column].strip() != "" else None
                for column in COLUMNS
            )

            batch.append(values)

            if len(batch) == BATCH_SIZE:
                cursor.executemany(insert_query, batch)
                total_imported += len(batch)
                batch.clear()

                print(f"Processed {total_imported} records...")

        # Insert remaining records
        if batch:
            cursor.executemany(insert_query, batch)
            total_imported += len(batch)

    # Commit only after the complete import
    connection.commit()

    print("\nCSV import completed successfully!")
    print("Records processed:", total_imported)

    # Verify imported records
    cursor.execute(
        "SELECT COUNT(*) FROM loan_applications_staging"
    )
    database_count = cursor.fetchone()[0]

    print("Records in staging table:", database_count)

    if database_count != total_imported:
        raise ValueError("Imported record count does not match!")

    print("Import verification successful!")

except Exception as error:
    if connection is not None and connection.is_connected():
        connection.rollback()

    print("\nImport failed:", error)
    print("Database changes were rolled back.")

finally:
    if connection is not None and connection.is_connected():
        cursor.close()
        connection.close()
        print("MySQL connection closed.")
