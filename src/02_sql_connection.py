
import os
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

load_dotenv()


def get_engine():
    database_url = URL.create(
        drivername="mysql+mysqlconnector",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME")
    )

    return create_engine(database_url)


def main():
    engine = None

    try:
        print("Connecting to MySQL...")

        engine = get_engine()

        with engine.connect() as connection:
            print("MySQL connection successful!")

            query = """
                SELECT *
                FROM loan_applications_raw;
            """

            df = pd.read_sql_query(query, connection)

        print("\nDataset successfully retrieved!")
        print("Rows:", df.shape[0])
        print("Columns:", df.shape[1])

        print("\nFirst 5 records:")
        print(df.head())

        print("\nDataset information:")
        df.info()

        output_path = "data/processed/credit_risk_from_mysql.csv"
        df.to_csv(output_path, index=False)

        print(f"\nDataset saved to: {output_path}")

    except Exception as error:
        print("Error:", error)

    finally:
        if engine:
            engine.dispose()
            print("\nMySQL connection closed.")


if __name__ == "__main__":
    main()
