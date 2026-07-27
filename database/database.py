import sqlite3
import os


DATABASE_PATH = "database/medical_history.db"


def get_connection():

    os.makedirs("database", exist_ok=True)

    conn = sqlite3.connect(DATABASE_PATH)

    return conn


def create_table():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            image_name TEXT,

            prediction TEXT,

            confidence REAL,

            report TEXT,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        )
    """)

    conn.commit()

    conn.close()


def save_prediction(
        image_name,
        prediction,
        confidence,
        report
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO history
        (
            image_name,
            prediction,
            confidence,
            report
        )
        VALUES (?, ?, ?, ?)
    """,
    (
        image_name,
        prediction,
        confidence,
        report
    ))

    conn.commit()

    conn.close()


def get_history():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM history
        ORDER BY created_at DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows


if __name__ == "__main__":

    create_table()

    print("Database Created Successfully.")