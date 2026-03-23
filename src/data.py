"""Databricks SQL connection and query execution."""

from __future__ import annotations

import os

import pandas as pd
from databricks import sql as databricks_sql
from dotenv import load_dotenv


def get_connection(env_file: str = ".env") -> databricks_sql.Connection:
    """Create a Databricks SQL connection using credentials from *env_file*.

    Reads ``DATABRICKS_TOKEN``, ``DATABRICKS_HOST``, and
    ``DATABRICKS_HTTP_PATH`` from the specified dotenv file and returns a
    ``databricks-sql-connector`` Connection.
    """
    load_dotenv(env_file)
    return databricks_sql.connect(
        server_hostname=os.getenv("DATABRICKS_HOST"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN"),
    )


def run_sql(query: str, connection: databricks_sql.Connection | None = None) -> pd.DataFrame:
    """Execute a SQL query against Databricks and return a DataFrame.

    If *connection* is ``None``, one is created via :func:`get_connection`.
    The cursor is always closed after the query completes.
    """
    close_after = False
    if connection is None:
        connection = get_connection()
        close_after = True
    try:
        with connection.cursor() as cursor:
            cursor.execute(query)
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
        return pd.DataFrame(rows, columns=columns)
    finally:
        if close_after:
            connection.close()
