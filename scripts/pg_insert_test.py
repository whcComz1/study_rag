import psycopg2
from psycopg2.extras import execute_values


DB_CONFIG = {
    "host": "192.168.100.128",
    "port": 5432,
    "dbname": "study_rag",
    "user": "raguser",
    "password": "ragpass",
}


def get_connection():
    return psycopg2.connect(
        host=DB_CONFIG["host"],
        port=DB_CONFIG["port"],
        dbname=DB_CONFIG["dbname"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
    )


def insert_document(conn, filename: str, source_type: str, category: str, title: str, file_path: str) -> int:
    sql = """
    INSERT INTO documents (filename, source_type, category, title, file_path)
    VALUES (%s, %s, %s, %s, %s)
    RETURNING id;
    """
    with conn.cursor() as cur:
        cur.execute(sql, (filename, source_type, category, title, file_path))
        doc_id = cur.fetchone()[0]
    return doc_id


def insert_chunks(conn, chunks_data: list[tuple]) -> list[int]:
    """
    chunks_data item format:
    (doc_id, chunk_index, text, page_no, section_title, milvus_chunk_id)
    """
    sql = """
    INSERT INTO chunks (doc_id, chunk_index, text, page_no, section_title, milvus_chunk_id)
    VALUES %s
    RETURNING id;
    """
    with conn.cursor() as cur:
        execute_values(cur, sql, chunks_data)
        rows = cur.fetchall()
        chunk_ids = [row[0] for row in rows]
    return chunk_ids


def main():
    conn = None
    try:
        print("Connecting to PostgreSQL...")
        conn = get_connection()
        conn.autocommit = False

        print("Inserting document...")
        doc_id = insert_document(
            conn=conn,
            filename="动态SQL.md",
            source_type="md",
            category="java_notes",
            title="动态SQL",
            file_path=r"D:\AHU\笔记\java\动态SQL.md",
        )
        print(f"Inserted document id: {doc_id}")

        print("Inserting chunks...")
        chunks = [
            (
                doc_id,
                0,
                "动态 SQL 是指根据条件动态拼接 SQL 语句，常用于 MyBatis 中的 if、choose、where、set、foreach 等标签。",
                1,
                "动态SQL概念",
                None,
            ),
            (
                doc_id,
                1,
                "在 MyBatis 中，<if> 用于条件判断，<where> 可以自动处理多余的 and 或 or，<foreach> 常用于拼接 in 查询。",
                1,
                "常见标签",
                None,
            ),
        ]
        chunk_ids = insert_chunks(conn, chunks)
        print(f"Inserted chunk ids: {chunk_ids}")

        conn.commit()
        print("PostgreSQL insert test success.")

    except Exception as e:
        if conn:
            conn.rollback()
        print("Error:", e)
        raise
    finally:
        if conn:
            conn.close()
            print("Connection closed.")


if __name__ == "__main__":
    main()