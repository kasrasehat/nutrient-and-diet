import os

import redis


def _flush_db(db_index: int, host: str, port: int, password: str | None) -> None:
    kwargs = {
        "host": host,
        "port": port,
        "db": db_index,
        "decode_responses": True,
    }
    if password:
        kwargs["password"] = password

    client = redis.Redis(**kwargs)
    client.flushdb()
    print(f"Flushed Redis DB {db_index}")


def main() -> None:
    host = os.getenv("REDIS_HOST", "localhost")
    port = int(os.getenv("REDIS_PORT", 6379))
    password = os.getenv("REDIS_PASSWORD")

    # Flush all Redis DBs used by the app, including serving-size cache (db=5)
    for db in (0, 1, 2, 3, 4, 5, 6, 7):
        try:
            _flush_db(db, host, port, password)
        except Exception as e:
            print(f"Failed to flush Redis DB {db}: {e}")


if __name__ == "__main__":
    main()


