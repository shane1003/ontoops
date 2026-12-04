"""Creates the document, paragraph and CQ tables in DATABASE_URL."""

from app.config import get_app_settings
from app.schema import create_schema


def main() -> None:
    create_schema(get_app_settings().database_url)


if __name__ == "__main__":
    main()
