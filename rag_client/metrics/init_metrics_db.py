import sys
from contextlib import suppress

from ..config import get_settings
from ..log import configure_logging
from . import get_repository


def main() -> None:
    """Initialize the RAG metrics storage."""
    configure_logging(get_settings().log_level)

    print("=" * 70)
    print("         INICJALIZACJA BAZY DANYCH METRYK RAG")
    print("=" * 70)

    repository = None
    try:
        repository = get_repository()

        print(f"\n[INFO] Typ storage: {repository.__class__.__name__}")

        print("\n[1/2] Testowanie polaczenia...")
        if not repository.test_connection():
            print("\n[ERROR] Nie mozna polaczyc sie z storage.")
            print("Sprawdz konfiguracje w .env")
            sys.exit(1)

        print("[OK] Polaczenie dziala")

        print("\n[2/2] Inicjalizacja schematu...")
        if not repository.initialize_schema():
            print("\n[ERROR] Nie mozna zainicjalizowac schematu.")
            sys.exit(1)

        print("[OK] Schemat zainicjalizowany")

        print("\n" + "=" * 70)
        print("         INICJALIZACJA ZAKONCZONA POMYSLNIE")
        print("=" * 70)
        print("\nMozesz teraz uruchomic:")
        print("  python -m rag_client")
        print("\nAnaliza metryk:")
        print("  python test_view_metrics_analyzer.py")
        print("=" * 70)

    except Exception as exc:
        print(f"\n[ERROR] Blad inicjalizacji: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if repository is not None:
            with suppress(Exception):
                repository.close()


if __name__ == "__main__":
    main()
