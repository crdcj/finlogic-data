import sys
import time
import traceback
from collections.abc import Callable

from src import p1_cvm as p1
from src import p2_financials as p2
from src import p3_b3 as p3


def update_financials() -> None:
    p1.run()
    p2.run()


def run_all(steps: dict[str, Callable[[], None]]) -> list[str]:
    """Run every step, even if a previous one fails, and return the failed ones."""
    failed = []
    for name, step in steps.items():
        print(f"{name} starting")
        start = time.time()
        try:
            step()
        except Exception:
            traceback.print_exc()
            failed.append(name)
        print(f"{name} took {time.time() - start:.2f} seconds")
    return failed


def main() -> None:
    print("Starting FinLogic data update")
    # CVM and B3 are independent: a failure in one can't hold back the other.
    failed = run_all({"financials (CVM)": update_financials, "trades (B3)": p3.run})
    if failed:
        sys.exit(f"Not updated: {', '.join(failed)}")
    print("FinLogic data update complete")


if __name__ == "__main__":
    main()
