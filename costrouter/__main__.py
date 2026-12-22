"""python -m costrouter serve | demo | key"""

import os
import secrets
import sys

from .api import DEMO_KEY, hash_key


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if command == "key":
        key = "cr-" + secrets.token_urlsafe(32)
        print(f"key (for the team, not stored here): {key}")
        print(f"key_sha256 (for gateway.yaml):       {hash_key(key)}")
        return
    if command not in ("serve", "demo"):
        sys.exit(__doc__)
    if command == "demo":
        os.environ["COSTROUTER_DEMO"] = "1"
        print(f"Demo mode: simulated providers. API key: {DEMO_KEY}")
    import uvicorn

    uvicorn.run(
        "costrouter.api:create_app",
        factory=True,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
