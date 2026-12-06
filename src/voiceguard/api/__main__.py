"""Localhost-bound Uvicorn entrypoint (`python -m voiceguard.api`)."""

from __future__ import annotations

import uvicorn

from voiceguard.api.app import create_app
from voiceguard.config import Settings


def main() -> None:
    settings = Settings.from_env()
    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,
    )


if __name__ == "__main__":
    main()
