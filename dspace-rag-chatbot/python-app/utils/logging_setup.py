import logging
import sys
from __future__ import annotations
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Optional

_DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


class _SizeAndTimedRotatingFileHandler(TimedRotatingFileHandler):
    def __init__(
        self,
        filename: str,
        *,
        max_bytes: int,
        backup_count: int,
        when: str = "midnight",
        interval: int = 1,
        encoding: str = "utf-8",
    ) -> None:
        super().__init__(
            filename,
            when=when,
            interval=interval,
            backupCount=backup_count,
            encoding=encoding,
        )
        self.maxBytes = max_bytes

    def shouldRollover(self, record: logging.LogRecord) -> bool:
        if self.maxBytes > 0:
            if self.stream is None:
                self.stream = self._open()
            msg = f"{self.format(record)}\n"
            self.stream.seek(0, 2)
            if self.stream.tell() + len(msg) >= self.maxBytes:
                return 1
        return super().shouldRollover(record)


def configure_logging(
    level: str = "INFO",
    *,
    debug: bool = False,
    log_file: str = "./logs/rag-chatbot.log",
    log_max_bytes: int = 10_485_760,
    log_backup_count: int = 7,
    fmt: Optional[str] = None,
) -> None:
    numeric_level = (
        level
        if isinstance(level, int)
        else logging.getLevelName(level.upper())
    )
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    formatter = logging.Formatter(
        fmt or _DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT
    )

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    if debug:
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)
    else:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = _SizeAndTimedRotatingFileHandler(
            str(log_path),
            max_bytes=log_max_bytes,
            backup_count=log_backup_count,
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    root.setLevel(numeric_level)

    if not debug:
        logging.getLogger(__name__).info("Logging to file: %s", log_path.resolve())
