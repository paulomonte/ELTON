"""Testes unitários da camada Model (FTP RAIS) e da camada de configuração."""

from __future__ import annotations

import ftplib
from pathlib import Path
from typing import Callable

import pytest

from src.models.data_model import DataModel
from src.models.rais_ftp_model import (
    RaisDownloadError,
    RaisFTPModel,
    RaisIntegrityError,
)
from src.utils.config import FTPConfig, load_config


class FakeFTP:
    """Dublê de ftplib.FTP para testar download, integridade e retries sem rede."""

    def __init__(
        self,
        payload: bytes = b"7z-fake-rais-pb2017-content",
        reported_size: int | None = None,
        connect_error: Exception | None = None,
        retr_error: Exception | None = None,
        partial_bytes_before_error: bytes = b"",
    ) -> None:
        self.payload = payload
        self.reported_size = len(payload) if reported_size is None else reported_size
        self.connect_error = connect_error
        self.retr_error = retr_error
        self.partial_bytes_before_error = partial_bytes_before_error

        self.connected_to: tuple[str, int, int] | None = None
        self.logged_in_as: tuple[str, str] | None = None
        self.passive_mode: bool | None = None
        self.current_dir: str | None = None
        self.quit_called = False
        self.closed = False

    def connect(self, host: str = "", port: int = 21, timeout: int = 60) -> str:
        if self.connect_error is not None:
            raise self.connect_error
        self.connected_to = (host, port, timeout)
        return "220 Fake FTP Ready"

    def login(self, user: str = "anonymous", passwd: str = "") -> str:
        self.logged_in_as = (user, passwd)
        return "230 Login successful"

    def set_pasv(self, val: bool) -> None:
        self.passive_mode = val

    def cwd(self, dirname: str) -> str:
        self.current_dir = dirname
        return "250 Directory changed"

    def voidcmd(self, cmd: str) -> str:
        return f"200 {cmd} OK"

    def size(self, filename: str) -> int | None:
        return self.reported_size

    def retrbinary(
        self,
        cmd: str,
        callback: Callable[[bytes], None],
        blocksize: int = 8192,
    ) -> str:
        if self.retr_error is not None:
            if self.partial_bytes_before_error:
                callback(self.partial_bytes_before_error)
            raise self.retr_error

        for offset in range(0, len(self.payload), blocksize):
            callback(self.payload[offset : offset + blocksize])
        return "226 Transfer complete"

    def quit(self) -> str:
        self.quit_called = True
        return "221 Goodbye"

    def close(self) -> None:
        self.closed = True


def _make_ftp_config(**overrides: object) -> FTPConfig:
    params: dict[str, object] = {
        "host": "ftp.mtps.gov.br",
        "port": 21,
        "username": "anonymous",
        "password": "",
        "remote_dir": "/pdet/microdados/RAIS/2017/",
        "filename": "PB2017.7z",
        "passive_mode": True,
        "timeout_seconds": 30,
        "max_retries": 3,
        "retry_backoff_seconds": 2.0,
        "chunk_size_bytes": 8,
        "force_download": False,
    }
    params.update(overrides)
    return FTPConfig(**params)  # type: ignore[arg-type]


def test_load_config_defaults_and_env_overrides() -> None:
    default_cfg = load_config(environ={})
    assert default_cfg.ftp.host == "ftp.mtps.gov.br"
    assert default_cfg.ftp.remote_dir == "/pdet/microdados/RAIS/2017/"
    assert default_cfg.ftp.filename == "PB2017.7z"
    assert default_cfg.paths.raw_data_dir.parts[-2:] == ("data", "raw")

    custom_cfg = load_config(
        environ={
            "RAIS_FTP_MAX_RETRIES": "5",
            "RAIS_FTP_TIMEOUT_SECONDS": "120",
            "RAIS_FORCE_DOWNLOAD": "true",
            "RAIS_LOG_LEVEL": "debug",
        }
    )
    assert custom_cfg.ftp.max_retries == 5
    assert custom_cfg.ftp.timeout_seconds == 120
    assert custom_cfg.ftp.force_download is True
    assert custom_cfg.log_level == "DEBUG"


def test_download_success_creates_file_and_cleans_part(tmp_path: Path) -> None:
    payload = b"0123456789abcdefPB2017"
    fake_ftp = FakeFTP(payload=payload)
    progress_events: list[tuple[int, int | None]] = []

    ftp_model = RaisFTPModel(
        ftp_config=_make_ftp_config(),
        ftp_factory=lambda: fake_ftp,  # type: ignore[return-value]
        sleep_fn=lambda _: None,
    )
    data_model = DataModel(ftp_config=_make_ftp_config(), ftp_model=ftp_model)

    result = data_model.download_rais_file(
        destination_dir=tmp_path,
        on_progress=lambda downloaded, total: progress_events.append(
            (downloaded, total)
        ),
    )

    expected_file = tmp_path / "PB2017.7z"
    assert result.success is True
    assert result.skipped is False
    assert result.attempts == 1
    assert result.file_path == expected_file
    assert result.bytes_downloaded == len(payload)
    assert result.expected_bytes == len(payload)
    assert expected_file.read_bytes() == payload
    assert not (tmp_path / "PB2017.7z.part").exists()
    assert fake_ftp.connected_to == ("ftp.mtps.gov.br", 21, 30)
    assert fake_ftp.logged_in_as == ("anonymous", "")
    assert fake_ftp.passive_mode is True
    assert fake_ftp.current_dir == "/pdet/microdados/RAIS/2017/"
    assert fake_ftp.quit_called is True
    assert progress_events[-1] == (len(payload), len(payload))


def test_download_retries_on_transient_errors_with_exponential_backoff(
    tmp_path: Path,
) -> None:
    payload = b"conteudo-rais-pb2017"
    attempts_queue = iter(
        [
            FakeFTP(connect_error=ftplib.error_temp("421 Too many connections")),
            FakeFTP(
                retr_error=TimeoutError("Timed out mid-transfer"),
                partial_bytes_before_error=b"partial",
            ),
            FakeFTP(payload=payload),
        ]
    )
    sleep_delays: list[float] = []

    model = RaisFTPModel(
        ftp_config=_make_ftp_config(max_retries=3, retry_backoff_seconds=2.0),
        ftp_factory=lambda: next(attempts_queue),  # type: ignore[return-value]
        sleep_fn=sleep_delays.append,
    )

    result = model.download_file(destination_dir=tmp_path)

    assert result.success is True
    assert result.attempts == 3
    assert sleep_delays == [2.0, 4.0]
    assert (tmp_path / "PB2017.7z").read_bytes() == payload
    assert not (tmp_path / "PB2017.7z.part").exists()


def test_download_raises_after_exhausting_retries_without_corrupt_file(
    tmp_path: Path,
) -> None:
    sleep_delays: list[float] = []

    def failing_factory() -> FakeFTP:
        return FakeFTP(
            retr_error=ConnectionResetError("Connection reset by peer"),
            partial_bytes_before_error=b"corrupt-partial",
        )

    model = RaisFTPModel(
        ftp_config=_make_ftp_config(max_retries=3, retry_backoff_seconds=1.5),
        ftp_factory=failing_factory,  # type: ignore[arg-type]
        sleep_fn=sleep_delays.append,
    )

    with pytest.raises(RaisDownloadError, match="após 3 tentativa"):
        model.download_file(destination_dir=tmp_path)

    assert sleep_delays == [1.5, 3.0]
    assert not (tmp_path / "PB2017.7z").exists()
    assert not (tmp_path / "PB2017.7z.part").exists()


def test_download_fails_on_size_mismatch_integrity_error(tmp_path: Path) -> None:
    model = RaisFTPModel(
        ftp_config=_make_ftp_config(max_retries=2, retry_backoff_seconds=0.5),
        ftp_factory=lambda: FakeFTP(payload=b"short", reported_size=999),  # type: ignore[return-value]
        sleep_fn=lambda _: None,
    )

    with pytest.raises(RaisDownloadError) as exc_info:
        model.download_file(destination_dir=tmp_path)

    assert isinstance(exc_info.value.__cause__, RaisIntegrityError)
    assert not (tmp_path / "PB2017.7z").exists()
    assert not (tmp_path / "PB2017.7z.part").exists()


def test_download_skips_existing_file_unless_forced(tmp_path: Path) -> None:
    existing_file = tmp_path / "PB2017.7z"
    existing_file.write_bytes(b"dados-antigos")
    factory_called = False

    def tracked_factory() -> FakeFTP:
        nonlocal factory_called
        factory_called = True
        return FakeFTP(payload=b"dados-novos-atualizados")

    model = RaisFTPModel(
        ftp_config=_make_ftp_config(force_download=False),
        ftp_factory=tracked_factory,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )

    skipped_result = model.download_file(destination_dir=tmp_path)
    assert skipped_result.success is True
    assert skipped_result.skipped is True
    assert skipped_result.attempts == 0
    assert factory_called is False
    assert existing_file.read_bytes() == b"dados-antigos"

    forced_result = model.download_file(destination_dir=tmp_path, force_download=True)
    assert forced_result.success is True
    assert forced_result.skipped is False
    assert forced_result.attempts == 1
    assert factory_called is True
    assert existing_file.read_bytes() == b"dados-novos-atualizados"
