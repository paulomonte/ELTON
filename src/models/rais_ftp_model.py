"""Camada Model: cliente FTP resiliente para coleta dos microdados oficiais da RAIS."""

from __future__ import annotations

import ftplib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.utils.config import FTPConfig
from src.utils.logger import get_logger

ProgressCallback = Callable[[int, int | None], None]


class RaisDownloadError(Exception):
    """Erro levantado quando o download dos dados da RAIS falha definitivamente."""


class RaisIntegrityError(RaisDownloadError):
    """Erro levantado quando o arquivo baixado falha na verificação de integridade."""


@dataclass(frozen=True)
class DownloadResult:
    """Resultado estruturado da operação de download na camada Model."""

    success: bool
    file_path: Path
    bytes_downloaded: int
    expected_bytes: int | None
    attempts: int
    elapsed_seconds: float
    skipped: bool = False
    error_message: str | None = None


class RaisFTPModel:
    """Isola toda a lógica de conexão, download, integridade e retries do FTP da RAIS."""

    _RETRIABLE_ERRORS = (
        RaisIntegrityError,
        *ftplib.all_errors,
        TimeoutError,
        ConnectionError,
        OSError,
        EOFError,
    )

    def __init__(
        self,
        ftp_config: FTPConfig,
        ftp_factory: Callable[[], ftplib.FTP] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._config = ftp_config
        self._ftp_factory = ftp_factory or ftplib.FTP
        self._sleep = sleep_fn or time.sleep
        self._logger = get_logger(self.__class__.__name__)

    @property
    def config(self) -> FTPConfig:
        """Retorna a configuração FTP associada ao Model."""
        return self._config

    def download_file(
        self,
        destination_dir: Path,
        force_download: bool | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> DownloadResult:
        """Baixa o arquivo configurado do FTP da RAIS para destination_dir com retries."""
        started_at = time.monotonic()
        force = self._config.force_download if force_download is None else force_download

        destination_dir.mkdir(parents=True, exist_ok=True)
        destination_path = destination_dir / self._config.filename
        temp_path = destination_dir / f"{self._config.filename}.part"

        if not force and destination_path.exists():
            existing_size = destination_path.stat().st_size
            if existing_size > 0:
                self._logger.info(
                    "Arquivo já existe em %s (%d bytes). Pulando download.",
                    destination_path,
                    existing_size,
                )
                return DownloadResult(
                    success=True,
                    file_path=destination_path,
                    bytes_downloaded=existing_size,
                    expected_bytes=existing_size,
                    attempts=0,
                    elapsed_seconds=time.monotonic() - started_at,
                    skipped=True,
                )

        last_error: Exception | None = None

        for attempt in range(1, self._config.max_retries + 1):
            self._logger.info(
                "Tentativa %d/%d: conectando a %s:%d para baixar %s",
                attempt,
                self._config.max_retries,
                self._config.host,
                self._config.port,
                self._config.remote_path,
            )
            try:
                bytes_downloaded, expected_bytes = self._download_once(
                    temp_path=temp_path,
                    on_progress=on_progress,
                )
                os.replace(temp_path, destination_path)
                elapsed = time.monotonic() - started_at
                self._logger.info(
                    "Download concluído com sucesso em %s (%d bytes, %.2fs).",
                    destination_path,
                    bytes_downloaded,
                    elapsed,
                )
                return DownloadResult(
                    success=True,
                    file_path=destination_path,
                    bytes_downloaded=bytes_downloaded,
                    expected_bytes=expected_bytes,
                    attempts=attempt,
                    elapsed_seconds=elapsed,
                    skipped=False,
                )
            except self._RETRIABLE_ERRORS as exc:
                last_error = exc
                self._cleanup_temp_file(temp_path)
                self._logger.warning(
                    "Falha na tentativa %d/%d ao baixar %s: %s",
                    attempt,
                    self._config.max_retries,
                    self._config.filename,
                    exc,
                )
                if attempt < self._config.max_retries:
                    delay = self._config.retry_backoff_seconds * (2 ** (attempt - 1))
                    self._logger.info(
                        "Aguardando %.2fs antes da próxima tentativa...",
                        delay,
                    )
                    self._sleep(delay)

        raise RaisDownloadError(
            f"Falha ao baixar '{self._config.filename}' de "
            f"{self._config.host}{self._config.remote_path} após "
            f"{self._config.max_retries} tentativa(s): {last_error}"
        ) from last_error

    def _download_once(
        self,
        temp_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[int, int | None]:
        """Executa uma única tentativa de conexão e transferência FTP em streaming."""
        ftp: ftplib.FTP | None = None
        bytes_downloaded = 0

        try:
            ftp = self._ftp_factory()
            ftp.connect(
                host=self._config.host,
                port=self._config.port,
                timeout=self._config.timeout_seconds,
            )
            ftp.login(user=self._config.username, passwd=self._config.password)
            ftp.set_pasv(self._config.passive_mode)
            ftp.cwd(self._config.remote_dir)

            expected_bytes = self._get_remote_size(ftp, self._config.filename)

            with temp_path.open("wb") as file_handle:
                def _write_chunk(chunk: bytes) -> None:
                    nonlocal bytes_downloaded
                    file_handle.write(chunk)
                    bytes_downloaded += len(chunk)
                    if on_progress is not None:
                        on_progress(bytes_downloaded, expected_bytes)

                ftp.retrbinary(
                    f"RETR {self._config.filename}",
                    _write_chunk,
                    blocksize=self._config.chunk_size_bytes,
                )

            if bytes_downloaded <= 0:
                raise RaisIntegrityError(
                    f"O arquivo '{self._config.filename}' foi baixado vazio (0 bytes)."
                )

            if expected_bytes is not None and bytes_downloaded != expected_bytes:
                raise RaisIntegrityError(
                    f"Tamanho divergente para '{self._config.filename}': "
                    f"esperado {expected_bytes} bytes, recebido {bytes_downloaded} bytes."
                )

            return bytes_downloaded, expected_bytes
        finally:
            self._safe_close(ftp)

    def _get_remote_size(self, ftp: ftplib.FTP, filename: str) -> int | None:
        """Obtém o tamanho do arquivo remoto em modo binário, quando suportado."""
        try:
            ftp.voidcmd("TYPE I")
        except ftplib.all_errors as exc:
            self._logger.debug("Não foi possível definir TYPE I antes de SIZE: %s", exc)

        try:
            size = ftp.size(filename)
            return size if size is not None and size >= 0 else None
        except ftplib.all_errors as exc:
            self._logger.debug(
                "Servidor FTP não retornou SIZE para '%s': %s", filename, exc
            )
            return None

    def _safe_close(self, ftp: ftplib.FTP | None) -> None:
        """Encerra a conexão FTP sem mascarar exceções originais."""
        if ftp is None:
            return
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass

    def _cleanup_temp_file(self, temp_path: Path) -> None:
        """Remove arquivo temporário parcial em caso de falha na transferência."""
        if not temp_path.exists():
            return
        try:
            temp_path.unlink()
        except OSError as exc:
            self._logger.warning(
                "Não foi possível remover arquivo temporário %s: %s",
                temp_path,
                exc,
            )
