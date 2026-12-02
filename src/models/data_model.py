"""Camada Model: fachada principal para ingestão, limpeza, EDA e econometria."""

from __future__ import annotations

from pathlib import Path

from src.models.rais_econometrics_model import (
    EconometricsResult,
    RaisEconometricsModel,
)
from src.models.rais_ftp_model import (
    DownloadResult,
    ProgressCallback,
    RaisFTPModel,
)
from src.models.rais_processing_model import (
    ProcessingResult,
    RaisProcessingModel,
)
from src.utils.config import EconometricsConfig, FTPConfig, ProcessingConfig


class DataModel:
    """Agrega as operações da camada Model seguindo a arquitetura MVC do projeto."""

    def __init__(
        self,
        ftp_config: FTPConfig,
        processing_config: ProcessingConfig | None = None,
        econometrics_config: EconometricsConfig | None = None,
        ftp_model: RaisFTPModel | None = None,
        processing_model: RaisProcessingModel | None = None,
        econometrics_model: RaisEconometricsModel | None = None,
    ) -> None:
        self._ftp_model = ftp_model or RaisFTPModel(ftp_config=ftp_config)
        self._processing_model = processing_model or RaisProcessingModel(
            processing_config=processing_config or ProcessingConfig()
        )
        self._econometrics_model = econometrics_model or RaisEconometricsModel(
            econometrics_config=econometrics_config or EconometricsConfig()
        )

    @property
    def ftp_model(self) -> RaisFTPModel:
        """Expõe o modelo especializado de ingestão FTP da RAIS."""
        return self._ftp_model

    @property
    def processing_model(self) -> RaisProcessingModel:
        """Expõe o modelo especializado de tratamento e agregações EDA da RAIS."""
        return self._processing_model

    @property
    def econometrics_model(self) -> RaisEconometricsModel:
        """Expõe o modelo especializado de estimação econométrica progressiva."""
        return self._econometrics_model

    def download_rais_file(
        self,
        destination_dir: Path,
        force_download: bool | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> DownloadResult:
        """Delega ao RaisFTPModel o download isolado do arquivo oficial da RAIS."""
        return self._ftp_model.download_file(
            destination_dir=destination_dir,
            force_download=force_download,
            on_progress=on_progress,
        )

    def process_rais_data(
        self,
        raw_input_path: Path,
        processed_dir: Path,
    ) -> ProcessingResult:
        """Delega ao RaisProcessingModel a limpeza, engenharia de atributos e EDA."""
        return self._processing_model.process_and_analyze(
            raw_input_path=raw_input_path,
            processed_dir=processed_dir,
        )

    def run_econometric_models(
        self,
        processed_csv_path: Path,
    ) -> EconometricsResult:
        """Delega ao RaisEconometricsModel a estimação progressiva M1, M2 e M3."""
        return self._econometrics_model.run_progressive_models(
            processed_csv_path=processed_csv_path
        )
