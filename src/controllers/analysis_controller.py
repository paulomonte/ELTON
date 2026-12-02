"""Camada Controller: orquestração do fluxo MVC entre configuração, Model e View."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from src.models.data_model import DataModel
from src.models.rais_econometrics_model import (
    EconometricsResult,
    RaisEconometricsError,
)
from src.models.rais_ftp_model import DownloadResult, RaisDownloadError
from src.models.rais_processing_model import ProcessingResult, RaisProcessingError
from src.utils.config import AppConfig
from src.utils.logger import get_logger
from src.views.econometrics_view import EconometricsView
from src.views.exploratory_view import ExploratoryView
from src.views.report_view import ReportView


@dataclass(frozen=True)
class EdaStageResult:
    """Resultado consolidado da orquestração da Etapa 2 (tratamento + EDA)."""

    success: bool
    processing_result: ProcessingResult | None
    summary_csv_path: Path | None
    plot_paths: tuple[Path, ...]
    error_message: str | None = None


@dataclass(frozen=True)
class EconometricsStageResult:
    """Resultado consolidado da orquestração da Etapa 3 (regressões + forest plot)."""

    success: bool
    econometrics_result: EconometricsResult | None
    regression_table_path: Path | None
    coefficients_csv_path: Path | None
    forest_plot_path: Path | None
    error_message: str | None = None


class AnalysisController:
    """Coordena a execução do pipeline sem acoplar regras de negócio nem apresentação."""

    def __init__(
        self,
        config: AppConfig,
        model: DataModel,
        view: ReportView,
        exploratory_view: ExploratoryView | None = None,
        econometrics_view: EconometricsView | None = None,
    ) -> None:
        self._config = config
        self._model = model
        self._view = view
        self._exploratory_view = exploratory_view or ExploratoryView()
        self._econometrics_view = econometrics_view or EconometricsView()
        self._logger = get_logger(self.__class__.__name__)

    def run_rais_ingestion(
        self,
        force_download: bool | None = None,
    ) -> DownloadResult:
        """Orquestra a Etapa 1: baixar o arquivo da RAIS via Model e reportar via View."""
        started_at = time.monotonic()
        raw_dir = self._config.paths.raw_data_dir
        raw_dir.mkdir(parents=True, exist_ok=True)
        destination_path = raw_dir / self._config.ftp.filename

        self._view.show_download_start(
            host=self._config.ftp.host,
            remote_path=self._config.ftp.remote_path,
            destination_path=destination_path,
        )

        try:
            result = self._model.download_rais_file(
                destination_dir=raw_dir,
                force_download=force_download,
                on_progress=self._view.show_download_progress,
            )
            self._view.show_download_result(result)
            return result
        except RaisDownloadError as exc:
            self._logger.error("Falha na orquestração da ingestão RAIS: %s", exc)
            self._view.show_error(str(exc))
            return DownloadResult(
                success=False,
                file_path=destination_path,
                bytes_downloaded=0,
                expected_bytes=None,
                attempts=self._config.ftp.max_retries,
                elapsed_seconds=time.monotonic() - started_at,
                skipped=False,
                error_message=str(exc),
            )

    def run_rais_processing_and_eda(
        self,
        raw_input_path: Path | None = None,
    ) -> EdaStageResult:
        """Orquestra a Etapa 2: limpeza, salvamento em processed/ e saídas EDA em outputs/."""
        proc_cfg = self._config.processing
        input_path = raw_input_path or (
            self._config.paths.raw_data_dir / proc_cfg.raw_archive_filename
        )
        processed_dir = self._config.paths.processed_data_dir
        outputs_dir = self._config.paths.outputs_dir
        processed_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)

        self._view.show_processing_start(
            raw_input_path=input_path,
            processed_dir=processed_dir,
            outputs_dir=outputs_dir,
        )

        try:
            processing_result = self._model.process_rais_data(
                raw_input_path=input_path,
                processed_dir=processed_dir,
            )

            summary_csv_path = self._view.export_summary_csv(
                summary_df=processing_result.summary_by_sex_education,
                output_path=outputs_dir / proc_cfg.summary_csv_filename,
            )

            porte_pdf_path = self._exploratory_view.plot_ln_salario_by_firm_size(
                wage_by_firm_size=processing_result.wage_by_firm_size,
                firm_size_stats=processing_result.firm_size_stats,
                porte_order=proc_cfg.porte_order,
                output_path=outputs_dir / proc_cfg.porte_plot_filename,
            )

            idade_pdf_path = self._exploratory_view.plot_age_earnings_profile(
                age_earnings_profile=processing_result.age_earnings_profile,
                education_order=proc_cfg.plot_education_order,
                output_path=outputs_dir / proc_cfg.idade_plot_filename,
            )

            plot_paths = (porte_pdf_path, idade_pdf_path)
            self._view.show_processing_result(
                result=processing_result,
                summary_csv_path=summary_csv_path,
                plot_paths=plot_paths,
            )

            return EdaStageResult(
                success=True,
                processing_result=processing_result,
                summary_csv_path=summary_csv_path,
                plot_paths=plot_paths,
            )
        except (RaisProcessingError, ValueError, OSError) as exc:
            self._logger.error("Falha na Etapa 2 (tratamento/EDA RAIS): %s", exc)
            self._view.show_error(str(exc))
            return EdaStageResult(
                success=False,
                processing_result=None,
                summary_csv_path=None,
                plot_paths=(),
                error_message=str(exc),
            )

    def run_rais_econometrics(
        self,
        processed_input_path: Path | None = None,
    ) -> EconometricsStageResult:
        """Orquestra a Etapa 3: estimação progressiva (M1/M2/M3), CSVs e Forest Plot PDF."""
        econ_cfg = self._config.econometrics
        input_path = processed_input_path or (
            self._config.paths.processed_data_dir
            / self._config.processing.processed_filename
        )
        outputs_dir = self._config.paths.outputs_dir
        outputs_dir.mkdir(parents=True, exist_ok=True)

        self._view.show_econometrics_start(
            processed_input_path=input_path,
            outputs_dir=outputs_dir,
        )

        try:
            econ_result = self._model.run_econometric_models(
                processed_csv_path=input_path
            )

            regression_table_path = self._view.export_dataframe_csv(
                df=econ_result.regression_table_wide,
                output_path=outputs_dir / econ_cfg.regression_table_filename,
            )
            coefficients_csv_path = self._view.export_dataframe_csv(
                df=econ_result.coefficients_long,
                output_path=outputs_dir / econ_cfg.coefficients_csv_filename,
            )
            forest_plot_path = self._econometrics_view.plot_gender_race_forest_plot(
                forest_plot_data=econ_result.forest_plot_data,
                output_path=outputs_dir / econ_cfg.forest_plot_filename,
            )

            self._view.show_econometrics_result(
                result=econ_result,
                regression_table_path=regression_table_path,
                coefficients_csv_path=coefficients_csv_path,
                forest_plot_path=forest_plot_path,
            )

            return EconometricsStageResult(
                success=True,
                econometrics_result=econ_result,
                regression_table_path=regression_table_path,
                coefficients_csv_path=coefficients_csv_path,
                forest_plot_path=forest_plot_path,
            )
        except (RaisEconometricsError, ValueError, OSError) as exc:
            self._logger.error("Falha na Etapa 3 (estimação econométrica): %s", exc)
            self._view.show_error(str(exc))
            return EconometricsStageResult(
                success=False,
                econometrics_result=None,
                regression_table_path=None,
                coefficients_csv_path=None,
                forest_plot_path=None,
                error_message=str(exc),
            )
