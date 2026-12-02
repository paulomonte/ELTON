"""Testes unitários da camada Controller e da apresentação na camada View."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.controllers.analysis_controller import AnalysisController
from src.models.rais_econometrics_model import (
    EconometricsResult,
    RaisEconometricsError,
)
from src.models.rais_ftp_model import DownloadResult, RaisDownloadError
from src.models.rais_processing_model import (
    CleaningAuditReport,
    ProcessingResult,
    RaisProcessingError,
)
from src.utils.config import (
    AppConfig,
    EconometricsConfig,
    FTPConfig,
    PathConfig,
    ProcessingConfig,
)
from src.views.econometrics_view import EconometricsView
from src.views.exploratory_view import ExploratoryView
from src.views.report_view import ReportView


def _build_app_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        ftp=FTPConfig(
            host="ftp.mtps.gov.br",
            port=21,
            username="anonymous",
            password="",
            remote_dir="/pdet/microdados/RAIS/2017/",
            filename="PB2017.7z",
            max_retries=3,
        ),
        paths=PathConfig(
            project_root=tmp_path,
            raw_data_dir=tmp_path / "data" / "raw",
            processed_data_dir=tmp_path / "data" / "processed",
            outputs_dir=tmp_path / "outputs",
        ),
        processing=ProcessingConfig(),
    )


def test_controller_orchestrates_successful_ingestion(tmp_path: Path) -> None:
    config = _build_app_config(tmp_path)
    expected_result = DownloadResult(
        success=True,
        file_path=config.paths.raw_data_dir / "PB2017.7z",
        bytes_downloaded=2048,
        expected_bytes=2048,
        attempts=1,
        elapsed_seconds=1.25,
        skipped=False,
    )

    mock_model = MagicMock()
    mock_model.download_rais_file.return_value = expected_result

    mock_view = MagicMock(spec=ReportView)
    controller = AnalysisController(config=config, model=mock_model, view=mock_view)

    result = controller.run_rais_ingestion(force_download=True)

    assert result == expected_result
    assert config.paths.raw_data_dir.exists()
    mock_view.show_download_start.assert_called_once_with(
        host="ftp.mtps.gov.br",
        remote_path="/pdet/microdados/RAIS/2017/PB2017.7z",
        destination_path=config.paths.raw_data_dir / "PB2017.7z",
    )
    mock_model.download_rais_file.assert_called_once_with(
        destination_dir=config.paths.raw_data_dir,
        force_download=True,
        on_progress=mock_view.show_download_progress,
    )
    mock_view.show_download_result.assert_called_once_with(expected_result)
    mock_view.show_error.assert_not_called()


def test_controller_handles_model_error_and_reports_to_view(tmp_path: Path) -> None:
    config = _build_app_config(tmp_path)

    mock_model = MagicMock()
    mock_model.download_rais_file.side_effect = RaisDownloadError(
        "Falha ao conectar no FTP da RAIS"
    )

    mock_view = MagicMock(spec=ReportView)
    controller = AnalysisController(config=config, model=mock_model, view=mock_view)

    result = controller.run_rais_ingestion()

    assert result.success is False
    assert result.error_message == "Falha ao conectar no FTP da RAIS"
    assert result.attempts == 3
    mock_view.show_download_result.assert_not_called()
    mock_view.show_error.assert_called_once_with("Falha ao conectar no FTP da RAIS")


def test_controller_orchestrates_stage2_processing_and_eda_success(
    tmp_path: Path,
) -> None:
    config = _build_app_config(tmp_path)
    summary_df = pd.DataFrame({"sexo": ["Masculino"], "media_salario": [2000.0]})
    wage_df = pd.DataFrame({"porte_estabelecimento": ["Grande (500+)"], "ln_salario": [7.6]})
    stats_df = pd.DataFrame({"porte_estabelecimento": ["Grande (500+)"], "n_observacoes": [10]})
    age_df = pd.DataFrame({"escolaridade_grupo": ["Superior Completo"], "idade": [30]})

    processing_result = ProcessingResult(
        processed_file_path=config.paths.processed_data_dir / "rais_pb2017_tratada.csv",
        audit=CleaningAuditReport(100, 90, 80, 75, 70, 0, 70),
        sanity_checks=(),
        summary_by_sex_education=summary_df,
        wage_by_firm_size=wage_df,
        firm_size_stats=stats_df,
        age_earnings_profile=age_df,
        elapsed_seconds=0.5,
    )

    mock_model = MagicMock()
    mock_model.process_rais_data.return_value = processing_result

    mock_report_view = MagicMock(spec=ReportView)
    expected_csv = config.paths.outputs_dir / config.processing.summary_csv_filename
    mock_report_view.export_summary_csv.return_value = expected_csv

    mock_eda_view = MagicMock(spec=ExploratoryView)
    expected_pdf1 = config.paths.outputs_dir / config.processing.porte_plot_filename
    expected_pdf2 = config.paths.outputs_dir / config.processing.idade_plot_filename
    mock_eda_view.plot_ln_salario_by_firm_size.return_value = expected_pdf1
    mock_eda_view.plot_age_earnings_profile.return_value = expected_pdf2

    controller = AnalysisController(
        config=config,
        model=mock_model,
        view=mock_report_view,
        exploratory_view=mock_eda_view,
    )

    eda_result = controller.run_rais_processing_and_eda()

    assert eda_result.success is True
    assert eda_result.summary_csv_path == expected_csv
    assert eda_result.plot_paths == (expected_pdf1, expected_pdf2)
    mock_model.process_rais_data.assert_called_once_with(
        raw_input_path=config.paths.raw_data_dir / config.processing.raw_archive_filename,
        processed_dir=config.paths.processed_data_dir,
    )
    mock_report_view.export_summary_csv.assert_called_once_with(
        summary_df=summary_df,
        output_path=expected_csv,
    )
    mock_eda_view.plot_ln_salario_by_firm_size.assert_called_once()
    mock_eda_view.plot_age_earnings_profile.assert_called_once()
    mock_report_view.show_processing_result.assert_called_once_with(
        result=processing_result,
        summary_csv_path=expected_csv,
        plot_paths=(expected_pdf1, expected_pdf2),
    )


def test_controller_handles_stage2_processing_error(tmp_path: Path) -> None:
    config = _build_app_config(tmp_path)
    mock_model = MagicMock()
    mock_model.process_rais_data.side_effect = RaisProcessingError(
        "Arquivo bruto ausente"
    )
    mock_report_view = MagicMock(spec=ReportView)
    mock_eda_view = MagicMock(spec=ExploratoryView)

    controller = AnalysisController(
        config=config,
        model=mock_model,
        view=mock_report_view,
        exploratory_view=mock_eda_view,
    )

    eda_result = controller.run_rais_processing_and_eda()

    assert eda_result.success is False
    assert eda_result.error_message == "Arquivo bruto ausente"
    mock_report_view.show_error.assert_called_once_with("Arquivo bruto ausente")
    mock_eda_view.plot_ln_salario_by_firm_size.assert_not_called()


def test_controller_orchestrates_stage3_econometrics_success(tmp_path: Path) -> None:
    config = _build_app_config(tmp_path)
    wide_df = pd.DataFrame({"Variavel": ["Anos de Estudo"], "M1": ["0.08***"]})
    long_df = pd.DataFrame({"term": ["anos_estudo"], "coef": [0.08]})
    forest_df = pd.DataFrame({"term": ["sexo_2"], "coef": [-0.12]})

    econ_result = EconometricsResult(
        processed_input_path=config.paths.processed_data_dir / config.processing.processed_filename,
        model_summaries=(),
        coefficients_long=long_df,
        regression_table_wide=wide_df,
        forest_plot_data=forest_df,
        ovb_diagnostics=(),
        elapsed_seconds=1.1,
    )

    mock_model = MagicMock()
    mock_model.run_econometric_models.return_value = econ_result

    mock_report_view = MagicMock(spec=ReportView)
    expected_table = config.paths.outputs_dir / config.econometrics.regression_table_filename
    expected_coeffs = config.paths.outputs_dir / config.econometrics.coefficients_csv_filename
    mock_report_view.export_dataframe_csv.side_effect = [expected_table, expected_coeffs]

    mock_econ_view = MagicMock(spec=EconometricsView)
    expected_forest = config.paths.outputs_dir / config.econometrics.forest_plot_filename
    mock_econ_view.plot_gender_race_forest_plot.return_value = expected_forest

    controller = AnalysisController(
        config=config,
        model=mock_model,
        view=mock_report_view,
        econometrics_view=mock_econ_view,
    )

    stage_result = controller.run_rais_econometrics()

    assert stage_result.success is True
    assert stage_result.regression_table_path == expected_table
    assert stage_result.coefficients_csv_path == expected_coeffs
    assert stage_result.forest_plot_path == expected_forest
    mock_model.run_econometric_models.assert_called_once_with(
        processed_csv_path=config.paths.processed_data_dir
        / config.processing.processed_filename
    )
    mock_econ_view.plot_gender_race_forest_plot.assert_called_once_with(
        forest_plot_data=forest_df,
        output_path=expected_forest,
    )
    mock_report_view.show_econometrics_result.assert_called_once()


def test_controller_handles_stage3_econometrics_error(tmp_path: Path) -> None:
    config = _build_app_config(tmp_path)
    mock_model = MagicMock()
    mock_model.run_econometric_models.side_effect = RaisEconometricsError(
        "Coluna municipio ausente"
    )
    mock_report_view = MagicMock(spec=ReportView)
    mock_econ_view = MagicMock(spec=EconometricsView)

    controller = AnalysisController(
        config=config,
        model=mock_model,
        view=mock_report_view,
        econometrics_view=mock_econ_view,
    )

    stage_result = controller.run_rais_econometrics()

    assert stage_result.success is False
    assert stage_result.error_message == "Coluna municipio ausente"
    mock_report_view.show_error.assert_called_once_with("Coluna municipio ausente")
    mock_econ_view.plot_gender_race_forest_plot.assert_not_called()


def test_report_view_renders_output_to_stream(tmp_path: Path) -> None:
    buffer = io.StringIO()
    view = ReportView(stream=buffer, progress_interval_seconds=0.0)
    target_path = tmp_path / "PB2017.7z"

    view.show_download_start(
        host="ftp.mtps.gov.br",
        remote_path="/pdet/microdados/RAIS/2017/PB2017.7z",
        destination_path=target_path,
    )
    view.show_download_progress(downloaded_bytes=512, total_bytes=1024)
    view.show_download_result(
        DownloadResult(
            success=True,
            file_path=target_path,
            bytes_downloaded=1024,
            expected_bytes=1024,
            attempts=1,
            elapsed_seconds=0.42,
            skipped=False,
        )
    )
    view.show_error("Exemplo de erro")

    output = buffer.getvalue()
    assert "ftp.mtps.gov.br" in output
    assert "50.0%" in output
    assert "Download concluído com sucesso." in output
    assert "1.00 KB" in output
    assert "ERRO     : Exemplo de erro" in output
