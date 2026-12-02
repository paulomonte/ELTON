"""Ponto de entrada da aplicação de análise de dados (Arquitetura MVC)."""

from __future__ import annotations

import argparse
from typing import Sequence

from src.controllers.analysis_controller import AnalysisController
from src.models.data_model import DataModel
from src.utils.config import load_config
from src.utils.logger import configure_logging
from src.views.econometrics_view import EconometricsView
from src.views.exploratory_view import ExploratoryView
from src.views.report_view import ReportView


def build_arg_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Pipeline de Análise de Dados RAIS (Arquitetura MVC)."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["ingest", "process", "econometrics", "all"],
        help=(
            "Etapa a executar: 'ingest' (FTP), 'process' (limpeza+EDA), "
            "'econometrics' (regressões+forest plot) ou 'all' (pipeline completo)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Força novo download do arquivo mesmo que ele já exista em data/raw/.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Sobrescreve o nível de log configurado.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Inicializa dependências MVC e executa as etapas selecionadas do pipeline."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = load_config()
    configure_logging(args.log_level or config.log_level)

    model = DataModel(
        ftp_config=config.ftp,
        processing_config=config.processing,
        econometrics_config=config.econometrics,
    )
    report_view = ReportView()
    exploratory_view = ExploratoryView()
    econometrics_view = EconometricsView()
    controller = AnalysisController(
        config=config,
        model=model,
        view=report_view,
        exploratory_view=exploratory_view,
        econometrics_view=econometrics_view,
    )

    if args.stage in ("ingest", "all"):
        download_result = controller.run_rais_ingestion(
            force_download=True if args.force else None
        )
        if not download_result.success:
            return 1

    if args.stage in ("process", "all"):
        eda_result = controller.run_rais_processing_and_eda()
        if not eda_result.success:
            return 1

    if args.stage in ("econometrics", "all"):
        econ_result = controller.run_rais_econometrics()
        if not econ_result.success:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
