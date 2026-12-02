"""Camada View: renderização de relatórios, tabelas CSV e gráficos vetoriais PDF."""

from src.views.econometrics_view import EconometricsView
from src.views.exploratory_view import ExploratoryView
from src.views.report_view import ReportView, format_bytes

__all__ = ["EconometricsView", "ExploratoryView", "ReportView", "format_bytes"]
