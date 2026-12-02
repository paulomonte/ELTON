"""Testes unitários da camada View econométrica (Forest Plot PDF e relatório CLI)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from src.models.rais_econometrics_model import (
    EconometricsResult,
    ModelSpecSummary,
    OvbDiagnostic,
)
from src.views.econometrics_view import EconometricsView
from src.views.report_view import ReportView


def test_econometrics_view_generates_valid_vector_forest_plot_pdf(
    tmp_path: Path,
) -> None:
    forest_df = pd.DataFrame(
        {
            "model_key": ["M2", "M3", "M2", "M3", "M2", "M3"],
            "model_label": [
                "Modelo 2: + Demográficos e Firma",
                "Modelo 3: + EF Ocupação e Setor",
                "Modelo 2: + Demográficos e Firma",
                "Modelo 3: + EF Ocupação e Setor",
                "Modelo 2: + Demográficos e Firma",
                "Modelo 3: + EF Ocupação e Setor",
            ],
            "term": ["sexo_2", "sexo_2", "raca_4", "raca_4", "raca_8", "raca_8"],
            "group": ["Gênero", "Gênero", "Raça/Cor", "Raça/Cor", "Raça/Cor", "Raça/Cor"],
            "label": [
                "Feminino (ref: Masculino)",
                "Feminino (ref: Masculino)",
                "Preta (ref: Branca)",
                "Preta (ref: Branca)",
                "Parda (ref: Branca)",
                "Parda (ref: Branca)",
            ],
            "coef": [-0.20, -0.14, -0.12, -0.07, -0.09, -0.05],
            "std_err": [0.015, 0.012, 0.018, 0.015, 0.011, 0.010],
            "ci_low": [-0.23, -0.164, -0.155, -0.099, -0.112, -0.070],
            "ci_high": [-0.17, -0.116, -0.085, -0.041, -0.068, -0.030],
            "pct_effect": [-18.13, -13.06, -11.31, -6.76, -8.61, -4.88],
            "p_value": [0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001],
            "stars": ["***", "***", "***", "***", "***", "***"],
        }
    )

    view = EconometricsView()
    pdf_path = view.plot_gender_race_forest_plot(
        forest_plot_data=forest_df,
        output_path=tmp_path / "forest_plot_genero_raca.pdf",
    )

    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 1000
    assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_report_view_renders_econometrics_summary_and_ovb(tmp_path: Path) -> None:
    buffer = io.StringIO()
    view = ReportView(stream=buffer)

    result = EconometricsResult(
        processed_input_path=tmp_path / "rais_pb2017_tratada.csv",
        model_summaries=(
            ModelSpecSummary("M1", "Modelo 1: Mincer Básico", 1000, 10, 0.25, 0.249, "cluster(municipio)", False, False, False, False, 0, 0, 32.0),
            ModelSpecSummary("M2", "Modelo 2: + Demográficos e Firma", 1000, 10, 0.32, 0.318, "cluster(municipio)", True, True, False, False, 0, 0, 31.5),
            ModelSpecSummary("M3", "Modelo 3: + EF Ocupação e Setor", 1000, 10, 0.45, 0.440, "cluster(municipio)", True, True, True, True, 9, 40, 30.2),
        ),
        coefficients_long=pd.DataFrame(),
        regression_table_wide=pd.DataFrame(),
        forest_plot_data=pd.DataFrame(),
        ovb_diagnostics=(
            OvbDiagnostic("Anos de Estudo (Educ)", "M1 -> M3", 0.10, 0.07, -0.03, -30.0),
        ),
        elapsed_seconds=1.5,
    )

    view.show_econometrics_result(
        result=result,
        regression_table_path=tmp_path / "tabela.csv",
        coefficients_csv_path=tmp_path / "coeficientes.csv",
        forest_plot_path=tmp_path / "forest.pdf",
    )

    output = buffer.getvalue()
    assert "Resumo dos Modelos Estimados:" in output
    assert "Diagnóstico de Viés de Variável Omitida (OVB):" in output
    assert "R²=0.4500" in output
    assert "Anos de Estudo (Educ)" in output
