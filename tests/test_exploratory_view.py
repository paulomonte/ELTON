"""Testes unitários da camada View (exportação CSV e gráficos vetoriais PDF)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.rais_processing_model import (
    CleaningAuditReport,
    EconomicSanityCheck,
    ProcessingResult,
)
from src.utils.config import ProcessingConfig
from src.views.exploratory_view import ExploratoryView
from src.views.report_view import ReportView


def test_exploratory_view_generates_valid_vector_pdfs(tmp_path: Path) -> None:
    cfg = ProcessingConfig()
    view = ExploratoryView()

    wage_by_porte = pd.DataFrame(
        {
            "porte_estabelecimento": pd.Categorical(
                [
                    "Microempresa (até 19)",
                    "Microempresa (até 19)",
                    "Pequena (20 a 99)",
                    "Pequena (20 a 99)",
                    "Média (100 a 499)",
                    "Média (100 a 499)",
                    "Grande (500+)",
                    "Grande (500+)",
                ],
                categories=list(cfg.porte_order),
                ordered=True,
            ),
            "ln_salario": [7.0, 7.2, 7.3, 7.5, 7.6, 7.8, 8.0, 8.3],
        }
    )
    firm_stats = pd.DataFrame(
        {
            "porte_estabelecimento": list(cfg.porte_order),
            "n_observacoes": [2, 2, 2, 2],
            "media_ln_salario": [7.1, 7.4, 7.7, 8.15],
            "desvio_padrao_ln_salario": [0.14, 0.14, 0.14, 0.21],
            "mediana_ln_salario": [7.1, 7.4, 7.7, 8.15],
            "media_salario": [1212.0, 1636.0, 2208.0, 3463.0],
            "mediana_salario": [1212.0, 1636.0, 2208.0, 3463.0],
        }
    )

    porte_pdf = view.plot_ln_salario_by_firm_size(
        wage_by_firm_size=wage_by_porte,
        firm_size_stats=firm_stats,
        porte_order=cfg.porte_order,
        output_path=tmp_path / "distribuicao_ln_salario_porte.pdf",
    )

    assert porte_pdf.exists()
    assert porte_pdf.stat().st_size > 1000
    assert porte_pdf.read_bytes().startswith(b"%PDF-")

    age_profile = pd.DataFrame(
        {
            "escolaridade_grupo": [
                "Médio Completo / Superior Inc.",
                "Médio Completo / Superior Inc.",
                "Superior Completo",
                "Superior Completo",
            ],
            "idade": [25, 45, 25, 45],
            "n_observacoes": [100, 100, 100, 100],
            "media_salario": [1500.0, 2300.0, 3200.0, 5800.0],
            "desvio_padrao_salario": [300.0, 400.0, 600.0, 900.0],
            "erro_padrao_salario": [30.0, 40.0, 60.0, 90.0],
            "ic95_inf_salario": [1441.2, 2221.6, 3082.4, 5623.6],
            "ic95_sup_salario": [1558.8, 2378.4, 3317.6, 5976.4],
            "media_ln_salario": list(np.log([1500.0, 2300.0, 3200.0, 5800.0])),
            "desvio_padrao_ln_salario": [0.2, 0.2, 0.2, 0.2],
            "erro_padrao_ln_salario": [0.02, 0.02, 0.02, 0.02],
            "ic95_inf_ln_salario": list(
                np.log([1500.0, 2300.0, 3200.0, 5800.0]) - 0.04
            ),
            "ic95_sup_ln_salario": list(
                np.log([1500.0, 2300.0, 3200.0, 5800.0]) + 0.04
            ),
        }
    )

    idade_pdf = view.plot_age_earnings_profile(
        age_earnings_profile=age_profile,
        education_order=cfg.plot_education_order,
        output_path=tmp_path / "perfil_idade_rendimento_escolaridade.pdf",
    )

    assert idade_pdf.exists()
    assert idade_pdf.stat().st_size > 1000
    assert idade_pdf.read_bytes().startswith(b"%PDF-")


def test_report_view_exports_summary_csv_and_renders_audit(tmp_path: Path) -> None:
    buffer = io.StringIO()
    view = ReportView(stream=buffer)

    summary_df = pd.DataFrame(
        {
            "sexo_trab": [1, 2],
            "sexo": ["Masculino", "Feminino"],
            "grau_instr": [7, 9],
            "escolaridade": ["Médio Completo", "Superior Completo"],
            "n_observacoes": [50, 40],
            "media_salario": [1800.0, 4200.0],
            "desvio_padrao_salario": [350.0, 900.0],
            "mediana_salario": [1700.0, 4000.0],
        }
    )
    csv_path = view.export_summary_csv(
        summary_df=summary_df,
        output_path=tmp_path / "resumo_sexo_escolaridade.csv",
    )
    assert csv_path.exists()
    reloaded = pd.read_csv(csv_path)
    assert len(reloaded) == 2
    assert list(reloaded["sexo"]) == ["Masculino", "Feminino"]

    proc_result = ProcessingResult(
        processed_file_path=tmp_path / "rais_pb2017_tratada.csv",
        audit=CleaningAuditReport(
            total_raw_rows=100,
            rows_after_null_and_domain_clean=95,
            rows_after_active_filter=80,
            rows_after_age_filter=75,
            rows_after_wage_filter=70,
            negative_experience_count=2,
            final_rows=70,
        ),
        sanity_checks=(
            EconomicSanityCheck(
                name="Piso salarial (>= SM 2017)",
                passed=True,
                detail="mínimo=R$ 937.00",
            ),
        ),
        summary_by_sex_education=summary_df,
        wage_by_firm_size=pd.DataFrame(),
        firm_size_stats=pd.DataFrame(),
        age_earnings_profile=pd.DataFrame(),
        elapsed_seconds=1.23,
    )
    view.show_processing_result(
        result=proc_result,
        summary_csv_path=csv_path,
        plot_paths=(tmp_path / "grafico1.pdf",),
    )

    output = buffer.getvalue()
    assert "Funil de Limpeza e Filtros Econômicos:" in output
    assert "70 (70.00%)" in output
    assert "[OK     ] Piso salarial (>= SM 2017)" in output
