"""Testes unitários do Model de tratamento, filtros econômicos e agregações EDA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.rais_processing_model import (
    RaisProcessingError,
    RaisProcessingModel,
)
from src.utils.config import ProcessingConfig


RAW_HEADER = (
    "Bairros SP;CBO Ocupação 2002;CNAE 2.0 Classe;Vínculo Ativo 31/12;"
    "Escolaridade após 2005;Idade;Município;Raça Cor;Vl Remun Média Nom;"
    "Sexo Trabalhador;Tamanho Estabelecimento;Tipo Estab;Tipo Estab"
)


def _write_synthetic_rais_txt(path: Path, rows: list[str]) -> Path:
    content = "\n".join([RAW_HEADER, *rows]) + "\n"
    path.write_bytes(content.encode("latin1"))
    return path


def test_cleaning_filters_mincer_features_and_processed_csv(tmp_path: Path) -> None:
    raw_txt = _write_synthetic_rais_txt(
        tmp_path / "PB2017_sample.txt",
        rows=[
            # 1) Válido: Homem, Médio Completo (7 -> 11 anos), 30 anos, Micro (2), R$ 1500,00
            " {ñ class};012345;01130;1;  07;  30;250750;02;0000001500,00; 01;02;01;CNPJ",
            # 2) Válido: Mulher, Superior Completo (9 -> 15 anos), 40 anos, Grande (10), R$ 4500,50
            " {ñ class};212405;62015;1;  09;  40;250400;08;0000004500,50; 02;10;01;CNPJ",
            # 3) Válido com experiência bruta negativa (18 - 15 - 6 = -3 -> clip 0): Homem, Superior (9), 18 anos, Média (7), R$ 2000,00
            " {ñ class};212405;62015;1;  09;  18;250750;02;0000002000,00; 01;07;01;CNPJ",
            # 4) Válido: Mulher, Médio Completo (7), 35 anos, Pequena (5), R$ 937,00 (exatamente no piso)
            " {ñ class};411010;47113;1;  07;  35;250400;04;0000000937,00; 02;05;01;CNPJ",
            # 5) Descartado (salário < 937,00)
            " {ñ class};411010;47113;1;  07;  28;250750;02;0000000936,99; 01;05;01;CNPJ",
            # 6) Descartado (idade < 18)
            " {ñ class};411010;47113;1;  06;  17;250750;02;0000001200,00; 01;05;01;CNPJ",
            # 7) Descartado (idade > 65)
            " {ñ class};411010;47113;1;  07;  66;250750;02;0000002200,00; 01;05;01;CNPJ",
            # 8) Descartado (vínculo inativo = 0)
            " {ñ class};411010;47113;0;  07;  32;250750;02;0000001800,00; 01;05;01;CNPJ",
            # 9) Descartado (CBO sentinela {ñ class})
            " {ñ class}; {ñ class};47113;1;  07;  32;250750;02;0000001800,00; 01;05;01;CNPJ",
            # 10) Descartado (grau_instr ignorado = 99)
            " {ñ class};411010;47113;1;  99;  32;250750;02;0000001800,00; 01;05;01;CNPJ",
        ],
    )

    config = ProcessingConfig(chunk_size=4)
    model = RaisProcessingModel(processing_config=config)
    processed_dir = tmp_path / "processed"

    result = model.process_and_analyze(
        raw_input_path=raw_txt,
        processed_dir=processed_dir,
    )

    assert result.processed_file_path == processed_dir / config.processed_filename
    assert result.processed_file_path.exists()

    # Auditoria do funil
    assert result.audit.total_raw_rows == 10
    assert result.audit.rows_after_null_and_domain_clean == 8
    assert result.audit.rows_after_active_filter == 7
    assert result.audit.rows_after_age_filter == 5
    assert result.audit.rows_after_wage_filter == 4
    assert result.audit.negative_experience_count == 1
    assert result.audit.final_rows == 4

    # Valida schema exato salvo em data/processed/ preservando zeros à esquerda e município
    saved_df = pd.read_csv(
        result.processed_file_path,
        dtype={"cbo_ocupacao_2002": str, "clas_cnae_20": str, "municipio": str},
    )
    expected_cols = (
        list(config.essential_columns)
        + list(config.geographic_columns)
        + list(config.derived_columns)
    )
    assert list(saved_df.columns) == expected_cols
    assert len(saved_df) == 4
    assert saved_df.loc[0, "cbo_ocupacao_2002"] == "012345"
    assert saved_df.loc[0, "clas_cnae_20"] == "01130"
    assert saved_df.loc[0, "municipio"] == "250750"

    # Valida fórmulas econômicas (ln_salario, experiencia, experiencia_quad)
    assert np.allclose(
        saved_df["ln_salario"], np.log(saved_df["vl_remun_media_nom"])
    )
    # Linha 0: 30 - 11 - 6 = 13 -> quad = 169
    assert int(saved_df.loc[0, "anos_estudo"]) == 11
    assert int(saved_df.loc[0, "experiencia"]) == 13
    assert int(saved_df.loc[0, "experiencia_quad"]) == 169
    # Linha 1: 40 - 15 - 6 = 19 -> quad = 361
    assert int(saved_df.loc[1, "experiencia"]) == 19
    assert int(saved_df.loc[1, "experiencia_quad"]) == 361
    # Linha 2: 18 - 15 - 6 = -3 -> clip 0 -> quad = 0
    assert int(saved_df.loc[2, "experiencia"]) == 0
    assert int(saved_df.loc[2, "experiencia_quad"]) == 0

    # Valida sanity checks econômicos
    assert all(check.passed for check in result.sanity_checks)


def test_drop_negative_experience_when_clip_disabled(tmp_path: Path) -> None:
    raw_txt = _write_synthetic_rais_txt(
        tmp_path / "PB2017_neg_exp.txt",
        rows=[
            # Experiência positiva: 30 - 11 - 6 = 13
            " {ñ class};012345;01130;1;07;30;250750;02;0000001500,00;01;02;01;CNPJ",
            # Experiência negativa: 18 - 15 - 6 = -3 (deve ser excluída)
            " {ñ class};212405;62015;1;09;18;250750;02;0000002000,00;01;07;01;CNPJ",
        ],
    )

    config = ProcessingConfig(clip_negative_experience=False)
    model = RaisProcessingModel(processing_config=config)
    result = model.process_and_analyze(
        raw_input_path=raw_txt,
        processed_dir=tmp_path / "processed",
    )

    assert result.audit.negative_experience_count == 1
    assert result.audit.final_rows == 1


def test_sex_education_summary_statistics_accuracy(tmp_path: Path) -> None:
    raw_txt = _write_synthetic_rais_txt(
        tmp_path / "PB2017_summary.txt",
        rows=[
            # Masculino + Médio Completo: salários 1000, 2000, 3000 -> média 2000, mediana 2000, dp 1000
            " {ñ class};411010;47113;1;07;25;250750;02;0000001000,00;01;02;01;CNPJ",
            " {ñ class};411010;47113;1;07;30;250750;02;0000002000,00;01;05;01;CNPJ",
            " {ñ class};411010;47113;1;07;35;250400;02;0000003000,00;01;09;01;CNPJ",
            # Feminino + Superior Completo: salários 4000, 6000 -> média 5000, mediana 5000
            " {ñ class};212405;62015;1;09;32;250750;08;0000004000,00;02;07;01;CNPJ",
            " {ñ class};212405;62015;1;09;38;250400;08;0000006000,00;02;10;01;CNPJ",
        ],
    )

    model = RaisProcessingModel(processing_config=ProcessingConfig())
    result = model.process_and_analyze(
        raw_input_path=raw_txt,
        processed_dir=tmp_path / "processed",
    )

    summary = result.summary_by_sex_education
    assert len(summary) == 2

    male_row = summary[summary["sexo"] == "Masculino"].iloc[0]
    assert male_row["escolaridade"] == "Médio Completo"
    assert int(male_row["n_observacoes"]) == 3
    assert float(male_row["media_salario"]) == pytest.approx(2000.0)
    assert float(male_row["mediana_salario"]) == pytest.approx(2000.0)
    assert float(male_row["desvio_padrao_salario"]) == pytest.approx(1000.0)

    female_row = summary[summary["sexo"] == "Feminino"].iloc[0]
    assert female_row["escolaridade"] == "Superior Completo"
    assert int(female_row["n_observacoes"]) == 2
    assert float(female_row["media_salario"]) == pytest.approx(5000.0)
    assert float(female_row["mediana_salario"]) == pytest.approx(5000.0)


def test_missing_raw_file_raises_processing_error(tmp_path: Path) -> None:
    model = RaisProcessingModel(processing_config=ProcessingConfig())
    with pytest.raises(RaisProcessingError, match="não encontrado"):
        model.process_and_analyze(
            raw_input_path=tmp_path / "inexistente.7z",
            processed_dir=tmp_path / "processed",
        )
