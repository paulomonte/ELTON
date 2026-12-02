"""Testes unitários do Model de estimação econométrica progressiva (M1, M2, M3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.rais_econometrics_model import (
    RaisEconometricsError,
    RaisEconometricsModel,
)
from src.utils.config import EconometricsConfig


def _generate_synthetic_processed_csv(path: Path, n_rows: int = 800) -> Path:
    """Gera base sintética com DGP conhecido e viés de variável omitida controlável."""
    rng = np.random.default_rng(42)

    municipios = rng.choice([f"2507{idx:02d}" for idx in range(10)], size=n_rows)
    anos_estudo = rng.choice([8, 11, 15, 17], size=n_rows, p=[0.2, 0.45, 0.3, 0.05])
    experiencia = rng.integers(0, 45, size=n_rows)
    experiencia_quad = experiencia ** 2
    sexo_trab = rng.choice([1, 2], size=n_rows, p=[0.55, 0.45])
    raca_cor = rng.choice([1, 2, 4, 6, 8, 9], size=n_rows, p=[0.03, 0.35, 0.12, 0.03, 0.42, 0.05])
    tamestab = rng.choice([2, 5, 7, 10], size=n_rows, p=[0.3, 0.25, 0.2, 0.25])

    # Cria correlação realista entre escolaridade/gênero e ocupação/setor (gera OVB em M1 e M2)
    prob_high_occ = np.clip(0.15 + 0.04 * (anos_estudo - 8) - 0.15 * (sexo_trab == 2), 0.05, 0.9)
    is_high_occ = rng.random(n_rows) < prob_high_occ
    cbo = np.where(
        is_high_occ,
        rng.choice(["212405", "142105"], size=n_rows),
        rng.choice(["411010", "517420", "717020"], size=n_rows),
    )
    cnae = np.where(
        is_high_occ,
        rng.choice(["62015", "64221"], size=n_rows),
        rng.choice(["01130", "41204", "47113"], size=n_rows),
    )

    cbo_effect = np.where(pd.Series(cbo).str[0].isin(["1", "2"]), 0.35, 0.0)
    cnae_effect = np.where(pd.Series(cnae).str[:2].isin(["62", "64"]), 0.25, 0.0)
    firm_effect = np.select(
        [tamestab == 5, tamestab == 7, tamestab == 10],
        [0.08, 0.16, 0.22],
        default=0.0,
    )
    race_effect = np.select(
        [raca_cor == 4, raca_cor == 8, raca_cor == 1, raca_cor == 6],
        [-0.10, -0.07, -0.09, 0.02],
        default=0.0,
    )
    sex_effect = np.where(sexo_trab == 2, -0.12, 0.0)

    noise = rng.normal(0.0, 0.08, size=n_rows)
    ln_salario = (
        6.2
        + 0.08 * anos_estudo
        + 0.03 * experiencia
        - 0.0005 * experiencia_quad
        + sex_effect
        + race_effect
        + firm_effect
        + cbo_effect
        + cnae_effect
        + noise
    )

    df = pd.DataFrame(
        {
            "vl_remun_media_nom": np.exp(ln_salario),
            "idade": np.clip(experiencia + anos_estudo + 6, 18, 65),
            "grau_instr": np.select(
                [anos_estudo == 8, anos_estudo == 11, anos_estudo == 15, anos_estudo == 17],
                [5, 7, 9, 10],
            ),
            "sexo_trab": sexo_trab,
            "raca_cor": raca_cor,
            "cbo_ocupacao_2002": cbo,
            "clas_cnae_20": cnae,
            "tamestab": tamestab,
            "vinculo_ativo_3112": 1,
            "municipio": municipios,
            "anos_estudo": anos_estudo,
            "ln_salario": ln_salario,
            "experiencia": experiencia,
            "experiencia_quad": experiencia_quad,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_progressive_models_demonstrate_ovb_and_recover_structural_effects(
    tmp_path: Path,
) -> None:
    csv_path = _generate_synthetic_processed_csv(tmp_path / "rais_pb2017_tratada.csv")
    model = RaisEconometricsModel(econometrics_config=EconometricsConfig())

    result = model.run_progressive_models(processed_csv_path=csv_path)

    assert len(result.model_summaries) == 3
    m1, m2, m3 = result.model_summaries

    # Poder explicativo cresce progressivamente M1 < M2 < M3
    assert m1.r_squared < m2.r_squared < m3.r_squared
    assert m1.n_clusters == 10
    assert m3.n_clusters == 10
    assert m3.cov_type == "cluster(municipio)"
    assert m3.has_cbo_fe is True
    assert m3.has_cnae_fe is True
    assert m3.n_cbo_groups == 5
    assert m3.n_cnae_divisions == 5

    # Pico de experiência próximo ao valor estrutural verdadeiro (0.03 / (2*0.0005) = 30 anos)
    assert m3.experience_peak_years is not None
    assert 25.0 <= m3.experience_peak_years <= 35.0

    coeff_lookup = {
        (row["term"], row["model_key"]): float(row["coef"])
        for _, row in result.coefficients_long.iterrows()
    }

    # Viés de variável omitida: retorno à educação em M1 > M3 (estrutural ~0.08)
    assert coeff_lookup[("anos_estudo", "M1")] > coeff_lookup[("anos_estudo", "M3")]
    assert coeff_lookup[("anos_estudo", "M3")] == pytest.approx(0.08, abs=0.015)

    # Inclusão de EF de ocupação e setor reduz viés no hiato de gênero (M3 mais próximo de -0.12)
    assert coeff_lookup[("sexo_2", "M2")] < coeff_lookup[("sexo_2", "M3")]
    assert coeff_lookup[("sexo_2", "M3")] == pytest.approx(-0.12, abs=0.03)

    # Forest plot contém apenas M2 e M3 para gênero e raça (excluindo raca_9 por padrão)
    assert set(result.forest_plot_data["model_key"]) == {"M2", "M3"}
    assert set(result.forest_plot_data["group"]) == {"Gênero", "Raça/Cor"}
    assert "raca_9" not in set(result.forest_plot_data["term"])

    # Tabela comparativa possui colunas dos 3 modelos + diagnóstico OVB preenchido
    assert len(result.regression_table_wide.columns) == 4
    assert len(result.ovb_diagnostics) >= 3


def test_missing_processed_file_or_cluster_column_raises_error(tmp_path: Path) -> None:
    model = RaisEconometricsModel(econometrics_config=EconometricsConfig())

    with pytest.raises(RaisEconometricsError, match="não encontrada"):
        model.run_progressive_models(tmp_path / "inexistente.csv")

    bad_csv = tmp_path / "sem_municipio.csv"
    pd.DataFrame({"ln_salario": [7.0, 7.1], "anos_estudo": [11, 15]}).to_csv(
        bad_csv, index=False
    )
    with pytest.raises(RaisEconometricsError, match="Colunas obrigatórias ausentes"):
        model.run_progressive_models(bad_csv)
