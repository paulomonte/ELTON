"""Camada Model: estimação econométrica progressiva (Mincer + Controles + EF CBO/CNAE)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.utils.config import EconometricsConfig
from src.utils.logger import get_logger


class RaisEconometricsError(Exception):
    """Erro levantado quando a estimação econométrica falha ou recebe dados inválidos."""


@dataclass(frozen=True)
class ModelSpecSummary:
    """Metadados e estatísticas globais de ajuste de cada especificação estimada."""

    model_key: str
    model_label: str
    n_obs: int
    n_clusters: int
    r_squared: float
    adj_r_squared: float
    cov_type: str
    has_demographic_controls: bool
    has_firm_controls: bool
    has_cbo_fe: bool
    has_cnae_fe: bool
    n_cbo_groups: int
    n_cnae_divisions: int
    experience_peak_years: float | None


@dataclass(frozen=True)
class OvbDiagnostic:
    """Indicador de viés de variável omitida comparando especificações progressivas."""

    metric: str
    comparison: str
    value_before: float
    value_after: float
    delta: float
    relative_change_pct: float | None


@dataclass(frozen=True)
class EconometricsResult:
    """Pacote de resultados econométricos calculados no Model para entrega à View."""

    processed_input_path: Path
    model_summaries: tuple[ModelSpecSummary, ...]
    coefficients_long: pd.DataFrame
    regression_table_wide: pd.DataFrame
    forest_plot_data: pd.DataFrame
    ovb_diagnostics: tuple[OvbDiagnostic, ...]
    elapsed_seconds: float


def _significance_stars(p_value: float) -> str:
    """Retorna notação convencional de significância estatística."""
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


class RaisEconometricsModel:
    """Isola toda a preparação de matrizes, estimação OLS clusterizada e diagnóstico OVB."""

    MODEL_1_KEY = "M1"
    MODEL_2_KEY = "M2"
    MODEL_3_KEY = "M3"

    MODEL_LABELS: dict[str, str] = {
        MODEL_1_KEY: "Modelo 1: Mincer Básico",
        MODEL_2_KEY: "Modelo 2: + Demográficos e Firma",
        MODEL_3_KEY: "Modelo 3: + EF Ocupação e Setor",
    }

    def __init__(self, econometrics_config: EconometricsConfig) -> None:
        self._config = econometrics_config
        self._logger = get_logger(self.__class__.__name__)

    @property
    def config(self) -> EconometricsConfig:
        """Retorna a configuração econométrica associada ao Model."""
        return self._config

    def run_progressive_models(
        self,
        processed_csv_path: Path,
    ) -> EconometricsResult:
        """Carrega a base tratada, estima M1, M2 e M3 em sequência e gera saídas analíticas."""
        started_at = time.monotonic()

        if not processed_csv_path.exists():
            raise RaisEconometricsError(
                f"Base processada não encontrada para estimação: {processed_csv_path}. "
                "Execute primeiro a Etapa 2 (--stage process)."
            )

        df = self._load_and_prepare_dataframe(processed_csv_path)
        alpha = 1.0 - self._config.confidence_level
        cluster_codes = pd.Categorical(df[self._config.cluster_col]).codes
        n_clusters = int(len(np.unique(cluster_codes)))
        if n_clusters < 2:
            raise RaisEconometricsError(
                f"Número insuficiente de clusters em '{self._config.cluster_col}' "
                f"(encontrado: {n_clusters}; mínimo: 2)."
            )

        y = df[self._config.dependent_var].astype("float64")
        n_cbo_groups = int(df["cbo_grande_grupo"].nunique())
        n_cnae_divisions = int(df["cnae_divisao"].nunique())

        # --- Construção progressiva das matrizes de design ---
        x_m1, term_meta_m1 = self._build_mincer_block(df)
        demo_firm_df, term_meta_m2 = self._build_demographic_and_firm_block(df)
        fe_df, term_meta_fe = self._build_fixed_effects_block(df)

        x_m2 = pd.concat([x_m1, demo_firm_df], axis=1)
        x_m3 = pd.concat([x_m2, fe_df], axis=1)

        meta_all = {**term_meta_m1, **term_meta_m2, **term_meta_fe}

        # --- Estimação dos 3 modelos ---
        self._logger.info(
            "Estimando 3 modelos econométricos progressivos sobre %d observações (%d clusters de %s)...",
            len(df),
            n_clusters,
            self._config.cluster_col,
        )

        fit_m1, cov_m1 = self._fit_ols(
            y=y,
            x=x_m1,
            cluster_codes=cluster_codes,
            use_cluster=self._config.cluster_all_models,
        )
        fit_m2, cov_m2 = self._fit_ols(
            y=y,
            x=x_m2,
            cluster_codes=cluster_codes,
            use_cluster=self._config.cluster_all_models,
        )
        fit_m3, cov_m3 = self._fit_ols(
            y=y,
            x=x_m3,
            cluster_codes=cluster_codes,
            use_cluster=True,  # Modelo 3 sempre clusterizado por município
        )

        # --- Extração estruturada de resultados ---
        specs_and_fits = [
            (
                self.MODEL_1_KEY,
                fit_m1,
                cov_m1,
                False,
                False,
                False,
                False,
            ),
            (
                self.MODEL_2_KEY,
                fit_m2,
                cov_m2,
                True,
                True,
                False,
                False,
            ),
            (
                self.MODEL_3_KEY,
                fit_m3,
                cov_m3,
                True,
                True,
                True,
                True,
            ),
        ]

        summaries: list[ModelSpecSummary] = []
        coeff_frames: list[pd.DataFrame] = []

        for (
            model_key,
            fit_res,
            cov_label,
            has_demo,
            has_firm,
            has_cbo,
            has_cnae,
        ) in specs_and_fits:
            exp_coef = float(fit_res.params.get("experiencia", np.nan))
            exp2_coef = float(fit_res.params.get("experiencia_quad", np.nan))
            peak_years = (
                float(-exp_coef / (2.0 * exp2_coef))
                if np.isfinite(exp_coef) and np.isfinite(exp2_coef) and exp2_coef < 0
                else None
            )
            summaries.append(
                ModelSpecSummary(
                    model_key=model_key,
                    model_label=self.MODEL_LABELS[model_key],
                    n_obs=int(fit_res.nobs),
                    n_clusters=n_clusters,
                    r_squared=float(fit_res.rsquared),
                    adj_r_squared=float(fit_res.rsquared_adj),
                    cov_type=cov_label,
                    has_demographic_controls=has_demo,
                    has_firm_controls=has_firm,
                    has_cbo_fe=has_cbo,
                    has_cnae_fe=has_cnae,
                    n_cbo_groups=n_cbo_groups if has_cbo else 0,
                    n_cnae_divisions=n_cnae_divisions if has_cnae else 0,
                    experience_peak_years=peak_years,
                )
            )
            coeff_frames.append(
                self._extract_coefficients(
                    model_key=model_key,
                    fit_res=fit_res,
                    term_meta=meta_all,
                    alpha=alpha,
                )
            )

        coefficients_long = pd.concat(coeff_frames, ignore_index=True)
        regression_table_wide = self._build_wide_regression_table(
            coefficients_long=coefficients_long,
            summaries=summaries,
        )
        forest_plot_data = self._build_forest_plot_dataframe(coefficients_long)
        ovb_diagnostics = self._build_ovb_diagnostics(coefficients_long)

        elapsed = time.monotonic() - started_at
        self._logger.info(
            "Estimação econométrica concluída em %.2fs (R²: M1=%.4f, M2=%.4f, M3=%.4f).",
            elapsed,
            summaries[0].r_squared,
            summaries[1].r_squared,
            summaries[2].r_squared,
        )

        return EconometricsResult(
            processed_input_path=processed_csv_path,
            model_summaries=tuple(summaries),
            coefficients_long=coefficients_long,
            regression_table_wide=regression_table_wide,
            forest_plot_data=forest_plot_data,
            ovb_diagnostics=ovb_diagnostics,
            elapsed_seconds=elapsed,
        )

    def _load_and_prepare_dataframe(self, csv_path: Path) -> pd.DataFrame:
        """Carrega o CSV processado preservando códigos categóricos e deriva EF CBO/CNAE."""
        df = pd.read_csv(
            csv_path,
            dtype={
                "cbo_ocupacao_2002": str,
                "clas_cnae_20": str,
                self._config.cluster_col: str,
            },
        )

        required_cols = {
            self._config.dependent_var,
            "anos_estudo",
            "experiencia",
            "experiencia_quad",
            "sexo_trab",
            "raca_cor",
            "tamestab",
            "cbo_ocupacao_2002",
            "clas_cnae_20",
            self._config.cluster_col,
        }
        missing = sorted(required_cols - set(df.columns))
        if missing:
            raise RaisEconometricsError(
                f"Colunas obrigatórias ausentes em {csv_path}: {missing}. "
                "Reexecute a Etapa 2 (--stage process) para atualizar a base processada."
            )

        df = df.dropna(subset=list(required_cols)).copy()
        if df.empty:
            raise RaisEconometricsError("Base processada vazia após remoção de nulos.")

        # 1º dígito da CBO 2002 (Grande Grupo Ocupacional: 0..9)
        df["cbo_grande_grupo"] = (
            df["cbo_ocupacao_2002"].astype(str).str.strip().str.zfill(6).str[0]
        )
        # 2 primeiros dígitos da CNAE 2.0 Classe (Divisão CNAE: 01..99)
        df["cnae_divisao"] = (
            df["clas_cnae_20"].astype(str).str.strip().str.zfill(5).str[:2]
        )
        df[self._config.cluster_col] = df[self._config.cluster_col].astype(str).str.strip()

        return df

    def _build_mincer_block(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
        """Constrói o bloco Mincer básico: constante, anos_estudo, experiencia e experiencia_quad."""
        x = pd.DataFrame(
            {
                "const": 1.0,
                "anos_estudo": df["anos_estudo"].astype("float64"),
                "experiencia": df["experiencia"].astype("float64"),
                "experiencia_quad": df["experiencia_quad"].astype("float64"),
            },
            index=df.index,
        )
        meta = {
            "const": ("Constante", "Constante"),
            "anos_estudo": ("Capital Humano", "Anos de Estudo (Educ)"),
            "experiencia": ("Capital Humano", "Experiência (Exp)"),
            "experiencia_quad": ("Capital Humano", "Experiência² (Exp²)"),
        }
        return x, meta

    def _build_demographic_and_firm_block(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
        """Constrói dummies de sexo, raça/cor e tamanho do estabelecimento com referências explícitas."""
        cols: dict[str, pd.Series] = {}
        meta: dict[str, tuple[str, str]] = {}

        # Sexo (referência: Masculino = 1)
        sex_codes = sorted(int(c) for c in df["sexo_trab"].dropna().unique())
        ref_sex = self._config.reference_sex_code
        ref_sex_label = self._config.sexo_labels.get(ref_sex, str(ref_sex))
        for code in sex_codes:
            if code == ref_sex:
                continue
            col_name = f"sexo_{code}"
            label_name = self._config.sexo_labels.get(code, f"Sexo {code}")
            cols[col_name] = (df["sexo_trab"] == code).astype("float64")
            meta[col_name] = ("Gênero", f"{label_name} (ref: {ref_sex_label})")

        # Raça/Cor (referência: Branca = 2)
        race_codes = sorted(int(c) for c in df["raca_cor"].dropna().unique())
        ref_race = self._config.reference_race_code
        ref_race_label = self._config.raca_cor_labels.get(ref_race, str(ref_race))
        for code in race_codes:
            if code == ref_race:
                continue
            col_name = f"raca_{code}"
            label_name = self._config.raca_cor_labels.get(code, f"Raça {code}")
            cols[col_name] = (df["raca_cor"] == code).astype("float64")
            meta[col_name] = ("Raça/Cor", f"{label_name} (ref: {ref_race_label})")

        # Tamanho do estabelecimento (porte agrupado IBGE/RAIS ou códigos tamestab)
        if self._config.use_grouped_firm_size:
            porte_series = df["tamestab"].map(self._config.tamestab_porte_groups)
            present_portes = set(porte_series.dropna().unique())
            ref_porte = self._config.reference_porte_label
            for porte_label in self._config.porte_order:
                if porte_label == ref_porte or porte_label not in present_portes:
                    continue
                slug = (
                    porte_label.split("(")[0]
                    .strip()
                    .lower()
                    .replace("é", "e")
                    .replace(" ", "_")
                )
                col_name = f"porte_{slug}"
                cols[col_name] = (porte_series == porte_label).astype("float64")
                meta[col_name] = ("Porte da Firma", f"Porte: {porte_label}")
        else:
            tam_codes = sorted(int(c) for c in df["tamestab"].dropna().unique())
            ref_tam = tam_codes[0]
            for code in tam_codes[1:]:
                col_name = f"tamestab_{code}"
                cols[col_name] = (df["tamestab"] == code).astype("float64")
                meta[col_name] = ("Porte da Firma", f"Tamanho Estab. {code} (ref: {ref_tam})")

        return pd.DataFrame(cols, index=df.index), meta

    def _build_fixed_effects_block(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
        """Constrói dummies de efeitos fixos de Grande Grupo CBO (1º díg.) e Divisão CNAE (2 díg.)."""
        cbo_dummies = pd.get_dummies(
            df["cbo_grande_grupo"],
            prefix="fe_cbo",
            drop_first=True,
            dtype="float64",
        )
        cnae_dummies = pd.get_dummies(
            df["cnae_divisao"],
            prefix="fe_cnae",
            drop_first=True,
            dtype="float64",
        )
        fe_df = pd.concat([cbo_dummies, cnae_dummies], axis=1)

        meta: dict[str, tuple[str, str]] = {}
        for col in cbo_dummies.columns:
            meta[col] = ("Efeito Fixo CBO", col)
        for col in cnae_dummies.columns:
            meta[col] = ("Efeito Fixo CNAE", col)

        return fe_df, meta

    def _fit_ols(
        self,
        y: pd.Series,
        x: pd.DataFrame,
        cluster_codes: np.ndarray,
        use_cluster: bool,
    ) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, str]:
        """Estima OLS com matriz de variância clusterizada por município ou robusta HC1."""
        # Remove eventuais colunas constantes (exceto intercepto) para evitar singularidade
        non_const_cols = [
            col for col in x.columns if col == "const" or x[col].nunique() > 1
        ]
        x_clean = x.loc[:, non_const_cols]

        model = sm.OLS(y, x_clean)
        if use_cluster:
            fitted = model.fit(
                cov_type="cluster",
                cov_kwds={"groups": cluster_codes},
            )
            return fitted, f"cluster({self._config.cluster_col})"

        fitted = model.fit(cov_type="HC1")
        return fitted, "HC1"

    def _extract_coefficients(
        self,
        model_key: str,
        fit_res: sm.regression.linear_model.RegressionResultsWrapper,
        term_meta: dict[str, tuple[str, str]],
        alpha: float,
    ) -> pd.DataFrame:
        """Extrai coeficientes, erros-padrão, IC 95% e efeito percentual das variáveis principais."""
        conf_int = fit_res.conf_int(alpha=alpha)
        rows: list[dict[str, object]] = []

        for term in fit_res.params.index:
            group, label = term_meta.get(term, ("Outros", term))
            if group in ("Efeito Fixo CBO", "Efeito Fixo CNAE"):
                continue

            coef = float(fit_res.params[term])
            std_err = float(fit_res.bse[term])
            t_stat = float(fit_res.tvalues[term])
            p_value = float(fit_res.pvalues[term])
            ci_low = float(conf_int.loc[term, 0])
            ci_high = float(conf_int.loc[term, 1])
            pct_effect = (
                float((np.exp(coef) - 1.0) * 100.0)
                if group in ("Gênero", "Raça/Cor", "Porte da Firma")
                else np.nan
            )

            rows.append(
                {
                    "model_key": model_key,
                    "model_label": self.MODEL_LABELS[model_key],
                    "term": term,
                    "group": group,
                    "label": label,
                    "coef": round(coef, 6),
                    "std_err": round(std_err, 6),
                    "t_stat": round(t_stat, 4),
                    "p_value": round(p_value, 6),
                    "stars": _significance_stars(p_value),
                    "ci_low": round(ci_low, 6),
                    "ci_high": round(ci_high, 6),
                    "pct_effect": (
                        round(pct_effect, 2) if np.isfinite(pct_effect) else np.nan
                    ),
                }
            )

        return pd.DataFrame(rows)

    def _build_wide_regression_table(
        self,
        coefficients_long: pd.DataFrame,
        summaries: list[ModelSpecSummary],
    ) -> pd.DataFrame:
        """Monta tabela comparativa lado a lado (M1, M2, M3) no formato de publicação."""
        # Preserva ordem natural das variáveis a partir do Modelo 3 (mais completo)
        ordered_terms = list(
            dict.fromkeys(
                list(
                    coefficients_long.loc[
                        coefficients_long["model_key"] == self.MODEL_3_KEY, "term"
                    ]
                )
                + list(coefficients_long["term"])
            )
        )
        # Move constante para o final das variáveis explicativas
        if "const" in ordered_terms:
            ordered_terms.remove("const")
            ordered_terms.append("const")

        label_map = (
            coefficients_long.drop_duplicates("term")
            .set_index("term")["label"]
            .to_dict()
        )
        lookup = {
            (row["term"], row["model_key"]): row
            for _, row in coefficients_long.iterrows()
        }

        table_rows: list[dict[str, str]] = []
        for term in ordered_terms:
            row_dict: dict[str, str] = {"Variavel": str(label_map[term])}
            for spec in summaries:
                entry = lookup.get((term, spec.model_key))
                if entry is None:
                    row_dict[spec.model_label] = "—"
                else:
                    coef_str = f"{float(entry['coef']):.4f}{entry['stars']}"
                    se_str = f"({float(entry['std_err']):.4f})"
                    row_dict[spec.model_label] = f"{coef_str} {se_str}"
            table_rows.append(row_dict)

        # Linhas de rodapé estatístico e indicadores de controles/EF
        footer_specs: list[tuple[str, list[str]]] = [
            ("Observações (N)", [f"{s.n_obs:,}" for s in summaries]),
            ("Clusters (Municípios)", [f"{s.n_clusters:,}" for s in summaries]),
            ("R²", [f"{s.r_squared:.4f}" for s in summaries]),
            ("R² Ajustado", [f"{s.adj_r_squared:.4f}" for s in summaries]),
            (
                "Pico da Experiência (anos)",
                [
                    f"{s.experience_peak_years:.1f}"
                    if s.experience_peak_years is not None
                    else "—"
                    for s in summaries
                ],
            ),
            (
                "Controles Demográficos (Sexo/Raça)",
                ["Sim" if s.has_demographic_controls else "Não" for s in summaries],
            ),
            (
                "Controles de Firma (Porte)",
                ["Sim" if s.has_firm_controls else "Não" for s in summaries],
            ),
            (
                "EF Grande Grupo CBO (1º díg.)",
                [
                    f"Sim ({s.n_cbo_groups} grupos)" if s.has_cbo_fe else "Não"
                    for s in summaries
                ],
            ),
            (
                "EF Divisão CNAE (2 díg.)",
                [
                    f"Sim ({s.n_cnae_divisions} divisões)" if s.has_cnae_fe else "Não"
                    for s in summaries
                ],
            ),
            ("Tipo de Erro-Padrão", [s.cov_type for s in summaries]),
        ]

        for metric_name, values in footer_specs:
            footer_row = {"Variavel": metric_name}
            for spec, val in zip(summaries, values):
                footer_row[spec.model_label] = val
            table_rows.append(footer_row)

        return pd.DataFrame(table_rows)

    def _build_forest_plot_dataframe(
        self,
        coefficients_long: pd.DataFrame,
    ) -> pd.DataFrame:
        """Seleciona diferenciais de gênero e raça (M2 vs M3) prontos para o forest plot."""
        forest_df = coefficients_long[
            coefficients_long["model_key"].isin([self.MODEL_2_KEY, self.MODEL_3_KEY])
            & coefficients_long["group"].isin(["Gênero", "Raça/Cor"])
        ].copy()

        if not self._config.include_unidentified_race_in_forest_plot:
            forest_df = forest_df[forest_df["term"] != "raca_9"].copy()

        # Ordenação intuitiva: Gênero primeiro, seguido das categorias raciais
        preferred_term_order = ["sexo_2", "raca_4", "raca_8", "raca_1", "raca_6", "raca_9"]
        order_rank = {term: idx for idx, term in enumerate(preferred_term_order)}
        forest_df["_rank"] = forest_df["term"].map(lambda t: order_rank.get(t, 99))
        forest_df = (
            forest_df.sort_values(["_rank", "model_key"])
            .drop(columns=["_rank"])
            .reset_index(drop=True)
        )
        return forest_df

    def _build_ovb_diagnostics(
        self,
        coefficients_long: pd.DataFrame,
    ) -> tuple[OvbDiagnostic, ...]:
        """Calcula a variação dos coeficientes-chave para evidenciar o viés de variável omitida."""
        lookup = {
            (row["term"], row["model_key"]): float(row["coef"])
            for _, row in coefficients_long.iterrows()
        }
        label_map = (
            coefficients_long.drop_duplicates("term")
            .set_index("term")["label"]
            .to_dict()
        )

        comparisons = [
            ("anos_estudo", self.MODEL_1_KEY, self.MODEL_2_KEY, "M1 -> M2"),
            ("anos_estudo", self.MODEL_1_KEY, self.MODEL_3_KEY, "M1 -> M3"),
            ("sexo_2", self.MODEL_2_KEY, self.MODEL_3_KEY, "M2 -> M3"),
            ("raca_4", self.MODEL_2_KEY, self.MODEL_3_KEY, "M2 -> M3"),
            ("raca_8", self.MODEL_2_KEY, self.MODEL_3_KEY, "M2 -> M3"),
        ]

        diagnostics: list[OvbDiagnostic] = []
        for term, m_before, m_after, comp_label in comparisons:
            if (term, m_before) not in lookup or (term, m_after) not in lookup:
                continue
            v_before = lookup[(term, m_before)]
            v_after = lookup[(term, m_after)]
            delta = v_after - v_before
            rel_pct = (
                ((v_after - v_before) / abs(v_before)) * 100.0
                if abs(v_before) > 1e-12
                else None
            )
            diagnostics.append(
                OvbDiagnostic(
                    metric=str(label_map[term]),
                    comparison=comp_label,
                    value_before=v_before,
                    value_after=v_after,
                    delta=delta,
                    relative_change_pct=rel_pct,
                )
            )
        return tuple(diagnostics)
