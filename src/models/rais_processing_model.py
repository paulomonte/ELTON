"""Camada Model: extração, limpeza, engenharia de variáveis e agregações EDA da RAIS."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.utils.config import ProcessingConfig
from src.utils.logger import get_logger


class RaisProcessingError(Exception):
    """Erro levantado quando o tratamento ou leitura dos microdados da RAIS falha."""


@dataclass(frozen=True)
class CleaningAuditReport:
    """Funil quantitativo de limpeza para auditoria de perda amostral."""

    total_raw_rows: int
    rows_after_null_and_domain_clean: int
    rows_after_active_filter: int
    rows_after_age_filter: int
    rows_after_wage_filter: int
    negative_experience_count: int
    final_rows: int

    @property
    def retention_pct(self) -> float:
        """Percentual de registros retidos em relação à base bruta."""
        if self.total_raw_rows <= 0:
            return 0.0
        return (self.final_rows / self.total_raw_rows) * 100.0


@dataclass(frozen=True)
class EconomicSanityCheck:
    """Resultado individual de uma verificação de coerência econômica."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ProcessingResult:
    """Pacote completo de saídas calculadas pelo Model para entrega ao Controller/View."""

    processed_file_path: Path
    audit: CleaningAuditReport
    sanity_checks: tuple[EconomicSanityCheck, ...]
    summary_by_sex_education: pd.DataFrame
    wage_by_firm_size: pd.DataFrame
    firm_size_stats: pd.DataFrame
    age_earnings_profile: pd.DataFrame
    elapsed_seconds: float


class RaisProcessingModel:
    """Isola leitura, limpeza, engenharia de atributos e estatísticas exploratórias da RAIS."""

    def __init__(self, processing_config: ProcessingConfig) -> None:
        self._config = processing_config
        self._logger = get_logger(self.__class__.__name__)
        self._sentinels_lower = {
            token.strip().lower() for token in self._config.missing_sentinels
        }

    @property
    def config(self) -> ProcessingConfig:
        """Retorna a configuração de processamento associada ao Model."""
        return self._config

    def process_and_analyze(
        self,
        raw_input_path: Path,
        processed_dir: Path,
    ) -> ProcessingResult:
        """Executa o fluxo completo da Etapa 2: extração, limpeza, salvamento e agregações EDA."""
        started_at = time.monotonic()

        if not raw_input_path.exists():
            raise RaisProcessingError(
                f"Arquivo bruto não encontrado: {raw_input_path}"
            )

        processed_dir.mkdir(parents=True, exist_ok=True)
        processed_file_path = processed_dir / self._config.processed_filename

        if raw_input_path.suffix.lower() == ".7z":
            with tempfile.TemporaryDirectory(prefix="rais_extract_") as temp_dir:
                extracted_txt = self._extract_7z_member(
                    archive_path=raw_input_path,
                    member_name=self._config.raw_member_filename,
                    destination_dir=Path(temp_dir),
                )
                cleaned_df, audit = self._read_and_clean_csv(extracted_txt)
        else:
            cleaned_df, audit = self._read_and_clean_csv(raw_input_path)

        enriched_df, negative_exp_count = self._create_mincer_features(cleaned_df)
        final_audit = CleaningAuditReport(
            total_raw_rows=audit.total_raw_rows,
            rows_after_null_and_domain_clean=audit.rows_after_null_and_domain_clean,
            rows_after_active_filter=audit.rows_after_active_filter,
            rows_after_age_filter=audit.rows_after_age_filter,
            rows_after_wage_filter=audit.rows_after_wage_filter,
            negative_experience_count=negative_exp_count,
            final_rows=len(enriched_df),
        )

        if enriched_df.empty:
            raise RaisProcessingError(
                "Nenhum registro válido restou após a aplicação dos filtros econômicos."
            )

        self._save_processed_table(enriched_df, processed_file_path)

        summary_df = self.build_sex_education_summary(enriched_df)
        wage_by_porte_df, porte_stats_df = self.build_firm_size_distribution_data(
            enriched_df
        )
        age_profile_df = self.build_age_earnings_profile(enriched_df)
        sanity_checks = self._run_economic_sanity_checks(
            df=enriched_df,
            porte_stats=porte_stats_df,
        )

        elapsed = time.monotonic() - started_at
        self._logger.info(
            "Tratamento e EDA concluídos em %.2fs: %d -> %d registros (%.2f%% retidos).",
            elapsed,
            final_audit.total_raw_rows,
            final_audit.final_rows,
            final_audit.retention_pct,
        )

        return ProcessingResult(
            processed_file_path=processed_file_path,
            audit=final_audit,
            sanity_checks=sanity_checks,
            summary_by_sex_education=summary_df,
            wage_by_firm_size=wage_by_porte_df,
            firm_size_stats=porte_stats_df,
            age_earnings_profile=age_profile_df,
            elapsed_seconds=elapsed,
        )

    def _extract_7z_member(
        self,
        archive_path: Path,
        member_name: str,
        destination_dir: Path,
    ) -> Path:
        """Extrai o arquivo de texto do pacote .7z usando tar nativo (com fallback para py7zr)."""
        self._logger.info(
            "Extraindo '%s' de %s para diretório temporário...",
            member_name,
            archive_path,
        )
        extracted_path = destination_dir / member_name

        try:
            proc = subprocess.run(
                ["tar", "-xf", str(archive_path), "-C", str(destination_dir), member_name],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and extracted_path.exists():
                return extracted_path
            tar_error = proc.stderr.strip() or f"exit code {proc.returncode}"
        except OSError as exc:
            tar_error = str(exc)

        try:
            import py7zr  # type: ignore[import-not-found]

            with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                archive.extract(path=destination_dir, targets=[member_name])
            if extracted_path.exists():
                return extracted_path
        except ImportError:
            pass
        except Exception as exc:
            raise RaisProcessingError(
                f"Falha ao extrair '{member_name}' de {archive_path} (tar: {tar_error}; py7zr: {exc})."
            ) from exc

        raise RaisProcessingError(
            f"Não foi possível extrair '{member_name}' de {archive_path}: {tar_error}"
        )

    def _resolve_columns_to_load(
        self, csv_path: Path
    ) -> tuple[list[str], dict[str, str], tuple[str, ...]]:
        """Detecta se o arquivo usa cabeçalho bruto da RAIS ou nomes já padronizados."""
        header_df = pd.read_csv(
            csv_path,
            sep=self._config.csv_separator,
            encoding=self._config.csv_encoding,
            nrows=0,
        )
        available_set = set(header_df.columns)

        raw_mapping = dict(self._config.raw_column_mapping)
        essential_set = set(self._config.essential_columns)
        essential_raw_cols = [
            raw_col for raw_col, std_col in raw_mapping.items() if std_col in essential_set
        ]

        if all(raw_col in available_set for raw_col in essential_raw_cols):
            selected_map: dict[str, str] = {}
            for raw_col, std_col in raw_mapping.items():
                if raw_col in available_set:
                    selected_map[raw_col] = std_col
            geo_present = tuple(
                col
                for col in self._config.geographic_columns
                if col in selected_map.values()
            )
            return list(selected_map.keys()), selected_map, geo_present

        essential_list = list(self._config.essential_columns)
        if all(std_col in available_set for std_col in essential_list):
            geo_present = tuple(
                col for col in self._config.geographic_columns if col in available_set
            )
            all_cols = essential_list + list(geo_present)
            return all_cols, {col: col for col in all_cols}, geo_present

        missing_raw = [c for c in essential_raw_cols if c not in available_set]
        raise RaisProcessingError(
            f"Cabeçalho incompatível com o layout RAIS 2017 em {csv_path}. "
            f"Colunas ausentes: {missing_raw}"
        )

    def _read_and_clean_csv(
        self,
        csv_path: Path,
    ) -> tuple[pd.DataFrame, CleaningAuditReport]:
        """Lê o arquivo em chunks, remove ausentes/sentinelas e aplica filtros econômicos."""
        usecols, rename_map, geo_cols = self._resolve_columns_to_load(csv_path)
        required_cols = list(self._config.essential_columns) + list(geo_cols)

        total_raw = 0
        after_null_clean = 0
        after_active = 0
        after_age = 0
        after_wage = 0
        cleaned_chunks: list[pd.DataFrame] = []

        valid_grau_instr = set(self._config.grau_instr_anos_estudo.keys())
        valid_sexo = set(self._config.sexo_labels.keys())
        valid_raca = set(self._config.valid_raca_cor_codes)
        if self._config.drop_unidentified_race:
            valid_raca.discard(9)
        valid_tamestab_active = set(self._config.tamestab_porte_groups.keys())
        valid_tamestab_all = valid_tamestab_active | {1}

        reader = pd.read_csv(
            csv_path,
            sep=self._config.csv_separator,
            encoding=self._config.csv_encoding,
            usecols=usecols,
            dtype=str,
            keep_default_na=False,
            chunksize=self._config.chunk_size,
        )

        for chunk in reader:
            total_raw += len(chunk)
            chunk = chunk.rename(columns=rename_map)

            # Normalização de espaços e substituição de valores sentinela da RAIS
            for col in required_cols:
                series = chunk[col].astype(str).str.strip()
                lower_series = series.str.lower()
                chunk[col] = series.mask(lower_series.isin(self._sentinels_lower), pd.NA)

            # Conversão numérica (salário usa vírgula decimal no layout RAIS)
            chunk["vl_remun_media_nom"] = pd.to_numeric(
                chunk["vl_remun_media_nom"].str.replace(",", ".", regex=False),
                errors="coerce",
            )
            for int_col in (
                "idade",
                "grau_instr",
                "sexo_trab",
                "raca_cor",
                "tamestab",
                "vinculo_ativo_3112",
            ):
                chunk[int_col] = pd.to_numeric(chunk[int_col], errors="coerce")

            # Validação de códigos de domínio (códigos ignorados como -1/99 viram NA)
            chunk["grau_instr"] = chunk["grau_instr"].where(
                chunk["grau_instr"].isin(valid_grau_instr)
            )
            chunk["sexo_trab"] = chunk["sexo_trab"].where(
                chunk["sexo_trab"].isin(valid_sexo)
            )
            chunk["raca_cor"] = chunk["raca_cor"].where(
                chunk["raca_cor"].isin(valid_raca)
            )
            chunk["tamestab"] = chunk["tamestab"].where(
                chunk["tamestab"].isin(valid_tamestab_all)
            )
            chunk["vinculo_ativo_3112"] = chunk["vinculo_ativo_3112"].where(
                chunk["vinculo_ativo_3112"].isin({0, 1})
            )

            # 1) Remoção de ausentes/nulos nas colunas essenciais (+ município quando presente)
            chunk = chunk.dropna(subset=required_cols)
            after_null_clean += len(chunk)
            if chunk.empty:
                continue

            # 2) Filtro de vínculos ativos em 31/12 (e porte compatível com vínculo ativo)
            chunk = chunk[
                (chunk["vinculo_ativo_3112"] == self._config.active_link_code)
                & (chunk["tamestab"].isin(valid_tamestab_active))
            ]
            after_active += len(chunk)
            if chunk.empty:
                continue

            # 3) Filtro etário: 18 <= idade <= 65
            chunk = chunk[
                (chunk["idade"] >= self._config.min_age)
                & (chunk["idade"] <= self._config.max_age)
            ]
            after_age += len(chunk)
            if chunk.empty:
                continue

            # 4) Filtro de remuneração mínima: >= R$ 937,00 (SM 2017)
            chunk = chunk[chunk["vl_remun_media_nom"] >= self._config.min_wage_brl]
            after_wage += len(chunk)
            if chunk.empty:
                continue

            # Tipagem compacta mantendo as colunas essenciais (+ geográficas de cluster)
            chunk = chunk.loc[:, required_cols].copy()
            chunk["vl_remun_media_nom"] = chunk["vl_remun_media_nom"].astype("float64")
            chunk["idade"] = chunk["idade"].astype("int16")
            chunk["grau_instr"] = chunk["grau_instr"].astype("int8")
            chunk["sexo_trab"] = chunk["sexo_trab"].astype("int8")
            chunk["raca_cor"] = chunk["raca_cor"].astype("int8")
            chunk["tamestab"] = chunk["tamestab"].astype("int8")
            chunk["vinculo_ativo_3112"] = chunk["vinculo_ativo_3112"].astype("int8")
            chunk["cbo_ocupacao_2002"] = chunk["cbo_ocupacao_2002"].astype(str)
            chunk["clas_cnae_20"] = chunk["clas_cnae_20"].astype(str)
            for geo_col in geo_cols:
                chunk[geo_col] = chunk[geo_col].astype(str)

            cleaned_chunks.append(chunk)

        if cleaned_chunks:
            result_df = pd.concat(cleaned_chunks, ignore_index=True)
        else:
            result_df = pd.DataFrame(columns=required_cols)

        audit = CleaningAuditReport(
            total_raw_rows=total_raw,
            rows_after_null_and_domain_clean=after_null_clean,
            rows_after_active_filter=after_active,
            rows_after_age_filter=after_age,
            rows_after_wage_filter=after_wage,
            negative_experience_count=0,
            final_rows=len(result_df),
        )
        return result_df, audit

    def _create_mincer_features(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, int]:
        """Cria anos_estudo, ln_salario, experiencia e experiencia_quad."""
        if df.empty:
            empty_df = df.copy()
            for col in self._config.derived_columns:
                empty_df[col] = pd.Series(dtype="float64")
            return empty_df, 0

        enriched = df.copy()
        enriched["anos_estudo"] = (
            enriched["grau_instr"]
            .map(self._config.grau_instr_anos_estudo)
            .astype("int16")
        )
        enriched["ln_salario"] = np.log(enriched["vl_remun_media_nom"])

        raw_experience = (
            enriched["idade"].astype("int16")
            - enriched["anos_estudo"].astype("int16")
            - self._config.schooling_start_age
        )
        negative_mask = raw_experience < 0
        negative_count = int(negative_mask.sum())

        if self._config.clip_negative_experience:
            enriched["experiencia"] = raw_experience.clip(lower=0).astype("int16")
        else:
            enriched = enriched.loc[~negative_mask].copy()
            enriched["experiencia"] = raw_experience.loc[~negative_mask].astype("int16")

        enriched["experiencia_quad"] = (
            enriched["experiencia"].astype("int32") ** 2
        )

        geo_present = [
            col for col in self._config.geographic_columns if col in enriched.columns
        ]
        ordered_cols = (
            list(self._config.essential_columns)
            + geo_present
            + list(self._config.derived_columns)
        )
        return enriched.loc[:, ordered_cols], negative_count

    def _save_processed_table(
        self,
        df: pd.DataFrame,
        destination_path: Path,
    ) -> None:
        """Salva a tabela tratada em data/processed/ com substituição atômica."""
        temp_path = destination_path.with_suffix(f"{destination_path.suffix}.tmp")
        try:
            df.to_csv(temp_path, index=False, encoding="utf-8")
            os.replace(temp_path, destination_path)
            self._logger.info(
                "Base processada salva em %s (%d linhas, %d colunas).",
                destination_path,
                len(df),
                len(df.columns),
            )
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise RaisProcessingError(
                f"Falha ao salvar base processada em {destination_path}: {exc}"
            ) from exc

    def build_sex_education_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcula média, desvio-padrão e mediana segmentados por sexo e escolaridade."""
        grouped = (
            df.groupby(["sexo_trab", "grau_instr"], as_index=False)
            .agg(
                n_observacoes=("vl_remun_media_nom", "count"),
                media_salario=("vl_remun_media_nom", "mean"),
                desvio_padrao_salario=("vl_remun_media_nom", "std"),
                mediana_salario=("vl_remun_media_nom", "median"),
                media_ln_salario=("ln_salario", "mean"),
                desvio_padrao_ln_salario=("ln_salario", "std"),
                mediana_ln_salario=("ln_salario", "median"),
            )
            .sort_values(["sexo_trab", "grau_instr"])
            .reset_index(drop=True)
        )

        grouped["sexo"] = grouped["sexo_trab"].map(self._config.sexo_labels)
        grouped["escolaridade"] = grouped["grau_instr"].map(
            self._config.grau_instr_labels
        )

        numeric_cols = [
            "media_salario",
            "desvio_padrao_salario",
            "mediana_salario",
            "media_ln_salario",
            "desvio_padrao_ln_salario",
            "mediana_ln_salario",
        ]
        grouped[numeric_cols] = grouped[numeric_cols].round(4)

        column_order = [
            "sexo_trab",
            "sexo",
            "grau_instr",
            "escolaridade",
            "n_observacoes",
            "media_salario",
            "desvio_padrao_salario",
            "mediana_salario",
            "media_ln_salario",
            "desvio_padrao_ln_salario",
            "mediana_ln_salario",
        ]
        return grouped.loc[:, column_order]

    def build_firm_size_distribution_data(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Prepara os dados de ln_salario por porte do estabelecimento e estatísticas resumo."""
        porte_series = df["tamestab"].map(self._config.tamestab_porte_groups)
        porte_cat = pd.Categorical(
            porte_series,
            categories=list(self._config.porte_order),
            ordered=True,
        )

        dist_df = pd.DataFrame(
            {
                "porte_estabelecimento": porte_cat,
                "ln_salario": df["ln_salario"].to_numpy(),
                "vl_remun_media_nom": df["vl_remun_media_nom"].to_numpy(),
            }
        ).dropna(subset=["porte_estabelecimento"])

        stats_df = (
            dist_df.groupby("porte_estabelecimento", observed=False, as_index=False)
            .agg(
                n_observacoes=("ln_salario", "count"),
                media_ln_salario=("ln_salario", "mean"),
                desvio_padrao_ln_salario=("ln_salario", "std"),
                mediana_ln_salario=("ln_salario", "median"),
                media_salario=("vl_remun_media_nom", "mean"),
                mediana_salario=("vl_remun_media_nom", "median"),
            )
        )
        return dist_df[["porte_estabelecimento", "ln_salario"]], stats_df

    def build_age_earnings_profile(self, df: pd.DataFrame) -> pd.DataFrame:
        """Agrega o perfil idade-rendimento por faixa de escolaridade com IC 95%."""
        working = df[["idade", "grau_instr", "vl_remun_media_nom", "ln_salario"]].copy()
        working["escolaridade_grupo"] = pd.Categorical(
            working["grau_instr"].map(self._config.grau_instr_plot_groups),
            categories=list(self._config.plot_education_order),
            ordered=True,
        )

        profile = (
            working.groupby(["escolaridade_grupo", "idade"], observed=True, as_index=False)
            .agg(
                n_observacoes=("vl_remun_media_nom", "count"),
                media_salario=("vl_remun_media_nom", "mean"),
                desvio_padrao_salario=("vl_remun_media_nom", "std"),
                media_ln_salario=("ln_salario", "mean"),
                desvio_padrao_ln_salario=("ln_salario", "std"),
            )
            .sort_values(["escolaridade_grupo", "idade"])
            .reset_index(drop=True)
        )

        sqrt_n = np.sqrt(profile["n_observacoes"].clip(lower=1))
        se_sal = profile["desvio_padrao_salario"].fillna(0.0) / sqrt_n
        se_ln = profile["desvio_padrao_ln_salario"].fillna(0.0) / sqrt_n

        profile["erro_padrao_salario"] = se_sal
        profile["ic95_inf_salario"] = profile["media_salario"] - 1.96 * se_sal
        profile["ic95_sup_salario"] = profile["media_salario"] + 1.96 * se_sal
        profile["erro_padrao_ln_salario"] = se_ln
        profile["ic95_inf_ln_salario"] = profile["media_ln_salario"] - 1.96 * se_ln
        profile["ic95_sup_ln_salario"] = profile["media_ln_salario"] + 1.96 * se_ln

        return profile

    def _run_economic_sanity_checks(
        self,
        df: pd.DataFrame,
        porte_stats: pd.DataFrame,
    ) -> tuple[EconomicSanityCheck, ...]:
        """Executa checagens automáticas para confirmar coerência econômica pós-limpeza."""
        checks: list[EconomicSanityCheck] = []

        null_count = int(df.isna().sum().sum())
        non_finite_ln = int((~np.isfinite(df["ln_salario"])).sum())
        checks.append(
            EconomicSanityCheck(
                name="Ausência de nulos e valores não finitos",
                passed=(null_count == 0 and non_finite_ln == 0),
                detail=f"nulos={null_count}, ln_salario não finitos={non_finite_ln}",
            )
        )

        min_wage_obs = float(df["vl_remun_media_nom"].min())
        checks.append(
            EconomicSanityCheck(
                name="Piso salarial (>= SM 2017)",
                passed=min_wage_obs >= self._config.min_wage_brl,
                detail=f"mínimo observado=R$ {min_wage_obs:.2f} (piso=R$ {self._config.min_wage_brl:.2f})",
            )
        )

        min_age_obs = int(df["idade"].min())
        max_age_obs = int(df["idade"].max())
        checks.append(
            EconomicSanityCheck(
                name="Faixa etária válida (18-65 anos)",
                passed=(
                    min_age_obs >= self._config.min_age
                    and max_age_obs <= self._config.max_age
                ),
                detail=f"intervalo observado=[{min_age_obs}, {max_age_obs}]",
            )
        )

        min_exp_obs = int(df["experiencia"].min())
        exp_quad_ok = bool(
            (df["experiencia_quad"] == (df["experiencia"].astype("int32") ** 2)).all()
        )
        checks.append(
            EconomicSanityCheck(
                name="Consistência de experiencia e experiencia_quad",
                passed=(min_exp_obs >= 0 and exp_quad_ok),
                detail=f"min(experiencia)={min_exp_obs}, quadrado consistente={exp_quad_ok}",
            )
        )

        # Retorno crescente da escolaridade (Superior Completo > Médio Completo)
        mean_by_edu: dict[int, float] = (
            df.groupby("grau_instr")["vl_remun_media_nom"].mean().to_dict()
        )
        if 9 in mean_by_edu and 7 in mean_by_edu:
            edu_premium_ok = mean_by_edu[9] > mean_by_edu[7]
            checks.append(
                EconomicSanityCheck(
                    name="Prêmio salarial da escolaridade (Superior > Médio)",
                    passed=edu_premium_ok,
                    detail=(
                        f"Médio Completo=R$ {mean_by_edu[7]:.2f} vs "
                        f"Superior Completo=R$ {mean_by_edu[9]:.2f}"
                    ),
                )
            )

        # Prêmio salarial por porte do estabelecimento (Grande > Microempresa)
        porte_map = {
            str(row["porte_estabelecimento"]): float(row["media_ln_salario"])
            for _, row in porte_stats.iterrows()
            if int(row["n_observacoes"]) > 0
        }
        micro_label = self._config.porte_order[0]
        grande_label = self._config.porte_order[-1]
        if micro_label in porte_map and grande_label in porte_map:
            firm_premium_ok = porte_map[grande_label] > porte_map[micro_label]
            checks.append(
                EconomicSanityCheck(
                    name="Prêmio salarial por porte (Grande > Micro)",
                    passed=firm_premium_ok,
                    detail=(
                        f"Micro ln={porte_map[micro_label]:.3f} vs "
                        f"Grande ln={porte_map[grande_label]:.3f}"
                    ),
                )
            )

        return tuple(checks)
