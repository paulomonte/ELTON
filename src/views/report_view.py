"""Camada View: apresentação CLI e exportação de relatórios tabulares (.csv)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Sequence, TextIO

import pandas as pd

from src.models.rais_econometrics_model import EconometricsResult
from src.models.rais_ftp_model import DownloadResult
from src.models.rais_processing_model import ProcessingResult


def format_bytes(num_bytes: int) -> str:
    """Formata um tamanho em bytes para representação legível (B, KB, MB, GB)."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


class ReportView:
    """Responsável exclusivamente pela apresentação textual e exportação de tabelas."""

    def __init__(
        self,
        stream: TextIO | None = None,
        progress_interval_seconds: float = 0.5,
    ) -> None:
        self._stream = stream or sys.stdout
        self._progress_interval = progress_interval_seconds
        self._last_progress_time = 0.0

    # --- Etapa 1: Ingestão FTP ---

    def show_download_start(
        self,
        host: str,
        remote_path: str,
        destination_path: Path,
    ) -> None:
        """Exibe os parâmetros iniciais da coleta FTP."""
        self._last_progress_time = 0.0
        self._write_line("=" * 64)
        self._write_line("Etapa 1 — Coleta de Microdados RAIS (FTP Oficial)")
        self._write_line(f"Servidor : {host}")
        self._write_line(f"Origem   : {remote_path}")
        self._write_line(f"Destino  : {destination_path}")
        self._write_line("=" * 64)

    def show_download_progress(
        self,
        downloaded_bytes: int,
        total_bytes: int | None,
    ) -> None:
        """Renderiza atualização periódica de progresso sem sobrecarregar a saída."""
        now = time.monotonic()
        is_complete = total_bytes is not None and downloaded_bytes >= total_bytes
        if not is_complete and (now - self._last_progress_time) < self._progress_interval:
            return

        self._last_progress_time = now
        if total_bytes and total_bytes > 0:
            percent = min((downloaded_bytes / total_bytes) * 100.0, 100.0)
            self._write_line(
                f"Progresso: {format_bytes(downloaded_bytes)} / "
                f"{format_bytes(total_bytes)} ({percent:.1f}%)"
            )
        else:
            self._write_line(f"Progresso: {format_bytes(downloaded_bytes)} baixados")

    def show_download_result(self, result: DownloadResult) -> None:
        """Exibe o resumo final da ingestão concluída."""
        self._write_line("-" * 64)
        if result.skipped:
            self._write_line(
                "Status   : Arquivo já existente em disco (download ignorado)."
            )
        else:
            self._write_line("Status   : Download concluído com sucesso.")
        self._write_line(f"Arquivo  : {result.file_path}")
        self._write_line(f"Tamanho  : {format_bytes(result.bytes_downloaded)}")
        self._write_line(f"Tentativas: {result.attempts}")
        self._write_line(f"Duração  : {result.elapsed_seconds:.2f}s")
        self._write_line("-" * 64)

    # --- Etapa 2: Tratamento, Validação Econômica e EDA ---

    def show_processing_start(
        self,
        raw_input_path: Path,
        processed_dir: Path,
        outputs_dir: Path,
    ) -> None:
        """Exibe o cabeçalho inicial da etapa de tratamento e exploração."""
        self._write_line("=" * 64)
        self._write_line("Etapa 2 — Tratamento, Validação Econômica e Análise Exploratória")
        self._write_line(f"Base bruta   : {raw_input_path}")
        self._write_line(f"Processados  : {processed_dir}")
        self._write_line(f"Saídas (EDA) : {outputs_dir}")
        self._write_line("=" * 64)

    def export_dataframe_csv(
        self,
        df: pd.DataFrame,
        output_path: Path,
    ) -> Path:
        """Exporta um DataFrame já calculado pelo Model para CSV (UTF-8-SIG) de forma atômica."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
        df.to_csv(temp_path, index=False, encoding="utf-8-sig")
        os.replace(temp_path, output_path)
        return output_path

    def export_summary_csv(
        self,
        summary_df: pd.DataFrame,
        output_path: Path,
    ) -> Path:
        """Exporta a tabela resumo de sexo × escolaridade para formato .csv."""
        return self.export_dataframe_csv(summary_df, output_path)

    def show_processing_result(
        self,
        result: ProcessingResult,
        summary_csv_path: Path,
        plot_paths: Sequence[Path],
    ) -> None:
        """Exibe o funil de limpeza, checagens de sentido econômico e caminhos gerados."""
        audit = result.audit
        self._write_line("-" * 64)
        self._write_line("Funil de Limpeza e Filtros Econômicos:")
        self._write_line(f"  Registros brutos lidos              : {audit.total_raw_rows:,}")
        self._write_line(
            f"  Após remoção de nulos/sentinelas    : {audit.rows_after_null_and_domain_clean:,}"
        )
        self._write_line(
            f"  Após filtro vínculo ativo (31/12)   : {audit.rows_after_active_filter:,}"
        )
        self._write_line(
            f"  Após filtro etário (18 a 65 anos)   : {audit.rows_after_age_filter:,}"
        )
        self._write_line(
            f"  Após filtro salarial (>= SM 2017)   : {audit.rows_after_wage_filter:,}"
        )
        self._write_line(
            f"  Casos com experiência < 0 tratados  : {audit.negative_experience_count:,}"
        )
        self._write_line(
            f"  Base final retida                   : {audit.final_rows:,} "
            f"({audit.retention_pct:.2f}%)"
        )
        self._write_line("-" * 64)
        self._write_line("Validações de Coerência Econômica:")
        for check in result.sanity_checks:
            status_tag = "OK" if check.passed else "ATENÇÃO"
            self._write_line(f"  [{status_tag:7s}] {check.name} -> {check.detail}")
        self._write_line("-" * 64)
        self._write_line("Artefatos Gerados:")
        self._write_line(f"  Base tratada : {result.processed_file_path}")
        self._write_line(f"  Tabela CSV   : {summary_csv_path}")
        for plot_path in plot_paths:
            self._write_line(f"  Gráfico PDF  : {plot_path}")
        self._write_line(f"Duração total : {result.elapsed_seconds:.2f}s")
        self._write_line("-" * 64)

    # --- Etapa 3: Estimação Econométrica Progressiva ---

    def show_econometrics_start(
        self,
        processed_input_path: Path,
        outputs_dir: Path,
    ) -> None:
        """Exibe o cabeçalho inicial da estimação econométrica progressiva."""
        self._write_line("=" * 64)
        self._write_line("Etapa 3 — Estimação Econométrica Progressiva (M1 -> M2 -> M3)")
        self._write_line(f"Base tratada : {processed_input_path}")
        self._write_line(f"Saídas       : {outputs_dir}")
        self._write_line("=" * 64)

    def show_econometrics_result(
        self,
        result: EconometricsResult,
        regression_table_path: Path,
        coefficients_csv_path: Path,
        forest_plot_path: Path,
    ) -> None:
        """Exibe resumo dos 3 modelos, diagnóstico de OVB e caminhos gerados."""
        self._write_line("-" * 64)
        self._write_line("Resumo dos Modelos Estimados:")
        for spec in result.model_summaries:
            peak_txt = (
                f"{spec.experience_peak_years:.1f} anos"
                if spec.experience_peak_years is not None
                else "N/A"
            )
            self._write_line(
                f"  {spec.model_label:34s} | N={spec.n_obs:,} | "
                f"R²={spec.r_squared:.4f} | R²aj={spec.adj_r_squared:.4f} | "
                f"Pico Exp={peak_txt} | EP={spec.cov_type} ({spec.n_clusters} clusters)"
            )
        self._write_line("-" * 64)
        self._write_line("Diagnóstico de Viés de Variável Omitida (OVB):")
        for diag in result.ovb_diagnostics:
            rel_txt = (
                f"{diag.relative_change_pct:+.1f}%"
                if diag.relative_change_pct is not None
                else "N/A"
            )
            self._write_line(
                f"  {diag.metric:32s} [{diag.comparison}]: "
                f"{diag.value_before:+.4f} -> {diag.value_after:+.4f} "
                f"(Δ={diag.delta:+.4f} | {rel_txt})"
            )
        self._write_line("-" * 64)
        self._write_line("Artefatos Econométricos Gerados:")
        self._write_line(f"  Tabela Regressões : {regression_table_path}")
        self._write_line(f"  Coeficientes CSV  : {coefficients_csv_path}")
        self._write_line(f"  Forest Plot PDF   : {forest_plot_path}")
        self._write_line(f"Duração total     : {result.elapsed_seconds:.2f}s")
        self._write_line("-" * 64)

    def show_error(self, message: str) -> None:
        """Exibe mensagem formatada em caso de falha controlada."""
        self._write_line("-" * 64)
        self._write_line(f"ERRO     : {message}")
        self._write_line("-" * 64)

    def _write_line(self, text: str) -> None:
        self._stream.write(f"{text}\n")
        self._stream.flush()
