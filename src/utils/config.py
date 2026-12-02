"""Carregamento e validação das configurações a partir de config/ e variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from config import settings


def _parse_bool(value: str | bool) -> bool:
    """Converte strings de ambiente para booleano de forma segura."""
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "sim", "on"}:
        return True
    if normalized in {"0", "false", "no", "nao", "não", "off"}:
        return False
    raise ValueError(f"Valor booleano inválido: {value!r}")


@dataclass(frozen=True)
class FTPConfig:
    """Parâmetros de conexão, transferência e resiliência para o FTP da RAIS."""

    host: str
    port: int
    username: str
    password: str
    remote_dir: str
    filename: str
    passive_mode: bool = True
    timeout_seconds: int = 60
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    chunk_size_bytes: int = 65536
    force_download: bool = False

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("FTPConfig.host não pode ser vazio.")
        if self.port <= 0 or self.port > 65535:
            raise ValueError("FTPConfig.port deve estar entre 1 e 65535.")
        if not self.remote_dir.strip():
            raise ValueError("FTPConfig.remote_dir não pode ser vazio.")
        if not self.filename.strip():
            raise ValueError("FTPConfig.filename não pode ser vazio.")
        if self.timeout_seconds <= 0:
            raise ValueError("FTPConfig.timeout_seconds deve ser maior que zero.")
        if self.max_retries < 1:
            raise ValueError("FTPConfig.max_retries deve ser no mínimo 1.")
        if self.retry_backoff_seconds < 0:
            raise ValueError("FTPConfig.retry_backoff_seconds não pode ser negativo.")
        if self.chunk_size_bytes <= 0:
            raise ValueError("FTPConfig.chunk_size_bytes deve ser maior que zero.")

    @property
    def remote_path(self) -> str:
        """Retorna o caminho remoto completo normalizado com barras Unix."""
        base = self.remote_dir.rstrip("/")
        return f"{base}/{self.filename}"


@dataclass(frozen=True)
class ProcessingConfig:
    """Parâmetros econômicos, de limpeza e de análise exploratória (Etapa 2)."""

    raw_archive_filename: str = "PB2017.7z"
    raw_member_filename: str = "PB2017.txt"
    processed_filename: str = "rais_pb2017_tratada.csv"
    summary_csv_filename: str = "resumo_sexo_escolaridade.csv"
    porte_plot_filename: str = "distribuicao_ln_salario_porte.pdf"
    idade_plot_filename: str = "perfil_idade_rendimento_escolaridade.pdf"
    csv_separator: str = ";"
    csv_encoding: str = "latin1"
    chunk_size: int = 100_000
    active_link_code: int = 1
    min_age: int = 18
    max_age: int = 65
    min_wage_brl: float = 937.00
    schooling_start_age: int = 6
    clip_negative_experience: bool = True
    drop_unidentified_race: bool = False
    raw_column_mapping: Mapping[str, str] = field(
        default_factory=lambda: dict(settings.RAW_COLUMN_MAPPING)
    )
    essential_columns: tuple[str, ...] = field(
        default_factory=lambda: settings.ESSENTIAL_COLUMNS
    )
    geographic_columns: tuple[str, ...] = field(
        default_factory=lambda: settings.GEOGRAPHIC_COLUMNS
    )
    derived_columns: tuple[str, ...] = field(
        default_factory=lambda: settings.DERIVED_COLUMNS
    )
    grau_instr_anos_estudo: Mapping[int, int] = field(
        default_factory=lambda: dict(settings.GRAU_INSTR_ANOS_ESTUDO)
    )
    grau_instr_labels: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.GRAU_INSTR_LABELS)
    )
    grau_instr_plot_groups: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.GRAU_INSTR_PLOT_GROUPS)
    )
    plot_education_order: tuple[str, ...] = field(
        default_factory=lambda: settings.PLOT_EDUCATION_ORDER
    )
    sexo_labels: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.SEXO_LABELS)
    )
    raca_cor_labels: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.RACA_COR_LABELS)
    )
    tamestab_porte_groups: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.TAMESTAB_PORTE_GROUPS)
    )
    porte_order: tuple[str, ...] = field(
        default_factory=lambda: settings.PORTE_ORDER
    )
    valid_raca_cor_codes: tuple[int, ...] = field(
        default_factory=lambda: settings.VALID_RACA_COR_CODES
    )
    missing_sentinels: tuple[str, ...] = field(
        default_factory=lambda: settings.MISSING_SENTINELS
    )

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("ProcessingConfig.chunk_size deve ser maior que zero.")
        if self.min_age < 0 or self.max_age < self.min_age:
            raise ValueError("Faixa etária inválida em ProcessingConfig.")
        if self.min_wage_brl <= 0:
            raise ValueError("ProcessingConfig.min_wage_brl deve ser maior que zero.")
        if self.schooling_start_age < 0:
            raise ValueError(
                "ProcessingConfig.schooling_start_age não pode ser negativo."
            )


@dataclass(frozen=True)
class EconometricsConfig:
    """Parâmetros da Etapa 3: estimação progressiva, efeitos fixos e forest plot."""

    dependent_var: str = "ln_salario"
    cluster_col: str = "municipio"
    cluster_all_models: bool = True
    confidence_level: float = 0.95
    reference_sex_code: int = 1
    reference_race_code: int = 2
    reference_porte_label: str = "Microempresa (até 19)"
    use_grouped_firm_size: bool = True
    include_unidentified_race_in_forest_plot: bool = False
    regression_table_filename: str = "tabela_regressoes_progressivas.csv"
    coefficients_csv_filename: str = "coeficientes_detalhados.csv"
    forest_plot_filename: str = "forest_plot_genero_raca.pdf"
    sexo_labels: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.SEXO_LABELS)
    )
    raca_cor_labels: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.RACA_COR_LABELS)
    )
    tamestab_porte_groups: Mapping[int, str] = field(
        default_factory=lambda: dict(settings.TAMESTAB_PORTE_GROUPS)
    )
    porte_order: tuple[str, ...] = field(
        default_factory=lambda: settings.PORTE_ORDER
    )

    def __post_init__(self) -> None:
        if not (0.5 <= self.confidence_level < 1.0):
            raise ValueError(
                "EconometricsConfig.confidence_level deve estar em [0.5, 1.0)."
            )
        if not self.cluster_col.strip():
            raise ValueError("EconometricsConfig.cluster_col não pode ser vazio.")


@dataclass(frozen=True)
class PathConfig:
    """Caminhos locais padronizados pela arquitetura MVC do projeto."""

    project_root: Path
    raw_data_dir: Path
    processed_data_dir: Path
    outputs_dir: Path


@dataclass(frozen=True)
class AppConfig:
    """Agregador de configurações tipadas da aplicação."""

    ftp: FTPConfig
    paths: PathConfig
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    econometrics: EconometricsConfig = field(default_factory=EconometricsConfig)
    log_level: str = "INFO"


def load_config(environ: Mapping[str, str] | None = None) -> AppConfig:
    """Carrega parâmetros de config/settings.py aplicando overrides de variáveis de ambiente."""
    env = os.environ if environ is None else environ
    ftp_defaults = settings.RAIS_FTP_SETTINGS
    proc_defaults = settings.RAIS_PROCESSING_SETTINGS
    econ_defaults = settings.RAIS_ECONOMETRICS_SETTINGS

    ftp_config = FTPConfig(
        host=env.get("RAIS_FTP_HOST", str(ftp_defaults["host"])),
        port=int(env.get("RAIS_FTP_PORT", str(ftp_defaults["port"]))),
        username=env.get("RAIS_FTP_USERNAME", str(ftp_defaults["username"])),
        password=env.get("RAIS_FTP_PASSWORD", str(ftp_defaults["password"])),
        remote_dir=env.get("RAIS_FTP_REMOTE_DIR", str(ftp_defaults["remote_dir"])),
        filename=env.get("RAIS_FTP_FILENAME", str(ftp_defaults["filename"])),
        passive_mode=_parse_bool(
            env.get("RAIS_FTP_PASSIVE_MODE", bool(ftp_defaults["passive_mode"]))
        ),
        timeout_seconds=int(
            env.get("RAIS_FTP_TIMEOUT_SECONDS", str(ftp_defaults["timeout_seconds"]))
        ),
        max_retries=int(
            env.get("RAIS_FTP_MAX_RETRIES", str(ftp_defaults["max_retries"]))
        ),
        retry_backoff_seconds=float(
            env.get(
                "RAIS_FTP_RETRY_BACKOFF_SECONDS",
                str(ftp_defaults["retry_backoff_seconds"]),
            )
        ),
        chunk_size_bytes=int(
            env.get("RAIS_FTP_CHUNK_SIZE_BYTES", str(ftp_defaults["chunk_size_bytes"]))
        ),
        force_download=_parse_bool(
            env.get("RAIS_FORCE_DOWNLOAD", bool(ftp_defaults["force_download"]))
        ),
    )

    processing_config = ProcessingConfig(
        raw_archive_filename=env.get(
            "RAIS_RAW_ARCHIVE_FILENAME", str(proc_defaults["raw_archive_filename"])
        ),
        raw_member_filename=env.get(
            "RAIS_RAW_MEMBER_FILENAME", str(proc_defaults["raw_member_filename"])
        ),
        processed_filename=env.get(
            "RAIS_PROCESSED_FILENAME", str(proc_defaults["processed_filename"])
        ),
        summary_csv_filename=env.get(
            "RAIS_SUMMARY_CSV_FILENAME", str(proc_defaults["summary_csv_filename"])
        ),
        porte_plot_filename=env.get(
            "RAIS_PORTE_PLOT_FILENAME", str(proc_defaults["porte_plot_filename"])
        ),
        idade_plot_filename=env.get(
            "RAIS_IDADE_PLOT_FILENAME", str(proc_defaults["idade_plot_filename"])
        ),
        csv_separator=env.get(
            "RAIS_CSV_SEPARATOR", str(proc_defaults["csv_separator"])
        ),
        csv_encoding=env.get(
            "RAIS_CSV_ENCODING", str(proc_defaults["csv_encoding"])
        ),
        chunk_size=int(env.get("RAIS_CHUNK_SIZE", str(proc_defaults["chunk_size"]))),
        active_link_code=int(
            env.get("RAIS_ACTIVE_LINK_CODE", str(proc_defaults["active_link_code"]))
        ),
        min_age=int(env.get("RAIS_MIN_AGE", str(proc_defaults["min_age"]))),
        max_age=int(env.get("RAIS_MAX_AGE", str(proc_defaults["max_age"]))),
        min_wage_brl=float(
            env.get("RAIS_MIN_WAGE_BRL", str(proc_defaults["min_wage_brl"]))
        ),
        schooling_start_age=int(
            env.get(
                "RAIS_SCHOOLING_START_AGE",
                str(proc_defaults["schooling_start_age"]),
            )
        ),
        clip_negative_experience=_parse_bool(
            env.get(
                "RAIS_CLIP_NEGATIVE_EXPERIENCE",
                bool(proc_defaults["clip_negative_experience"]),
            )
        ),
        drop_unidentified_race=_parse_bool(
            env.get(
                "RAIS_DROP_UNIDENTIFIED_RACE",
                bool(proc_defaults["drop_unidentified_race"]),
            )
        ),
    )

    econometrics_config = EconometricsConfig(
        dependent_var=env.get(
            "RAIS_ECON_DEPENDENT_VAR", str(econ_defaults["dependent_var"])
        ),
        cluster_col=env.get(
            "RAIS_ECON_CLUSTER_COL", str(econ_defaults["cluster_col"])
        ),
        cluster_all_models=_parse_bool(
            env.get(
                "RAIS_ECON_CLUSTER_ALL_MODELS",
                bool(econ_defaults["cluster_all_models"]),
            )
        ),
        confidence_level=float(
            env.get(
                "RAIS_ECON_CONFIDENCE_LEVEL",
                str(econ_defaults["confidence_level"]),
            )
        ),
        reference_sex_code=int(
            env.get(
                "RAIS_ECON_REF_SEX_CODE",
                str(econ_defaults["reference_sex_code"]),
            )
        ),
        reference_race_code=int(
            env.get(
                "RAIS_ECON_REF_RACE_CODE",
                str(econ_defaults["reference_race_code"]),
            )
        ),
        reference_porte_label=env.get(
            "RAIS_ECON_REF_PORTE_LABEL",
            str(econ_defaults["reference_porte_label"]),
        ),
        use_grouped_firm_size=_parse_bool(
            env.get(
                "RAIS_ECON_USE_GROUPED_FIRM_SIZE",
                bool(econ_defaults["use_grouped_firm_size"]),
            )
        ),
        include_unidentified_race_in_forest_plot=_parse_bool(
            env.get(
                "RAIS_ECON_PLOT_UNIDENTIFIED_RACE",
                bool(econ_defaults["include_unidentified_race_in_forest_plot"]),
            )
        ),
        regression_table_filename=env.get(
            "RAIS_ECON_TABLE_FILENAME",
            str(econ_defaults["regression_table_filename"]),
        ),
        coefficients_csv_filename=env.get(
            "RAIS_ECON_COEFFICIENTS_FILENAME",
            str(econ_defaults["coefficients_csv_filename"]),
        ),
        forest_plot_filename=env.get(
            "RAIS_ECON_FOREST_PLOT_FILENAME",
            str(econ_defaults["forest_plot_filename"]),
        ),
    )

    raw_dir_env = env.get("RAIS_RAW_DATA_DIR")
    processed_dir_env = env.get("RAIS_PROCESSED_DATA_DIR")
    outputs_dir_env = env.get("RAIS_OUTPUTS_DIR")

    path_config = PathConfig(
        project_root=settings.PROJECT_ROOT,
        raw_data_dir=Path(raw_dir_env) if raw_dir_env else settings.RAW_DATA_DIR,
        processed_data_dir=(
            Path(processed_dir_env)
            if processed_dir_env
            else settings.PROCESSED_DATA_DIR
        ),
        outputs_dir=Path(outputs_dir_env) if outputs_dir_env else settings.OUTPUTS_DIR,
    )

    log_level = env.get("RAIS_LOG_LEVEL", settings.LOG_LEVEL).upper()
    return AppConfig(
        ftp=ftp_config,
        paths=path_config,
        processing=processing_config,
        econometrics=econometrics_config,
        log_level=log_level,
    )
