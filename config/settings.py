"""Parâmetros configuráveis do projeto (Etapas 1, 2 e 3: FTP, Tratamento/EDA e Econometria)."""

from pathlib import Path

# Diretórios do projeto
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# Configurações padrão do servidor FTP oficial da RAIS (Etapa 1)
RAIS_FTP_SETTINGS: dict[str, object] = {
    "host": "ftp.mtps.gov.br",
    "port": 21,
    "username": "anonymous",
    "password": "",
    "remote_dir": "/pdet/microdados/RAIS/2017/",
    "filename": "PB2017.7z",
    "passive_mode": True,
    "timeout_seconds": 60,
    "max_retries": 3,
    "retry_backoff_seconds": 2.0,
    "chunk_size_bytes": 65536,
    "force_download": False,
}

# Mapeamento oficial do cabeçalho bruto RAIS 2017 (PB2017.txt) -> nomes padronizados
# Inclui 'Município' para clusterização dos erros-padrão na Etapa 3
RAW_COLUMN_MAPPING: dict[str, str] = {
    "Vl Remun Média Nom": "vl_remun_media_nom",
    "Idade": "idade",
    "Escolaridade após 2005": "grau_instr",
    "Sexo Trabalhador": "sexo_trab",
    "Raça Cor": "raca_cor",
    "CBO Ocupação 2002": "cbo_ocupacao_2002",
    "CNAE 2.0 Classe": "clas_cnae_20",
    "Tamanho Estabelecimento": "tamestab",
    "Vínculo Ativo 31/12": "vinculo_ativo_3112",
    "Município": "municipio",
}

# Ordem das colunas essenciais, geográficas (cluster) e derivadas salvas em data/processed/
ESSENTIAL_COLUMNS: tuple[str, ...] = (
    "vl_remun_media_nom",
    "idade",
    "grau_instr",
    "sexo_trab",
    "raca_cor",
    "cbo_ocupacao_2002",
    "clas_cnae_20",
    "tamestab",
    "vinculo_ativo_3112",
)

GEOGRAPHIC_COLUMNS: tuple[str, ...] = ("municipio",)

DERIVED_COLUMNS: tuple[str, ...] = (
    "anos_estudo",
    "ln_salario",
    "experiencia",
    "experiencia_quad",
)

# Equivalência de códigos de escolaridade RAIS pós-2005 -> anos de estudo (Mincer)
GRAU_INSTR_ANOS_ESTUDO: dict[int, int] = {
    1: 0,   # Analfabeto
    2: 2,   # Até 5ª Incompleto
    3: 4,   # 5ª Completo Fundamental
    4: 6,   # 6ª a 9ª Fundamental
    5: 8,   # Fundamental Completo
    6: 9,   # Médio Incompleto
    7: 11,  # Médio Completo
    8: 13,  # Superior Incompleto
    9: 15,  # Superior Completo
    10: 17, # Mestrado
    11: 21, # Doutorado
}

# Rótulos oficiais de escolaridade (RAIS pós-2005)
GRAU_INSTR_LABELS: dict[int, str] = {
    1: "Analfabeto",
    2: "Até 5ª Incompleto",
    3: "5ª Completo Fundamental",
    4: "6ª a 9ª Fundamental",
    5: "Fundamental Completo",
    6: "Médio Incompleto",
    7: "Médio Completo",
    8: "Superior Incompleto",
    9: "Superior Completo",
    10: "Mestrado",
    11: "Doutorado",
}

# Agrupamento educacional limpo para o gráfico de perfil idade-rendimento
GRAU_INSTR_PLOT_GROUPS: dict[int, str] = {
    1: "Até Fundamental Incompleto",
    2: "Até Fundamental Incompleto",
    3: "Até Fundamental Incompleto",
    4: "Até Fundamental Incompleto",
    5: "Fundamental Completo / Médio Inc.",
    6: "Fundamental Completo / Médio Inc.",
    7: "Médio Completo / Superior Inc.",
    8: "Médio Completo / Superior Inc.",
    9: "Superior Completo",
    10: "Pós-graduação (Mestrado/Doutorado)",
    11: "Pós-graduação (Mestrado/Doutorado)",
}

PLOT_EDUCATION_ORDER: tuple[str, ...] = (
    "Até Fundamental Incompleto",
    "Fundamental Completo / Médio Inc.",
    "Médio Completo / Superior Inc.",
    "Superior Completo",
    "Pós-graduação (Mestrado/Doutorado)",
)

# Rótulos oficiais de sexo (RAIS)
SEXO_LABELS: dict[int, str] = {
    1: "Masculino",
    2: "Feminino",
}

# Rótulos oficiais de raça/cor (RAIS)
RACA_COR_LABELS: dict[int, str] = {
    1: "Indígena",
    2: "Branca",
    4: "Preta",
    6: "Amarela",
    8: "Parda",
    9: "Não identificado",
}

# Faixas de porte do estabelecimento (padrão geral IBGE/RAIS a partir de tamestab)
TAMESTAB_PORTE_GROUPS: dict[int, str] = {
    2: "Microempresa (até 19)",
    3: "Microempresa (até 19)",
    4: "Microempresa (até 19)",
    5: "Pequena (20 a 99)",
    6: "Pequena (20 a 99)",
    7: "Média (100 a 499)",
    8: "Média (100 a 499)",
    9: "Grande (500+)",
    10: "Grande (500+)",
}

PORTE_ORDER: tuple[str, ...] = (
    "Microempresa (até 19)",
    "Pequena (20 a 99)",
    "Média (100 a 499)",
    "Grande (500+)",
)

# Códigos válidos de Raça/Cor na RAIS (1=Indígena, 2=Branca, 4=Preta, 6=Amarela, 8=Parda, 9=Não ident.)
VALID_RACA_COR_CODES: tuple[int, ...] = (1, 2, 4, 6, 8, 9)

# Valores textuais sentinela que representam dados ausentes/ignorados na RAIS
MISSING_SENTINELS: tuple[str, ...] = (
    "",
    "{ñ class}",
    "{n class}",
    "na",
    "nan",
    "null",
    "-1",
    "0000-1",
    "00000-1",
    "000000",
    "00000",
    "ignorado",
)

# Configurações padrão da Etapa 2 (Tratamento, Filtros Econômicos e EDA)
RAIS_PROCESSING_SETTINGS: dict[str, object] = {
    "raw_archive_filename": "PB2017.7z",
    "raw_member_filename": "PB2017.txt",
    "processed_filename": "rais_pb2017_tratada.csv",
    "summary_csv_filename": "resumo_sexo_escolaridade.csv",
    "porte_plot_filename": "distribuicao_ln_salario_porte.pdf",
    "idade_plot_filename": "perfil_idade_rendimento_escolaridade.pdf",
    "csv_separator": ";",
    "csv_encoding": "latin1",
    "chunk_size": 100_000,
    "active_link_code": 1,
    "min_age": 18,
    "max_age": 65,
    "min_wage_brl": 937.00,
    "schooling_start_age": 6,
    "clip_negative_experience": True,
    "drop_unidentified_race": False,
}

# Configurações padrão da Etapa 3 (Estimação Econométrica Progressiva + Forest Plot)
RAIS_ECONOMETRICS_SETTINGS: dict[str, object] = {
    "dependent_var": "ln_salario",
    "cluster_col": "municipio",
    "cluster_all_models": True,
    "confidence_level": 0.95,
    "reference_sex_code": 1,          # Masculino
    "reference_race_code": 2,         # Branca
    "reference_porte_label": "Microempresa (até 19)",
    "use_grouped_firm_size": True,
    "include_unidentified_race_in_forest_plot": False,
    "regression_table_filename": "tabela_regressoes_progressivas.csv",
    "coefficients_csv_filename": "coeficientes_detalhados.csv",
    "forest_plot_filename": "forest_plot_genero_raca.pdf",
}

# Configurações padrão de logging
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
