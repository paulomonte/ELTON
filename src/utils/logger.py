"""Configuração centralizada de logging para rastreabilidade do pipeline."""

from __future__ import annotations

import logging

from config import settings


def configure_logging(level: str | None = None) -> None:
    """Inicializa o logging global da aplicação."""
    resolved_level = (level or settings.LOG_LEVEL).upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)

    logging.basicConfig(
        level=numeric_level,
        format=settings.LOG_FORMAT,
        datefmt=settings.LOG_DATE_FORMAT,
        force=True,
    )
    # Evita poluição de logs internos de subsetting de fontes ao gerar PDFs vetoriais
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Retorna um logger nomeado para o módulo solicitante."""
    return logging.getLogger(name)
