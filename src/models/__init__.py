"""Camada Model: ingestão, tratamento, EDA e modelagem econométrica."""

from src.models.data_model import DataModel
from src.models.rais_econometrics_model import (
    EconometricsResult,
    ModelSpecSummary,
    OvbDiagnostic,
    RaisEconometricsError,
    RaisEconometricsModel,
)
from src.models.rais_ftp_model import (
    DownloadResult,
    ProgressCallback,
    RaisDownloadError,
    RaisFTPModel,
    RaisIntegrityError,
)
from src.models.rais_processing_model import (
    CleaningAuditReport,
    EconomicSanityCheck,
    ProcessingResult,
    RaisProcessingError,
    RaisProcessingModel,
)

__all__ = [
    "DataModel",
    "DownloadResult",
    "ProgressCallback",
    "RaisDownloadError",
    "RaisFTPModel",
    "RaisIntegrityError",
    "CleaningAuditReport",
    "EconomicSanityCheck",
    "ProcessingResult",
    "RaisProcessingError",
    "RaisProcessingModel",
    "EconometricsResult",
    "ModelSpecSummary",
    "OvbDiagnostic",
    "RaisEconometricsError",
    "RaisEconometricsModel",
]
