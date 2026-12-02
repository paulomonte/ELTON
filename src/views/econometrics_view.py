"""Camada View: geração do Forest Plot vetorial (.pdf) comparando M2 vs. M3."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class EconometricsView:
    """Renderiza visualizações econométricas vetoriais (.pdf) a partir dos resultados do Model."""

    def __init__(self) -> None:
        self._configure_publication_style()

    @staticmethod
    def _configure_publication_style() -> None:
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
        plt.rcParams.update(
            {
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.titleweight": "bold",
                "figure.facecolor": "white",
                "axes.facecolor": "white",
            }
        )

    def plot_gender_race_forest_plot(
        self,
        forest_plot_data: pd.DataFrame,
        output_path: Path,
    ) -> Path:
        """Gera forest plot vetorial PDF comparando diferenciais de gênero e raça (M2 vs. M3)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if forest_plot_data.empty:
            raise ValueError(
                "Não há coeficientes de gênero/raça disponíveis para gerar o forest plot."
            )

        ordered_labels = list(dict.fromkeys(forest_plot_data["label"].astype(str)))
        n_labels = len(ordered_labels)
        y_positions = {label: n_labels - 1 - idx for idx, label in enumerate(ordered_labels)}

        model_specs = [
            (
                "M2",
                "Modelo 2: Sem EF de Ocupação/Setor (Controles Demog. + Firma)",
                "#1F77B4",
                "o",
                0.15,
            ),
            (
                "M3",
                "Modelo 3: Com EF de Ocupação (CBO) e Setor (CNAE)",
                "#D95F02",
                "D",
                -0.15,
            ),
        ]

        fig_height = max(5.6, 1.05 * n_labels + 2.0)
        fig, ax = plt.subplots(figsize=(11.8, fig_height))

        # Linha vertical de efeito nulo (sem diferencial salarial)
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, zorder=1)

        min_x = min(float(forest_plot_data["ci_low"].min()), -0.05)
        max_x = max(float(forest_plot_data["ci_high"].max()), 0.05)
        span_x = max(max_x - min_x, 0.2)

        for model_key, legend_label, color, marker, y_offset in model_specs:
            sub = forest_plot_data[forest_plot_data["model_key"] == model_key]
            if sub.empty:
                continue

            xs = sub["coef"].to_numpy(dtype=float)
            ci_low = sub["ci_low"].to_numpy(dtype=float)
            ci_high = sub["ci_high"].to_numpy(dtype=float)
            xerr_low = np.maximum(xs - ci_low, 0.0)
            xerr_high = np.maximum(ci_high - xs, 0.0)
            ys = np.array([y_positions[str(lbl)] + y_offset for lbl in sub["label"]])

            ax.errorbar(
                xs,
                ys,
                xerr=np.vstack([xerr_low, xerr_high]),
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=2.0,
                capsize=4.5,
                capthick=1.6,
                markersize=7.0,
                label=legend_label,
                zorder=3,
            )

            for (_, row), y_val in zip(sub.iterrows(), ys):
                coef = float(row["coef"])
                high = float(row["ci_high"])
                stars = str(row.get("stars", ""))
                pct = float(row["pct_effect"]) if pd.notna(row.get("pct_effect")) else (
                    (np.exp(coef) - 1.0) * 100.0
                )
                ax.annotate(
                    f"{coef:+.3f}{stars} ({pct:+.1f}%)",
                    xy=(high + span_x * 0.025, y_val),
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=color,
                    fontweight="normal",
                    bbox={
                        "boxstyle": "round,pad=0.12",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.88,
                    },
                    zorder=4,
                )

        # Separador visual entre o bloco de Gênero e o bloco de Raça/Cor
        gender_labels = set(
            forest_plot_data.loc[forest_plot_data["group"] == "Gênero", "label"].astype(str)
        )
        race_labels = set(
            forest_plot_data.loc[forest_plot_data["group"] == "Raça/Cor", "label"].astype(str)
        )
        if gender_labels and race_labels:
            min_gender_y = min(y_positions[lbl] for lbl in gender_labels)
            max_race_y = max(y_positions[lbl] for lbl in race_labels)
            if min_gender_y > max_race_y:
                ax.axhline(
                    (min_gender_y + max_race_y) / 2.0,
                    color="#BBBBBB",
                    linestyle=":",
                    linewidth=1.1,
                    zorder=1,
                )

        ax.set_yticks([y_positions[lbl] for lbl in ordered_labels])
        ax.set_yticklabels(ordered_labels, fontsize=10)
        ax.set_xlim(min_x - span_x * 0.08, max_x + span_x * 0.42)
        ax.set_ylim(-0.65, n_labels - 0.35)

        ax.set_title(
            "Diferencial Salarial de Gênero e Raça/Cor: Antes vs. Depois dos Efeitos Fixos (CBO e CNAE)",
            pad=16,
            fontsize=12.5,
        )
        ax.set_xlabel(
            "Coeficiente estimado em ln(Salário) com IC 95% (em parênteses: efeito percentual exato)",
            labelpad=10,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.grid(axis="y", visible=False)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=1,
            frameon=True,
            fontsize=9.5,
        )

        fig.text(
            0.01,
            0.01,
            (
                "Fonte: Microdados RAIS 2017 (Paraíba - PB). Erros-padrão clusterizados por município. "
                "Categorias de referência: Masculino (gênero) e Branca (raça/cor). "
                "Significância: * p<0,10; ** p<0,05; *** p<0,01."
            ),
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path
