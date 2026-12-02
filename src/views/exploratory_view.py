"""Camada View: geração de gráficos exploratórios em formato vetorial (.pdf)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class ExploratoryView:
    """Renderiza gráficos vetoriais (.pdf) a partir dos dados preparados pelo Model."""

    def __init__(self) -> None:
        self._configure_publication_style()

    @staticmethod
    def _configure_publication_style() -> None:
        """Define tema limpo e fontes vetoriais TrueType incorporáveis em PDF."""
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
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

    def plot_ln_salario_by_firm_size(
        self,
        wage_by_firm_size: pd.DataFrame,
        firm_size_stats: pd.DataFrame,
        porte_order: Sequence[str],
        output_path: Path,
    ) -> Path:
        """Gera gráfico vetorial PDF da distribuição de ln_salario por porte do estabelecimento."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        present_order = [
            label
            for label in porte_order
            if label in set(wage_by_firm_size["porte_estabelecimento"].astype(str))
        ]
        if not present_order:
            raise ValueError(
                "Não há dados suficientes para plotar a distribuição por porte."
            )

        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        palette = sns.color_palette("viridis", n_colors=len(present_order))

        sns.violinplot(
            data=wage_by_firm_size,
            x="porte_estabelecimento",
            y="ln_salario",
            order=present_order,
            hue="porte_estabelecimento",
            hue_order=present_order,
            palette=palette,
            dodge=False,
            density_norm="width",
            inner=None,
            alpha=0.35,
            linewidth=1.0,
            cut=0,
            legend=False,
            ax=ax,
        )

        sns.boxplot(
            data=wage_by_firm_size,
            x="porte_estabelecimento",
            y="ln_salario",
            order=present_order,
            width=0.22,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#222222", "linewidth": 1.3},
            medianprops={"color": "#C0392B", "linewidth": 2.0},
            whiskerprops={"color": "#222222", "linewidth": 1.2},
            capprops={"color": "#222222", "linewidth": 1.2},
            ax=ax,
        )

        # Anota mediana e n pré-calculados pelo Model sobre cada faixa
        stats_lookup = {
            str(row["porte_estabelecimento"]): row
            for _, row in firm_size_stats.iterrows()
        }
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max + (y_max - y_min) * 0.14)

        for idx, porte_label in enumerate(present_order):
            row = stats_lookup.get(porte_label)
            if row is None or int(row["n_observacoes"]) == 0:
                continue
            med_ln = float(row["mediana_ln_salario"])
            med_brl = float(row["mediana_salario"])
            n_obs = int(row["n_observacoes"])
            ax.annotate(
                f"Mediana: {med_ln:.2f}\n(R$ {med_brl:,.0f})\nn = {n_obs:,}",
                xy=(idx, y_max + (y_max - y_min) * 0.02),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#222222",
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#F8F9FA",
                    "edgecolor": "#CCCCCC",
                    "alpha": 0.92,
                },
            )

        ax.set_title(
            "Distribuição do Log do Salário (ln_salario) por Porte do Estabelecimento",
            pad=14,
        )
        ax.set_xlabel("Faixa de Tamanho do Estabelecimento (IBGE / RAIS)", labelpad=8)
        ax.set_ylabel("ln(Remuneração Média Nominal em R$)", labelpad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        fig.text(
            0.01,
            0.01,
            "Fonte: Microdados RAIS 2017 (Paraíba - PB). Vínculos ativos em 31/12, idade 18-65 anos, remuneração >= R$ 937,00.",
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_age_earnings_profile(
        self,
        age_earnings_profile: pd.DataFrame,
        education_order: Sequence[str],
        output_path: Path,
    ) -> Path:
        """Gera gráfico vetorial PDF do perfil idade-rendimento por nível de escolaridade."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        present_groups = [
            grp
            for grp in education_order
            if grp in set(age_earnings_profile["escolaridade_grupo"].astype(str))
        ]
        if not present_groups:
            raise ValueError(
                "Não há dados suficientes para plotar o perfil idade-rendimento."
            )

        fig, (ax_brl, ax_ln) = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=(14.0, 5.8),
            sharex=True,
        )
        palette = sns.color_palette("colorblind", n_colors=len(present_groups))

        for color, group_label in zip(palette, present_groups):
            sub = age_earnings_profile[
                age_earnings_profile["escolaridade_grupo"].astype(str) == group_label
            ].sort_values("idade")
            if sub.empty:
                continue

            ages = sub["idade"].to_numpy()

            # Painel esquerdo: Rendimento Médio Nominal em R$
            ax_brl.plot(
                ages,
                sub["media_salario"].to_numpy(),
                label=group_label,
                color=color,
                linewidth=2.0,
            )
            ax_brl.fill_between(
                ages,
                np.maximum(sub["ic95_inf_salario"].to_numpy(), 0.0),
                sub["ic95_sup_salario"].to_numpy(),
                color=color,
                alpha=0.14,
            )

            # Painel direito: Log do Salário (validação visual da concavidade de Mincer)
            ax_ln.plot(
                ages,
                sub["media_ln_salario"].to_numpy(),
                label=group_label,
                color=color,
                linewidth=2.0,
            )
            ax_ln.fill_between(
                ages,
                sub["ic95_inf_ln_salario"].to_numpy(),
                sub["ic95_sup_ln_salario"].to_numpy(),
                color=color,
                alpha=0.14,
            )

        ax_brl.set_title("Rendimento Médio Nominal (R$) por Idade")
        ax_brl.set_xlabel("Idade (anos)")
        ax_brl.set_ylabel("Remuneração Média Nominal (R$)")
        ax_brl.grid(True, linestyle="--", alpha=0.5)

        ax_ln.set_title("Log do Salário (ln_salario) por Idade")
        ax_ln.set_xlabel("Idade (anos)")
        ax_ln.set_ylabel("Média de ln(Remuneração Média Nominal)")
        ax_ln.grid(True, linestyle="--", alpha=0.5)

        handles, labels = ax_brl.get_legend_handles_labels()
        fig.suptitle(
            "Perfil Idade-Rendimento por Escolaridade (com IC 95%)",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(3, len(labels)),
            frameon=True,
            bbox_to_anchor=(0.5, 0.04),
            fontsize=9,
        )
        fig.text(
            0.01,
            0.005,
            "Fonte: Microdados RAIS 2017 (Paraíba - PB). Vínculos ativos em 31/12, idade 18-65 anos, remuneração >= R$ 937,00.",
            fontsize=8,
            color="#555555",
        )
        fig.tight_layout(rect=(0.0, 0.13, 1.0, 0.94))
        fig.savefig(output_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        return output_path
