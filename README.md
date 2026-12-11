# ProyectoDeepSkills: TS2TabPFN aplicado a ECG

Reprodução do artigo **TS2TabPFN** (Merlin e Silva, 2026) e extensão a sinais de ECG, comparando a extração genérica de features (catch22, tsfresh, MultiROCKET) com extratores específicos de ECG, usando o **TabPFN 2.5** como classificador.

Este projeto tem dois objetivos:

1. **Pesquisa com o ICMC-USP** (Prof. Diego Furtado Silva): primeiro reproduzir um experimento do artigo e, se funcionar, passar a sinais fisiológicos.
2. **Projeto final do curso AI for Engineers (DeepSkill)**: reprodução de um artigo usando agentes de código.

## Relatório

**[`report.html`](report.html)** (em português): reprodução, resultados no PTB-XL, verificação de vazamento de dados, custo e limitações. É gerado a partir dos CSV de [`results/`](results/) com `python scripts/build_report.py`; nenhum número é escrito à mão.

## Resultados

- **Reprodução (Fase 2):** com catch22, tsfresh e MultiROCKET, as acurácias médias em 134 datasets × 30 resamples coincidem com as tabelas dos autores (diferenças ≤ 0,0001; Wilcoxon p = 0,22 / 0,69 / 0,54).
- **PTB-XL (Fase 3):** o NeuroKit2 (168 features de ECG) alcança AUC macro de 0,921 no fold 10. Supera o tsfresh (0,908) e o catch22 (0,897), e empata ou supera levemente o MultiROCKET (0,915, com 49 728 features). O melhor resultado é catch22 + NeuroKit2 (0,923).

## Status

| Fase | Descrição | Status |
|---|---|---|
| 0 | Base do projeto: estrutura, artigos, contexto, datasets documentados | ✅ Concluída |
| 1 | Leitura do artigo e do código de referência, ambiente, pipeline retomável e calibração no Colab | ✅ Concluída |
| 2 | Reproduzir o experimento de classificação completo: 3 extratores × 134 datasets × 30 resamples | ✅ Concluída |
| 3 | Pipeline de ECG: PTB-XL + extratores específicos | ✅ Concluída |
| 4 | Comparação genérico vs. específico + relatório | ✅ Concluída ([report.html](report.html)) |

Detalhes em [docs/plan-fases.md](docs/plan-fases.md) e [docs/resultados.md](docs/resultados.md).

## Estrutura

```
ProyectoDeepSkills/
├── report.html          Relatório final
├── AGENTS.md            Contexto e regras para agentes de código
├── CLAUDE.md            Aponta para AGENTS.md
├── paper/               PDFs dos artigos
├── docs/                Contexto, resumo dos artigos, datasets, plano e decisões
│   └── correos/         Capturas dos e-mails originais
├── data/
│   ├── raw/             Dados baixados (não versionados)
│   └── processed/       Features extraídas (não versionadas)
├── src/                 Código do projeto
├── scripts/             Execução: extração, TabPFN, análise e relatório
├── tests/               Testes automatizados (pytest)
├── notebooks/           Notebooks do Colab
├── results/             Tabelas e gráficos finais
└── references/          Repositórios de terceiros clonados (não versionados, ver docs/referencias.md)
```

## Documentos

A documentação interna de trabalho está em espanhol.

- [Contexto do projeto](docs/contexto.md): e-mails, pessoas e objetivo
- [Resumo dos artigos](docs/papers.md): TS2TabPFN e ECGomics
- [Datasets de ECG](docs/datasets.md): lista recomendada por Rafael da Costa Silva
- [Referências de código](docs/referencias.md): repositórios clonados e commits
- [Plano por fases](docs/plan-fases.md)
- [Plano de cômputo](docs/computo.md): Colab Pro, AWS, Kaggle e medições
- [Guia de execução](docs/ejecucion.md): código, ambiente local, Colab e AWS
- [Registro de decisões](docs/supuestos.md): cada decisão que o artigo não fixa, com sua fonte
- [Resultados detalhados](docs/resultados.md)

## Artigos

- Merlin, G. C.; Silva, D. F. *TS2TabPFN: Time Series Classification and Extrinsic Regression through Feature Extraction and a Tabular Foundation Model*. arXiv:2608.04174, 2026. Código: <https://github.com/gabrielcmerlin/TS2TabPFN>
- Zhang, D. et al. *ECGomics: An Open Platform for AI-ECG Digital Biomarker Discovery*. Health Data Science 6 (2026): 0427. <https://doi.org/10.34133/hds.0427>
