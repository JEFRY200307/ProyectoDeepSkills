# Plan por fases

Ciclo en cada fase: **planear → ejecutar → verificar**. Un commit al cerrar cada fase.

**Dónde se corre cada cosa:** el código y las pruebas se escriben en local. TabPFN corre en Google Colab Pro (2 sesiones L4), la extracción de tsfresh en AWS (CPU) y Kaggle sirve de apoyo. Los datos, features y resultados se guardan en Google Drive. Detalle y mediciones en [computo.md](computo.md).

## Fase 0: Base del proyecto ✅

- Estructura de carpetas, `AGENTS.md`, `.gitignore`.
- Papers en `paper/`, contexto de correos, datasets y referencias documentados.

## Fase 1: Lectura y entorno

- ~~Leer el PDF de TS2TabPFN y contrastarlo con `docs/papers.md`.~~ Hecho el 3 nov 2026.
- ~~Identificar los datasets exactos y el costo de cómputo del paper.~~ Hecho el 18 nov 2026 (`docs/datasets.md`).
- ~~Recorrer `references/TS2TabPFN/code/` y documentar el flujo.~~ Hecho: `docs/ejecucion.md` y decisiones #9–#15.
- ~~`requirements.txt` con las versiones exactas del `env.yaml` (Python 3.10, `uv`).~~ Hecho. `neurokit2` y `wfdb` se agregan en la Fase 3.
- ~~Código en `src/ts2tabpfn/` (datos, features, modelo, ejecución reanudable) con pruebas.~~ Hecho: 25 pruebas pasan; la de TabPFN real espera el `HF_TOKEN`.
- ~~Notebook de Colab y script de tsfresh para AWS.~~ Hecho: `notebooks/colab_runner.ipynb`, `scripts/extract_tsfresh.py`.
- ~~Descargar y verificar los datos de los autores.~~ Hecho: 134/134, sin NaN (decisión #14).
- ~~Verificación en Colab: TabPFN con GPU y calibración.~~ Hecho el 19 nov 2026 en L4 (`computo.md`). Se corrigieron un segfault de numba/stumpy (decisión #17) y la lentitud del preprocesamiento de TabPFN (decisión #18). T4 y A100 no se calibraron: la L4 resultó suficiente.

## Fase 2: Reproducir el experimento de clasificación completo (pedido de Diego) ✅

Hecha el 29 nov 2026: los 3 extractores reproducen a los autores sin diferencia significativa (Wilcoxon p = 0.221 / 0.543 / 0.691). Detalle en [resultados.md](resultados.md). Falta el correo a Diego.

El paper tiene dos experimentos: clasificación (TSC, 134 datasets) y regresión (TSER, 55). Se replica **TSC completo**: **3 extractores (catch22, tsfresh, MultiROCKET) × 134 datasets × 30 resamples** (decisión #7).

Orden de ejecución, pensado para tener un primer resultado pronto:
1. catch22 en los 134 datasets (~10 h en la RTX 3060 de los autores).
2. Los 3 extractores en los 7 datasets de ECG de UCR: `ECG200`, `ECG5000`, `ECGFiveDays`, `TwoLeadECG`, `CinCECGTorso`, `NonInvasiveFetalECGThorax1` y `NonInvasiveFetalECGThorax2`.
3. tsfresh en el resto, a medida que AWS entrega las features.
4. MultiROCKET en el resto (~199 h en la RTX 3060; es lo que marca el ritmo).

- Cada dataset se usa completo y con 30 resamples (decisiones #4 y #5).
- Estimación: ~2–2.5 días con 2 sesiones L4 + Kaggle y ~215–250 CU (`computo.md`).
- **Verificación:** comparar la accuracy, dataset por dataset, con `references/TS2TabPFN/tsc/results/Tab_{c22,multi,tsfresh}.csv`, y un test de Wilcoxon por extractor para verificar que no hay diferencia significativa con los autores. Las diferencias se explican en `docs/supuestos.md`.
- Entregable: tablas y gráficos en `results/`, y correo a Diego con el avance (primero catch22 + ECG, después el resto).

## Fase 3: Pipeline de ECG con PTB-XL (objetivo principal de la investigación)

Pregunta: con TabPFN 2.5 fijo, ¿qué clasifica mejor las superclases de PTB-XL: extractores genéricos, específicos de ECG o la combinación? Decisiones #20–#25 (29 nov 2026).

- **3.0 Datos ✅ (29 nov 2026).** 21 388 registros con superclase, sin pacientes compartidos entre folds; detalle en `datasets.md`. Código: `src/ts2tabpfn/ptbxl.py`, `scripts/prepare_ptbxl.py`. PTB-XL 1.0.3 a 100 Hz (y 500 Hz para el control de 3.2), en `data/raw/ptbxl/` con `SOURCE.md` (versión, fecha, SHA-256). Superclases NORM, MI, STTC, CD, HYP desde `scp_codes` + `scp_statements.csv` (`diagnostic_class`); se excluyen los registros sin superclase (criterio a verificar contra el código de ejemplo de PhysioNet antes de copiarlo). Folds oficiales: 1–8 train, 9 validación (solo revisión, nada se ajusta), 10 test. Señal cruda en mV, sin normalizar. Pruebas: formas, ningún `patient_id` compartido entre folds, distribución de etiquetas.
- **3.1 Genéricos ✅ (2 dic 2026)**, en la laptop: catch22 21 388 × 264 (19 min), MultiROCKET × 49 728 (13 min), tsfresh × 9 324 (~2.9 h de cómputo; 9 h de reloj por una suspensión). Tiempos en `results/ptbxl_extraction_times.csv`. (Código de la Fase 2, 12 derivaciones): catch22 (264 features), tsfresh (~9 300; imputación ajustada solo con train) y MultiROCKET (`fit` con train).
- **3.2 Específicos ✅ (2 dic 2026)**, en la laptop: `ecgfe` 21 388 × 12 (100 Hz 36 min, 500 Hz 41 min) y `nk` × 168 (100 Hz 142 min, 500 Hz 433 min); `src/ts2tabpfn/ecg_features.py`, decisiones #29 y #30, 13 pruebas. Control 100 vs 500 Hz en `results/ptbxl_specific_100_vs_500hz.csv`: `nk` es estable (Spearman ≥ 0.76, casi todas > 0.9); en `ecgfe` las duraciones y amplitudes cambian por completo (Spearman ≈ 0) porque la banda de la wavelet escala con la frecuencia. Plan original: `ECG_Feature_Extraction` adaptado a `src/` (12 features en III, aVL, aVF, V3; se corrigen el `range(20000)` fijo, los 500 Hz fijos y la API de neurokit2 0.3.0, citando el origen) y NeuroKit2 directo en las 12 derivaciones. Ambos a 100 Hz y, como control, a 500 Hz. Combinado: genérico + específico concatenados. ECGomics solo si su extractor es abierto.
- **3.3 Clasificación ✅ (10 dic 2026):** 250 unidades (10 conjuntos × 5 superclases × 5 semillas) en Colab, 117 en L4 y 133 en T4 con RAM alta (la T4 estándar de 12 GB no alcanza para MultiROCKET). Código: `src/ts2tabpfn/ptbxl_runner.py`, `scripts/run_ptbxl.py`, `notebooks/colab_ptbxl.ipynb`. Plan: 5 TabPFN binarios (uno por superclase, misma configuración que la Fase 2), contexto = folds 1–8. Métrica principal: AUC macro en el fold 10 (la del benchmark PTB-XL); además AUC por clase, F1 y tiempos. 5 semillas de TabPFN + intervalos bootstrap sobre el fold 10. Runner reanudable: un resultado por (extractor, superclase, semilla).
- **3.4 Análisis ✅ (10 dic 2026):** `scripts/analyze_ptbxl.py` → `results/ptbxl_auc_summary.csv`, `ptbxl_auc_paired.csv`, `ptbxl_auc.png`; decisión #31; detalle en `resultados.md`. Cómputo (plan original): calibración con ~500 registros antes de correr todo. Extracción de catch22/NeuroKit2 en local o Colab CPU, tsfresh en AWS (~260 000 series de 1 000 puntos), TabPFN en Colab L4 + Kaggle. Si un contexto de ~17 000 filas no entra en VRAM, se documenta y se consulta antes de reducir nada.
- **Verificación:** prueba por cada función nueva, sin pacientes compartidos, nada ajustado con el fold 10, revisar leakage si algo da demasiado bien. Resultados en `results/` (CSV + gráfico + commit).
- Nota: `references/ECG_Feature_Extraction/PTB-XL-ML.ipynb` no es un baseline válido (tarea binaria con `train_test_split` aleatorio, sin `strat_fold` ni separación por paciente).

## Fase 4: Comparación y reporte ✅ (11 dic 2026)

- **Reporte:** `report.html` en la raíz, generado por `scripts/build_report.py` desde los CSV de `results/` (plantilla `scripts/report_template.html`, ninguna cifra escrita a mano). Cubre la reproducción (Fase 2), PTB-XL genérico vs. específico vs. combinado (AUC, IC, comparaciones pareadas, control 100 vs. 500 Hz, revisión de leakage), costo de extracción y de TabPFN, y límites.
- README actualizado.
- Pendiente de la entrega (lo hace el usuario): enlace a Diego (USP) y respuesta al correo de DeepSkill para el certificado.
- HUCA y CODE-15 no se corrieron (quedan como trabajo futuro).

## Fuera de alcance (por ahora)

- Regresión (TSER, 55 datasets): ~72 h de GPU en la RTX 3060 de los autores. Si sobra tiempo, la primera candidata son los 3 datasets BIDMC de TSER (señales fisiológicas).
