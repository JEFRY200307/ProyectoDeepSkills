# Resultados de la reproducción (Fase 2, clasificación)

Comparación con las tablas de los autores (`references/TS2TabPFN/tsc/results/Tab_*.csv`): media de los 30 resamples por dataset, victorias/empates/derrotas (empate si |diferencia| ≤ 0.0001) y test de Wilcoxon de rangos con signo sobre los datasets (§4.2). Generado con `scripts/compare_with_authors.py`; archivos en `results/`.

## catch22 + TabPFN (C22-TabPFN) ✅ completo

Corrido en Colab L4 el 19 nov 2026 (código `phase-1`, ver `compare_summary.csv`).

| | Nuestra | Autores |
|---|---|---|
| Datasets × resamples | 134 × 30 | 134 × 30 |
| Accuracy media | **0.7992** | **0.7993** |

- Diferencia media: **−0.0001**. Victorias/empates/derrotas: 32 / 60 / 42. **Wilcoxon p = 0.221**: no hay diferencia significativa con los autores.
- **2 743 de 4 020 resamples (68 %) dan exactamente la misma accuracy** que los autores.
- En los 108 datasets con ≤ 10 clases la diferencia máxima entre medias es 0.0023. Las diferencias mayores están en los 26 datasets con más de 10 clases (máx. Fungi, −0.0168; PigCVP, +0.0109): ahí `ManyClassClassifier` reparte las clases al azar y ni el código de los autores ni el nuestro fijan su semilla (`code/utils/utils_train.py:148`), así que no se espera coincidencia exacta.
- Gráfico: `results/compare_c22.png`. Detalle por dataset: `results/compare_c22.csv`.

**Conclusión:** C22-TabPFN queda reproducido.

## MultiROCKET + TabPFN (MultiROCKET-TabPFN) ✅ completo

Corrido del 19 al 25 nov 2026: 2 sesiones Colab L4 (shards 0 y 1) + Kaggle T4 para PhonemeSpectra (resamples 0–13) y NonInvasiveFetalECGThorax2 (los 30). Código `phase-1`; comparación generada en el commit indicado en `compare_summary.csv`.

| | Nuestra | Autores |
|---|---|---|
| Datasets × resamples | 134 × 30 | 134 × 30 |
| Accuracy media | **0.8632** | **0.8632** |

- Diferencia media: **+0.0001**. Victorias/empates/derrotas: 60 / 24 / 50. **Wilcoxon p = 0.543**: no hay diferencia significativa con los autores.
- Mediana de |diferencia| por dataset: 0.0012; percentil 95: 0.0077. Solo 5 datasets pasan de 0.01, y en 132 de 134 la diferencia cabe en 2 errores estándar de la media de los autores.
- 1 014 de 4 020 resamples (25 %) dan exactamente la misma accuracy. Se esperan menos coincidencias que con catch22 porque los kernels de MultiROCKET dependen de la semilla, que los autores no fijan (decisión #11).
- Las diferencias mayores son ruido esperable: BeetleFly (20 series de test: una serie = 0.05), Herring (64), SelfRegulationSCP2 (2 clases, accuracy ~0.5) y PigCVP / PigAirwayPressure (52 clases, `ManyClassClassifier` sin semilla, igual que en catch22).
- Los 7 datasets de ECG de UCR quedan a ≤ 0.0053 de los autores (ECG200: 0.902 vs. 0.907). Los resultados corridos en Kaggle (T4) también coinciden: NonInvasiveFetalECGThorax2 +0.0001, PhonemeSpectra +0.0042.
- El paper (§5) reporta 0.8627 de media; la tabla publicada de los autores (`Tab_multi.csv`) da 0.8632 sobre los mismos 134 datasets. Comparamos contra la tabla.
- Gráfico: `results/compare_multirocket.png`. Detalle por dataset: `results/compare_multirocket.csv`.

**Conclusión:** MultiROCKET-TabPFN queda reproducido.

## tsfresh + TabPFN (tsfresh-TabPFN) ✅ completo

Extracción: 134/134 sin NaN (AWS/Colab CPU; EigenWorms y MotorImagery por bloques, decisión #19). TabPFN: 2 sesiones Colab L4 (shards 0 y 1) + Kaggle T4 para LSST, del 23 al 29 nov 2026.

| | Nuestra | Autores |
|---|---|---|
| Datasets × resamples | 134 × 30 | 134 × 30 |
| Accuracy media | **0.8477** | **0.8478** |

- Diferencia media: **0.0000**. Victorias/empates/derrotas: 30 / 66 / 38. **Wilcoxon p = 0.691**: no hay diferencia significativa con los autores.
- **2 617 de 4 020 resamples (65 %) dan exactamente la misma accuracy.** Mediana de |diferencia| por dataset: 0.0001; percentil 95: 0.0051. Los 134 datasets quedan dentro de 2 errores estándar de la media de los autores.
- Solo 3 datasets pasan de 0.01: PigCVP (+0.0167) y PigArtPressure (+0.0135), con 52 clases (`ManyClassClassifier` sin semilla, como en catch22 y MultiROCKET), y MotorImagery (−0.0143). MotorImagery tiene 2 clases, 100 series de test y accuracy ~0.5 (casi azar), así que es muy sensible. Además tiene 49 728 features: con más de 500, TabPFN submuestrea features, y el orden de columnas de tsfresh depende del reparto en paralelo (`imap_unordered`), así que no es el mismo que el de los autores. Es una explicación plausible, no verificada.
- Los 7 datasets de ECG de UCR quedan a ≤ 0.0007 de los autores; 4 de ellos son idénticos en la media. LSST (corrido en Kaggle) +0.0009; EigenWorms (extraído por bloques) −0.0003.
- Gráfico: `results/compare_tsfresh.png`. Detalle por dataset: `results/compare_tsfresh.csv`.

**Conclusión:** tsfresh-TabPFN queda reproducido.

## Resumen de la Fase 2

| Extractor | Nuestra | Autores | Diferencia | W/T/L | Wilcoxon p |
|---|---|---|---|---|---|
| catch22 | 0.7992 | 0.7993 | −0.0001 | 32/60/42 | 0.221 |
| MultiROCKET | 0.8632 | 0.8632 | +0.0001 | 60/24/50 | 0.543 |
| tsfresh | 0.8477 | 0.8478 | 0.0000 | 30/66/38 | 0.691 |

El experimento de clasificación (TSC) de TS2TabPFN queda reproducido completo: 3 extractores × 134 datasets × 30 resamples, sin diferencias significativas con los autores. El orden entre extractores también coincide con las tablas de los autores (MultiROCKET > tsfresh > catch22), y MultiROCKET es el mejor, como dice el paper (§5).

## Fase 3: PTB-XL, extractores genéricos vs. específicos de ECG ✅ completo

**Pregunta:** con TabPFN 2.5 fijo (misma configuración que la Fase 2), ¿qué features clasifican mejor las 5 superclases diagnósticas de PTB-XL?

**Diseño** (decisiones #20–#31):
- **Datos:** PTB-XL 1.0.3. Contexto de TabPFN: folds 1–8 (17 084 registros). Test: fold 10 (2 158). Sin pacientes compartidos entre folds.
- **Modelo:** un TabPFN binario por superclase y 5 semillas.
- **Métrica:** AUC macro en el fold 10, con IC 95 % por bootstrap pareado (1 000 remuestreos).
- **Separación:** nada se ajusta con el fold 9 ni el 10.

Archivos: [`ptbxl_auc_summary.csv`](../results/ptbxl_auc_summary.csv), [`ptbxl_auc_paired.csv`](../results/ptbxl_auc_paired.csv), [`ptbxl_auc.png`](../results/ptbxl_auc.png). Se generan con `python scripts/analyze_ptbxl.py`.

![AUC macro en PTB-XL](../results/ptbxl_auc.png)

| Conjunto | Tipo | Features | AUC macro test [IC 95 %] | AUC macro val | F1 macro test |
|---|---|---|---|---|---|
| catch22 + nk | combinado | 432 | **0.923** [0.916, 0.930] | 0.929 | 0.726 |
| nk 500 Hz | específico | 168 | 0.921 [0.914, 0.929] | 0.929 | 0.724 |
| nk 100 Hz | específico | 168 | 0.921 [0.914, 0.928] | 0.928 | 0.725 |
| MultiROCKET + nk | combinado | 49 896 | 0.915 [0.908, 0.923] | 0.923 | 0.707 |
| MultiROCKET | genérico | 49 728 | 0.915 [0.908, 0.923] | 0.922 | 0.702 |
| tsfresh + nk | combinado | 9 492 | 0.914 [0.907, 0.922] | 0.921 | 0.703 |
| tsfresh | genérico | 9 324 | 0.908 [0.901, 0.916] | 0.917 | 0.692 |
| catch22 | genérico | 264 | 0.897 [0.889, 0.905] | 0.906 | 0.659 |
| ECG_Feature_Extraction 100 Hz | específico | 12 | 0.755 [0.741, 0.770] | 0.766 | 0.378 |
| ECG_Feature_Extraction 500 Hz | específico | 12 | 0.663 [0.648, 0.679] | 0.678 | 0.243 |

La desviación entre semillas es ≤ 0.001 de AUC en todos los conjuntos. La incertidumbre la domina la muestra de test, no TabPFN.

**Comparaciones pareadas** (diferencia de AUC macro, IC 95 %, p corregido por Holm):
- **nk vs. genéricos:** nk 100 Hz supera a tsfresh (+0.013 [0.008, 0.017], p = 0.013) y a catch22 (+0.024, p = 0.013).
  - Contra MultiROCKET la diferencia es +0.006 [0.002, 0.010], pero tras corregir por comparaciones múltiples queda en el límite (p = 0.06).
  - Con 168 features interpretables, nk empata o supera a extractores con 50 a 300 veces más columnas.
- **Combinar ayuda a los genéricos que no son MultiROCKET:**
  - catch22 + nk mejora a catch22 en +0.026 (p = 0.013). No es distinto de nk solo (+0.002 [0.000, 0.004], p = 0.16).
  - tsfresh + nk mejora a tsfresh en +0.006 (p = 0.013).
  - MultiROCKET + nk no cambia respecto de MultiROCKET (+0.0005, p = 0.49). Una explicación posible, sin verificar: con ~50 000 columnas, las 168 de nk pesan poco en el submuestreo de features que hace TabPFN.
- **Control de frecuencia:**
  - nk es igual a 100 y a 500 Hz (+0.0006, p = 0.57).
  - ECG_Feature_Extraction empeora a 500 Hz (−0.092, p = 0.013). Coincide con lo visto en 3.2: la banda que conserva su wavelet escala con la frecuencia, y a 500 Hz sus duraciones y amplitudes cambian por completo (#29).
- **ECG_Feature_Extraction** (el repo nombrado en el proyecto) queda muy por debajo de todo lo demás. Son 12 features calculadas solo en V3 y aVF; algunas, como el segmento ST de ~8 ms o el eje calculado con la media de toda la señal, son poco fisiológicas.

**Por superclase** (AUC de test, media de semillas): NORM y STTC son las más fáciles (~0.93–0.94 con los mejores conjuntos), y MI, CD y HYP rondan 0.90–0.92. El ranking entre conjuntos se mantiene en casi todas las clases.

**Revisión de leakage:**
- Las AUC están en el rango publicado para superclases de PTB-XL. Strodthoff et al. 2020 reportan ~0.87 con features wavelet + red y ~0.93 con las mejores redes convolucionales.
- Validación y test dan valores parecidos (val ≈ test + 0.007 en todos los conjuntos).
- La prueba `test_run_fits_on_train_only_saves_and_resumes` verifica que TabPFN nunca ve los folds 9 ni 10. La imputación de tsfresh y MultiROCKET se ajustaron solo con train (#24, #26).

**Costo:**
- **TabPFN:** ~1–17 min por unidad (`tabpfn_s_per_unit`). No es comparable entre conjuntos porque se mezclaron T4 y L4 (columna `gpus`).
- **Extracción en la laptop:**
  - catch22 19 min, MultiROCKET 13 min, nk 142 min (433 min a 500 Hz) y ECG_Feature_Extraction 36 min.
  - tsfresh figura con 546 min, pero ~5 h de eso fue la laptop suspendida; el cómputo real fue ~2.9 h.
