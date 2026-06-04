# Material suplementario del TFG

## Estudio computacional de biomarcadores microbianos en la enfermedad ateroesclerótica

Autora: Nina Souto Blanco  
Universidad de Málaga  
Facultad de Ciencias  
Grado en Bioquímica  

## Descripción general

Este depósito reúne el material suplementario asociado al Trabajo de Fin de Grado **"Estudio computacional de biomarcadores microbianos en la enfermedad ateroesclerótica"**. El contenido permite documentar el flujo de trabajo computacional desarrollado para la clasificación ordinal de muestras de microbiota fecal según la severidad de la patología ateroesclerótica y para la identificación de taxones candidatos a biomarcadores.

## Contenido del depósito

- `README.md`: descripción general del material depositado.
- `MANIFEST.txt`: inventario de archivos y función de cada uno.
- `v6_orf_fecal_biomarkers.py`: script principal del flujo de análisis.
- `v6_orf_fecal_slurm.sh`: script de envío y ejecución en el entorno HPC Picasso mediante SLURM.
- `pyproject.toml`: declaración del proyecto y dependencias principales.
- `requirements.txt`: listado detallado de dependencias del entorno.
- `report_mfecal.json`: informe de consistencia de los datos de entrada.
- `metrics_summary.csv`: resumen global de las métricas de validación.
- `metrics_by_fold.csv`: métricas por iteración de validación cruzada.
- `predictions.csv`: predicciones out-of-fold del modelo.
- `confusion_matrix.csv`: matriz de confusión acumulada.
- `selected_features.csv`: taxones retenidos tras la selección de características.
- `importances_perm_selected.csv`: importancia global por permutación.
- `biomarkers_top10_by_severity.csv`: resumen de biomarcadores por categoría.
- `biomarkers_class_0.csv` a `biomarkers_class_4.csv`: resultados detallados por clase.

## Datos de entrada no redistribuidos

Los datos originales de abundancias, metadatos y taxonomía empleados en este trabajo proceden del estudio de **Zhang et al. (2022)** y **no se redistribuyen en este depósito**, al tratarse de material de terceros. Para reproducir completamente el análisis, dichos archivos deben obtenerse a partir de la fuente original citada en la memoria del TFG.

En consecuencia, este depósito incluye exclusivamente:

1. material elaborado en el marco del TFG;
2. scripts de ejecución y documentación técnica;
3. resultados derivados del análisis.

## Configuración final del flujo de trabajo

La ejecución final del análisis se realizó con la siguiente configuración:

- Python 3.9.13
- `orf==0.2.0`
- `pseudocount = 1e-6`
- `prevalence-min = 10`
- `topk-var = 300`
- `cv-splits = 5`
- `perm-n-repeats = 5`
- `seed = 42`
- `max_features = 0.42`
- `balance = bagging`
- `balance-repeats = 30`
- `balance-target = min`
- `decode = argmax`
- `n_estimators = 1000`
- `min_samples_leaf = 2`

## Entorno de ejecución

El flujo de trabajo se ejecutó en el clúster Picasso de la Universidad de Málaga mediante SLURM, utilizando un entorno controlado con módulo `python/3.9.13`, un entorno virtual específico y un script de envío independiente para asegurar la trazabilidad de las ejecuciones.

## Nota sobre reproducibilidad

Este material permite reproducir la lógica computacional del flujo de trabajo y verificar la configuración empleada. La reproducción completa del análisis requiere disponer también de los datos de entrada originales, que no se incluyen aquí por restricciones de redistribución.
