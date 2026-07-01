# SmartSupplier AI v2 | GP Intelligence

**Engineering Intelligent Decisions**

Herramienta de clasificacion predictiva de riesgo de proveedores mediante red neuronal entrenada con datos reales de procurement.

## Descripcion

SmartSupplier AI clasifica proveedores en tres niveles de riesgo (Alto, Medio, Bajo) basandose en su historial operativo, sin depender de datos post-entrega (sin data leakage).

## Features del modelo (7)

| Feature | Descripcion |
|---|---|
| defect_rate | Unidades defectuosas / Cantidad |
| discount_pct | (Precio unitario - Negociado) / Unitario |
| cancelled_flag | 1 si orden fue cancelada |
| delay_vs_median | Dias de entrega vs mediana global |
| total_order_value | Cantidad x Precio negociado |
| order_month | Mes de la orden (estacionalidad) |
| categoria_entrega_encoded | 0=A tiempo, 1=Tardia, 2=Cancelada |

## Metricas del modelo

| Clase | F1 |
|---|---|
| Bajo | 0.99 |
| Medio | 0.93 |
| Alto | 0.73 |
| **Weighted** | **0.976** |

## Stack tecnologico

Python | TensorFlow/Keras | Scikit-learn | SMOTE | Streamlit | n8n | GitHub

## Estructura del repositorio

```
SmartSupplier_AI/
|-- app.py                    # App Streamlit principal
|-- requirements.txt          # Dependencias
|-- README.md                 # Este archivo
|-- models_saved/             # Artefactos del modelo (agregar manualmente)
|   |-- smartprocess_model.keras
|   |-- scaler.pkl
|   |-- features.pkl
|   |-- label_map.pkl
|   |-- config_api.json
|-- notebook/
|   |-- SmartSupplier_V2.ipynb  # Notebook de entrenamiento
|-- logo_gp.png               # Logo GP Intelligence
```

## Como ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Demo en Streamlit Cloud

[Agregar URL aqui despues del deploy]

## Autor

**Ines Margarita Gonzalez Ponton**
Ingeniera Industrial | Analista de Procesos | IA y Deep Learning

- Telefono: +57 323-2932832
- Correo: imgp802@outlook.es
- LinkedIn: linkedin.com/in/ines-margarita-gonzalez-ponton-295962205

**GP Intelligence | Engineering Intelligent Decisions**
