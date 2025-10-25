# 📊 Modelo de Propensión a Digitalidad - Grupo Mariposa

Modelo predictivo de **propensión a digitalidad** que identifica clientes con mayor probabilidad de realizar pedidos a través de canales digitales versus canales tradicionales (teléfono/vendedor).

## 🎯 Objetivo

Predecir la propensión de clientes a utilizar canales digitales para optimizar estrategias de digitalización y mejorar la eficiencia operativa.

## 📁 Estructura del Proyecto

```
├── exploracion_inicial.ipynb          # Análisis exploratorio de datos
├── modelacion_digitalidad.ipynb       # Pipeline de modelación con XGBoost
├── dashboard_mariposa.html            # Dashboard interactivo de resultados
├── infografia_modelo_final.html       # Infografía del modelo
├── prompt_presentacion_genspark.md    # Especificaciones de presentación
├── GRUPO-MARIPOSA-LOGO.webp          # Logo del cliente
└── Prueba Técnica DS.pdf             # Documento de prueba técnica
```

## 📈 Dataset

- **Registros**: 1,250,000 transacciones
- **Período**: Enero 2023 - Agosto 2024 (20 meses)
- **Granularidad**: Nivel de pedido (transaccional)
- **Variables**: 14 originales + features engineered
- **Países**: Ecuador, Guatemala, Perú, El Salvador

### Distribución del Target
- **DIGITAL**: 48% de los pedidos
- **NO DIGITAL** (Teléfono + Vendedor): 52% de los pedidos

## 🔧 Pipeline de Modelación

### 1. Feature Engineering
- **Cantidad de pedidos**: Experiencia acumulada del cliente
- **Días desde última orden**: Patrones de frecuencia de compra
- **Promedios móviles**: Últimos 3 pedidos (facturación, materiales, cajas, estrellas)

### 2. Análisis Estadístico
- **Test de Mann-Whitney U**: Diferencias significativas entre grupos
- **Correlación Biserial Punto**: Asociación lineal con target
- **Algoritmo mRMR**: Máxima relevancia, mínima redundancia

### 3. Modelado XGBoost
```python
XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    tree_method='hist',
    enable_categorical=True,
    max_depth=6,
    learning_rate=0.1,
    n_estimators=500
)
```

### 4. Validación Temporal
- **TRAIN**: Enero 2023 - Abril 2024 (80.9%)
- **TEST**: Mayo 2024 (5.2%)
- **OOT**: Junio - Agosto 2024 (14.0%)

## 🧪 Diseño A/B Testing

### Grupos Experimentales

| Grupo | Descripción | Tamaño | Intervención |
|-------|-------------|--------|--------------|
| **Piloto** | Q5 (alta propensión) + campaña | 5K-10K | ✅ Activa |
| **Control** | Q5 (alta propensión) | 5K-10K | ❌ Ninguna |
| **Control Aleatorio** | Selección aleatoria + campaña | 5K-10K | ✅ Activa |

### Métricas Clave
- **Tasa de Conversión a Digital**
- **Volumen de Pedidos Digitales**
- **Frecuencia de Uso Digital**
- **ROI de la Campaña**

## 🎨 Paleta de Colores Mariposa

- 🟠 **Orange**: `#FF7F00` (Principal)
- 🟢 **Lime Green**: `#8BC34A` (Positivos)
- 🔵 **Cyan**: `#00A8CC` (Métricas)
- 🟣 **Purple**: `#9C27B0` (Secundarios)
- 🟡 **Yellow**: `#FFC107` (Highlights)
- 🔵 **Navy**: `#003366` (Fondos)

## 🛠️ Tecnologías

- **Python**: Análisis y modelación
- **XGBoost**: Modelo de clasificación
- **Pandas/NumPy**: Manipulación de datos
- **Scikit-learn**: Feature engineering y validación
- **Plotly/Matplotlib**: Visualizaciones
- **Jupyter Notebook**: Desarrollo interactivo

## 📊 Resultados

- ✅ Modelo identifica clientes con alta propensión digital (Q5)
- ✅ Validación temporal muestra estabilidad del modelo
- ✅ Tasa de digitalidad crece monotónicamente por quintil
- ✅ Features temporales mejoran poder predictivo

## 🚀 Próximos Pasos

1. Implementar prueba piloto A/B Testing (5.5 meses)
2. Monitorear métricas de conversión digital
3. Evaluar ROI de campaña de digitalización
4. Escalar modelo a producción

## 📧 Contacto

Proyecto desarrollado para **Grupo Mariposa** - Octubre 2024

---

⚠️ **Nota**: Los datos no están incluidos en este repositorio por razones de confidencialidad.
