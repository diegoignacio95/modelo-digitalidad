# Prompt para Genspark AI - Presentación Modelo de Propensión a Digitalidad

## Contexto General

Crea una presentación ejecutiva profesional sobre un **Modelo de Propensión a Digitalidad** que predice qué clientes tienen mayor probabilidad de realizar pedidos a través de canales digitales versus canales tradicionales (teléfono/vendedor).

---

## 🎨 PALETA DE COLORES MARIPOSA (OBLIGATORIA)

Utiliza exclusivamente esta paleta de colores en toda la presentación:

```
- Orange: #FF7F00 (Color principal - títulos y acentos importantes)
- Lime Green: #8BC34A (Gráficos y elementos positivos)
- Cyan: #00A8CC (Datos y métricas)
- Purple: #9C27B0 (Elementos secundarios)
- Yellow: #FFC107 (Highlights y llamadas de atención)
- Navy: #003366 (Texto principal y fondos oscuros)
- Charcoal: #2D3E50 (Texto secundario)
```

**Orden de prominencia visual**: Orange > Lime Green > Cyan > Purple > Yellow > Navy > Charcoal

---

## 📊 PERFIL DE LA BASE DE DATOS

### Características del Dataset:
- **Registros totales**: 1,250,000 transacciones
- **Período temporal**: Enero 2023 - Agosto 2024 (20 meses)
- **Granularidad**: Nivel de pedido (transaccional)
- **Variables totales**: 14 variables originales + features engineered

### Variables Originales:

#### **Identificadores:**
- `cliente_id`: ID único del cliente
- `agencia_id`: ID de la agencia
- `ruta_id`: ID de la ruta de distribución

#### **Variables Geográficas:**
- `pais_cd`: País (EC, GT, PE, SV)
- `region_comercial_txt`: Región comercial (11 categorías)

#### **Características del Cliente:**
- `tipo_cliente_cd`: MAYORISTA, MINIMARKET, TIENDA
- `madurez_digital_cd`: ALTA, MEDIA, BAJA
- `estrellas_txt`: Calificación del cliente (1-5 estrellas)
- `frecuencia_visitas_cd`: L, LM, LMI, LMV (frecuencia de visitas)

#### **Variables de Pedido:**
- `fecha_pedido_dt`: Fecha del pedido
- `canal_pedido_cd`: **VARIABLE TARGET** (DIGITAL, TELEFONO, VENDEDOR)
- `facturacion_usd_val`: Facturación en USD
- `materiales_distintos_val`: Cantidad de productos diferentes
- `cajas_fisicas`: Cantidad de cajas

### Distribución del Target:
- **DIGITAL**: 48% de los pedidos
- **NO DIGITAL** (Teléfono + Vendedor): 52% de los pedidos
- Target balanceado, ideal para modelado predictivo

---

## 🔄 PIPELINE COMPLETO DE MODELACIÓN

### **FASE 1: Feature Engineering**

Se crearon 3 tipos de features temporales por cliente:

1. **Cantidad de Pedidos** (`cantidad_pedidos`)
   - Row number por cliente ordenado por fecha
   - Captura la experiencia acumulada del cliente

2. **Días desde Última Orden** (`numero_dias_ultima_orden`)
   - Días transcurridos desde el pedido anterior
   - Identifica patrones de frecuencia de compra

3. **Promedios Móviles de Últimos 3 Pedidos** (excluyendo pedido actual)
   - `facturacion_usd_val_avg_last_3`
   - `materiales_distintos_val_avg_last_3`
   - `cajas_fisicas_avg_last_3`
   - `estrellas_txt_numeric_avg_last_3`
   - `numero_dias_ultima_orden_avg_last_3`
   - Capturan el comportamiento histórico reciente

**Total Features**: 24 variables (10 numéricas + 14 one-hot encoded)

---

### **FASE 2: Análisis Estadístico de Features**

Se aplicaron 3 métodos complementarios para evaluar la relevancia de features:

#### **2.1 Test de Mann-Whitney U (Wilcoxon Rank-Sum)**
- **Objetivo**: Detectar diferencias significativas entre grupos (Digital vs No Digital)
- **Resultado**: 2 de 8 features numéricas son estadísticamente significativas (p < 0.05)
- **Feature más significativa**: `estrellas_txt_numeric` (p ≈ 0.000)

#### **2.2 Correlación Biserial Punto**
- **Objetivo**: Medir asociación lineal entre features continuas y target binario
- **Resultado**: Correlaciones débiles (|r| < 0.3) para todas las features
- **Insight**: La relación no es lineal, justifica uso de modelos no lineales (XGBoost)

#### **2.3 Algoritmo mRMR (Minimum Redundancy Maximum Relevance)**
- **Objetivo**: Seleccionar features que maximicen relevancia y minimicen redundancia
- **Método**: Mutual Information (relevancia) + Correlación de Spearman (redundancia)
- **Ranking Top 3**:
  1. `estrellas_txt_numeric` (mRMR = 0.0285)
  2. `cantidad_pedidos` (mRMR = 0.0046)
  3. `materiales_distintos_val_avg_last_3` (mRMR = 0.0009)

**Matriz de Correlación de Spearman**: Baja redundancia entre features (mayoría < 0.3)

---

### **FASE 3: Modelado con XGBoost**

#### **Arquitectura del Modelo:**
```python
XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    tree_method='hist',
    enable_categorical=True,  # Soporte nativo para categóricas
    max_depth=6,
    learning_rate=0.1,
    n_estimators=500,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    random_state=42
)
```

#### **Ventajas del Modelo:**
- Soporte nativo para variables categóricas de alta cardinalidad (`ruta_id`: 1,598 categorías)
- No requiere One-Hot Encoding para categóricas
- Captura relaciones no lineales entre variables
- Robusto ante outliers y datos faltantes

#### **Feature Importance Top 5:**
1. Variable categórica de mayor importancia
2. `estrellas_txt_numeric`
3. `cantidad_pedidos`
4. Features de comportamiento reciente
5. Variables geográficas

---

### **FASE 4: Estrategia de Validación Temporal**

#### **Particiones:**
- **TRAIN**: Enero 2023 - Abril 2024 (16 meses) → 1,010,776 registros (80.9%)
- **TEST**: Mayo 2024 (1 mes) → 64,538 registros (5.2%)
- **OOT** (Out-of-Time): Junio - Agosto 2024 (3 meses) → 174,686 registros (14.0%)

#### **Justificación:**
- Validación temporal realista (simula predicción futura)
- OOT evalúa estabilidad del modelo en el tiempo
- Previene data leakage y overfitting temporal

---

### **FASE 5: Perfil de Clientes por Quintiles**

Se dividieron los clientes en 5 grupos (quintiles) según su propensión predicha:

| Quintil | Propensión | Tasa Digital Real | Interpretación |
|---------|-----------|-------------------|----------------|
| **Q1** | 0-20% | ~20-30% | Clientes con menor propensión digital |
| **Q2** | 20-40% | ~35-42% | Propensión baja-media |
| **Q3** | 40-60% | ~45-50% | Propensión media |
| **Q4** | 60-80% | ~52-60% | Propensión media-alta |
| **Q5** | 80-100% | ~65-75% | **Clientes digitales** (target de abordaje) |

#### **Características de Clientes Digitales (Q5):**
- Mayor cantidad de estrellas (calificación superior)
- Mayor historial de pedidos
- Mayor facturación promedio
- Comportamiento de compra más consistente

**Validación del Modelo**: ✅ La tasa de digitalidad crece monotónicamente de Q1 a Q5

---

## 🧪 DISEÑO DE A/B TESTING (PRUEBA PILOTO)

### **Objetivo del Experimento:**
Evaluar el impacto del modelo de propensión en dos dimensiones:
1. **Capacidad de abordaje**: ¿El modelo identifica clientes más "abordables"?
2. **Capacidad predictiva**: ¿El modelo predice correctamente la digitalidad?

---

### **DISEÑO EXPERIMENTAL CON 3 GRUPOS:**

#### **GRUPO 1: PILOTO (Modelo + Intervención)**
- **Selección**: Clientes del quintil Q5 (mayor propensión digital según modelo)
- **Tamaño sugerido**: 5,000 - 10,000 clientes
- **Intervención**: Campaña activa de digitalización (capacitación, incentivos, soporte)
- **Objetivo**: Medir la conversión a canal digital CON modelo + abordaje

#### **GRUPO 2: CONTROL (Modelo SIN Intervención)**
- **Selección**: Clientes del quintil Q5 (misma propensión que Piloto)
- **Tamaño sugerido**: 5,000 - 10,000 clientes
- **Intervención**: NINGUNA (comportamiento natural)
- **Objetivo**: Medir la conversión natural de clientes con alta propensión

#### **GRUPO 3: CONTROL ALEATORIO (Baseline)**
- **Selección**: Clientes seleccionados ALEATORIAMENTE (sin considerar modelo)
- **Tamaño sugerido**: 5,000 - 10,000 clientes
- **Intervención**: Campaña activa de digitalización (igual que Piloto)
- **Objetivo**: Medir la conversión promedio sin segmentación por modelo

---

### **COMPARACIONES CLAVE:**

#### **Comparación 1: PILOTO vs CONTROL**
**Objetivo**: Medir la **capacidad de abordaje** del modelo

- **Hipótesis**: Los clientes de Q5 con intervención (Piloto) tendrán mayor conversión que sin intervención (Control)
- **Métrica**: Tasa de Conversión a Digital
- **Fórmula**:
  ```
  Lift de Abordaje = (Tasa_Piloto - Tasa_Control) / Tasa_Control × 100%
  ```
- **Interpretación**:
  - Lift > 20%: Excelente capacidad de abordaje
  - Lift 10-20%: Buena capacidad de abordaje
  - Lift < 10%: Capacidad limitada

**Ejemplo:**
- Tasa Piloto = 45% digitalizados
- Tasa Control = 35% digitalizados
- Lift = (45% - 35%) / 35% = **28.6% de mejora**

---

#### **Comparación 2: PILOTO vs CONTROL ALEATORIO**
**Objetivo**: Medir la **capacidad predictiva** del modelo en producción

- **Hipótesis**: Los clientes seleccionados por el modelo (Q5) tienen mayor propensión innata que clientes aleatorios
- **Métrica**: Tasa de Conversión a Digital
- **Fórmula**:
  ```
  Lift Predictivo = (Tasa_Piloto - Tasa_Control_Aleatorio) / Tasa_Control_Aleatorio × 100%
  ```
- **Interpretación**:
  - Lift > 50%: Excelente poder predictivo
  - Lift 30-50%: Buen poder predictivo
  - Lift < 30%: Poder limitado

**Ejemplo:**
- Tasa Piloto = 45% digitalizados
- Tasa Control Aleatorio = 25% digitalizados
- Lift = (45% - 25%) / 25% = **80% de mejora**

---

### **MÉTRICAS A MONITOREAR:**

#### **Métricas Primarias:**
1. **Tasa de Conversión a Digital** (% de clientes que adoptaron canal digital)
2. **Volumen de Pedidos Digitales** (cantidad absoluta de pedidos por canal digital)
3. **Frecuencia de Uso Digital** (pedidos digitales / total pedidos por cliente)

#### **Métricas Secundarias:**
4. **Facturación Digital** (monto en USD de pedidos digitales)
5. **Tiempo de Adopción** (días hasta el primer pedido digital)
6. **Retención Digital** (% que sigue usando canal digital después de 3 meses)
7. **Satisfacción del Cliente** (encuestas post-intervención)

#### **Métricas de Costo-Beneficio:**
8. **ROI de la Campaña**:
   ```
   ROI = (Beneficio_Adicional - Costo_Campaña) / Costo_Campaña × 100%
   ```
9. **Costo por Conversión**:
   ```
   CPC = Costo_Total_Campaña / Cantidad_Clientes_Convertidos
   ```

---

### **DURACIÓN Y TIMELINE:**

#### **Fase 1: Preparación (2 semanas)**
- Selección de clientes y asignación a grupos
- Diseño de materiales de campaña
- Setup de tracking y monitoreo

#### **Fase 2: Ejecución (3 meses)**
- Implementación de intervenciones
- Monitoreo semanal de métricas
- Ajustes tácticos si es necesario

#### **Fase 3: Seguimiento Post-Campaña (2 meses)**
- Evaluación de retención digital
- Análisis de impacto a largo plazo

#### **Fase 4: Análisis y Reporte (2 semanas)**
- Análisis estadístico de resultados
- Cálculo de significancia estadística
- Presentación de hallazgos y recomendaciones

**Duración Total**: 5.5 meses

---

### **CONSIDERACIONES ESTADÍSTICAS:**

#### **Tamaño de Muestra:**
Para detectar un lift del 20% con 95% de confianza y 80% de poder estadístico:
- Mínimo: 3,000 clientes por grupo
- Recomendado: 5,000 - 10,000 clientes por grupo

#### **Tests Estadísticos a Aplicar:**
- **Test de Proporciones** (Chi-cuadrado o Z-test) para comparar tasas de conversión
- **Intervalos de Confianza** del 95% para estimar el rango del lift
- **Test de Significancia**: p-value < 0.05 para rechazar H0

#### **Control de Variables Confusoras:**
- Balancear grupos por: región, tipo de cliente, facturación histórica
- Análisis de sensibilidad por segmentos
- Monitorear factores externos (campañas paralelas, estacionalidad)

---

## 📊 ESTRUCTURA SUGERIDA PARA LA PRESENTACIÓN

### **Slide 1: Portada**
- Título: "Modelo de Propensión a Digitalidad + Prueba Piloto A/B Testing"
- Usar color Orange (#FF7F00) como principal
- Fondo Navy (#003366) o Charcoal (#2D3E50)

### **Slide 2: Contexto del Negocio**
- Problema: Baja adopción de canales digitales
- Oportunidad: Identificar clientes con alta propensión digital
- Dataset: 1.25M transacciones, 20 meses de data

### **Slide 3: Perfil de Datos**
- Tabla resumen de variables
- Gráfico de distribución del target (pie chart con Lime Green y Orange)
- Destacar balance de clases

### **Slide 4: Pipeline de Modelación (Diagrama de Flujo)**
```
Feature Engineering → Análisis Estadístico → Modelado XGBoost → Validación Temporal → Perfilamiento
```
- Usar Cyan para cada fase
- Iconos representativos

### **Slide 5: Feature Engineering**
- Explicar las 3 categorías de features creadas
- Tabla con ejemplos
- Destacar importancia de ventanas temporales

### **Slide 6: Análisis Estadístico**
- Resultados de los 3 métodos (Wilcoxon, Biserial, mRMR)
- Gráfico del ranking mRMR (usar Lime Green para top features)

### **Slide 7: Modelo XGBoost**
- Arquitectura y parámetros principales
- Gráfico de Feature Importance (top 10)
- Usar Purple para resaltar features importantes

### **Slide 8: Diseño A/B Testing - Overview**
- Diagrama con los 3 grupos (iconos de personas)
- Piloto (Orange), Control (Charcoal), Control Aleatorio (Cyan)
- Tamaños de muestra y duración

### **Slide 9: Comparaciones Clave**
- Diagrama visual de Piloto vs Control
- Diagrama visual de Piloto vs Control Aleatorio
- Fórmulas de lift claramente destacadas

### **Slide 10: Métricas a Monitorear**
- Dashboard mockup con las métricas principales
- Usar Yellow para highlights
- Separar métricas primarias y secundarias

### **Slide 11: Next Steps**
- Acciones inmediatas
- Timeline de implementación
- Requerimientos de recursos

### **Slide 12: Conclusión**
- 3 key takeaways
- Call to action
- Contacto

---

## 🎯 TONOS Y ESTILO DE LA PRESENTACIÓN

### **Tono:**
- Profesional y ejecutivo
- Data-driven (basado en números y evidencia)
- Orientado a acción y resultados
- Optimista pero realista

### **Estilo Visual:**
- Minimalista y limpio
- Uso consistente de la paleta Mariposa
- Gráficos claros con anotaciones
- Balance entre texto y visuales (regla 60/40)

### **Lenguaje:**
- Evitar jerga técnica excesiva
- Explicar conceptos complejos de forma simple
- Usar analogías cuando sea apropiado
- Resaltar insights, no solo datos

---

## ⚠️ INSTRUCCIONES IMPORTANTES PARA GENSPARK AI

1. **OBLIGATORIO**: Usar solo la paleta Mariposa especificada
2. **OBLIGATORIO**: Incluir todos los números y métricas mencionados
3. **OBLIGATORIO**: Explicar claramente el diseño A/B con los 3 grupos
4. **Sugerido**: Incluir iconos y diagramas visuales
5. **Sugerido**: Agregar notas del presentador en cada slide
6. **Formato**: PowerPoint o Google Slides compatible
7. **Extensión**: 15-18 slides (no más de 20)

---

## 📌 OUTPUT ESPERADO

Una presentación ejecutiva de alta calidad que:
- Explique el problema de negocio y la solución
- Detalle el pipeline completo de modelación
- Presente resultados del modelo de forma clara
- Explique el diseño A/B testing con visuales claros
- Sea comprensible para audiencia ejecutiva (no técnica)
- Inspire confianza en el modelo y el experimento
- Facilite la toma de decisión de implementar la prueba piloto

---

**Fecha de Creación**: Octubre 2025
**Audiencia**: Directores y Gerentes de Marketing/Ventas/Digital
**Duración Estimada de Presentación**: 20-30 minutos
