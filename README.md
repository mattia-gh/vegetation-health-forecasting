# Forecasting Vegetation Health from Satellite Time Series

Previsione probabilistica multi-orizzonte e multi-quantile ($\tau \in \{0.1, 0.5, 0.9\}$) dello stato della vegetazione (**NDVI**, **GNDVI**, **EVI**) a partire da serie temporali satellitari Sentinel-2 e covariate meteorologiche sul benchmark **GreenEarthNet**.

---

## Panoramica del Progetto

Il monitoraggio della salute della vegetazione tramite telerilevamento ottico è spesso ostacolato dalla copertura nuvolosa, che rende irregolari le acquisizioni satellitari valide (*clear-sky*). L'obiettivo di questo progetto è sviluppare e confrontare architetture di Deep Learning in **PyTorch** capaci di prevedere i valori futuri di tre indici spettrali di vegetazione nei **3 successivi passaggi *clear-sky***, stimando contemporaneamente l'incertezza predittiva tramite regressione quantilica.

### Specifiche del Task
* **Target (`forecast_window = 3`):** 3 acquisizioni *clear-sky* future per ciascuno dei 3 indici:
  * `avg_NDVI_clear_sky` (Normalized Difference Vegetation Index)
  * `avg_GNDVI_clear_sky` (Green Normalized Difference Vegetation Index)
  * `avg_EVI_clear_sky` (Enhanced Vegetation Index)
* **Output probabilistico:** 3 quantili $\tau \in \{0.1, 0.5, 0.9\}$ per ciascuno step e indice (tensore di output `(B, 3, 3, 3)`).
* **Funzione di perdita:** Multi-Quantile **Pinball Loss** calcolata nello spazio normalizzato `standardization_arcsinh`.

---

## Struttura del Dataset

Il benchmark è suddiviso in quattro partizioni disgiunte per valutare sia la generalizzazione *in-distribution* sia la robustezza *out-of-distribution* nel tempo e nello spazio:

| Split | Cartella | Aree | Descrizione |
| :--- | :--- | :---: | :--- |
| **Train** | `train_multi_output_clear_sky` | 84 | Addestramento e calcolo dello `scaler.json` |
| **Validation (ID)** | `val_chopped_multi_output_clear_sky` | 80 | Validazione *In-Distribution* per *model selection* |
| **Test OOD-Temporal** | `ood-t_chopped_multi_output_clear_sky` | 80 | Generalizzazione su intervalli temporali non visti |
| **Test OOD-Spatial** | `ood-s_chopped_multi_output_clear_sky` | 50 | Generalizzazione su aree geografiche/climatiche non viste |

### Feature e Rappresentazione delle Finestre
Ogni campione rappresenta una finestra temporale scorrevole (`step = 4` giorni) con sequenze a lunghezza variabile:
* **Storico (`history`):** sequenza passata $(T_{\text{past}}, 21)$ composta da 18 covariate meteorologiche/temporali (vento, umidità, irradianza solare, precipitazioni, pressione, temperature min/avg/max, copertura nuvolosa, codifica di Fourier del giorno dell'anno) e dalle 3 osservazioni storiche degli indici (mascherate nei giorni nuvolosi).
* **Futuro (`future`):** sequenza futura $(T_{\text{fut}}, 18)$ contenente le covariate meteorologiche/temporali con rumore sintetico (`noise_percentage = 0.1`) e gli indici temporali esatti (`future_target_positions`) in cui ricadono i 3 passaggi *clear-sky* da prevedere.
* **Normalizzazione:** `standardization_arcsinh` parametrizzata esclusivamente su `mean` e `var` del training set:
  $$z = \text{arcsinh}\left(\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}\right)$$

---

## Architetture Implementate

1. **Baseline — `VegetationGRUForecaster`:**
   * **Encoder GRU:** codifica la sequenza storica concatenando feature normalizzate e maschere binarie di validità (`42` canali per giorno).
   * **Decoder GRU:** evolve lo stato latente lungo le covariate meteorologiche future (`36` canali per giorno).
   * **Temporal Gather:** estrae gli stati nascosti corrispondenti alle posizioni esatte dei 3 target (`future_target_positions`) e li proietta nei quantili predittivi.

---

## Metriche di Valutazione

Le predizioni vengono riportate sulla scala fisica originale tramite trasformazione inversa ($\hat{y} = \sinh(\hat{z})\sigma_{\text{target}} + \mu_{\text{target}}$) e valutate secondo:
* **NSE (*Nash-Sutcliffe Efficiency*):** indice di bontà di adattamento rispetto alla media osservata ($\text{NSE} \in (-\infty, 1]$).
* **RMSE & MAE:** calcolati sulla mediana predittiva ($\tau = 0.5$).
* **Pinball Loss & Empirical Coverage (80%):** calibrazione dell'intervallo di confidenza $[q_{0.1}, q_{0.9}]$.

---
├── .gitignore
└── README.md
