Root: Primary Data Type Identification (Hybridize if Multi-Modal, e.g., Tabular + Time-Series → Weighted Paths)
├── Tabular (Subdivide: Pure Numerical → Categorical → Mixed; Consider Sparsity/Zeros)
│ ├── Initial Assessment: Dimensionality (Low <20 Features → Medium 20-100 → High >100) + Sample Size (Small <1k → Large >100k)
│ │ ├── Low Dim + Small Samples: Focus on Preservation (e.g., Avoid Aggressive Reduction)
│ │ ├── High Dim + Large Samples: Emphasize Scalability (e.g., Online Methods)
│ │ └── Medium: Balance Accuracy/Speed
│ ├── Challenge Layers (Evaluate Intersections, e.g., Missing + Skew → Prioritize Robust Impute)
│ │ ├── Missing Values (Classify: MCAR/MAR/MNAR via Tests; %: Low <5% → Moderate 5-20% → High >20%)
│ │ │ ├── Low: Listwise Delete if Non-Essential → Else Simple Impute (Mean/Median/Mode)
│ │ │ ├── Moderate: Multivariate (KNN if Correlated >0.3; MICE if Chains Needed) → Combine with EM for Probabilistic
│ │ │ └── High: Model-Based (GANs for Synthetic Fill if Privacy Allows; Else Drop Features if >50% Missing) → Hybrid: Impute + Bootstrap for Uncertainty
│ │ ├── Outliers (Detect: Parametric Z/IQR → Non-Parametric LOF/DBSCAN; Severity: Mild <5% → Extreme >10%)
│ │ │ ├── Mild: Transform (Winsorize/Robust Scale) → If Skewed, Chain with Box-Cox
│ │ │ ├── Extreme: Isolate (Forest/One-Class SVM) → Remove or Flag as Separate Class for Anomaly Models
│ │ │ └── Combination: Outlier-Aware Impute (e.g., Robust KNN) if Missing Co-Occurs
│ │ ├── Duplicates (Exact → Near/Semantic; %: Low → High)
│ │ │ ├── Exact: Drop → If Large Data, Hash-Based Dedup
│ │ │ ├── Near: Distance Metrics (Jaccard for Cat, Euclidean for Num) → Cluster (Agglomerative) + Merge
│ │ │ └── Hybrid: Dedup + Aggregate (e.g., Mean for Num Duplicates in Mixed)
│ │ ├── Irrelevant Features (Variance <0.01 → Correlation >0.9 → Domain Irrelevance)
│ │ │ ├── Filter: Univariate (Variance Threshold/Chi2) → Multivariate (Mutual Info/ReliefF)
│ │ │ ├── Wrapper: Forward/Backward Selection (if Small Data) → Embedded (Lasso/Tree Importance)
│ │ │ └── Combination: Filter + Wrapper for High Dim → If Mixed, Separate Num/Cat Selections
│ │ ├── High Dimensionality (Curse if p/n >1; Redundancy via Eigenvalues)
│ │ │ ├── Linear: PCA/Truncated SVD (Retain 95% Variance) → If Supervised, LDA/PLS
│ │ │ ├── Non-Linear: Autoencoders/t-SNE (for Clustering) → Kernel PCA for Non-Gaussian
│ │ │ └── Hybrid: Feature Agglomeration + PCA → If Skewed, Pre-Transform
│ │ └── Skewed Distributions (Skew >1.5; Multimodal via Hartigan's Dip)
│ │ ├── Mild: Log/Square-Root → If Zeros, Add Constant
│ │ ├── Severe: Quantile/ Yeo-Johnson → For Robustness, Rank Transform
│ │ └── Combination: Transform + Normalize (Standard/MinMax/Robust) → If Outliers, Chain Winsorize First
│ ├── Overall Combinations: e.g., High Missing + Dim + Skew → Impute (MICE) + Transform (Yeo) + Reduce (PCA); If Mixed, Column-Specific Pipelines (Num: Scale, Cat: Encode Ordinal/One-Hot/Target/Hash for High Card)
│ └── When/Why: Scale Always for Distance ML (Trade-Off: Loses Interpretability); Encode Cats Post-Impute to Avoid Bias
├── Text (Subdivide: Structured Docs → Unstructured Corpus; Length: Short Tweets → Long Articles)
│ ├── Initial Assessment: Vocabulary Size (Small <10k → Large >100k) + Noise Level (Typos/Abbreviations)
│ │ ├── Small Vocab: Focus on Exact Matching
│ │ ├── Large: Emphasize Embeddings
│ │ └── Noisy: Prioritize Cleaning
│ ├── Challenge Layers (Intersections: e.g., Missing + High Dim → Embed + Impute via Similarity)
│ │ ├── Missing (Blanks → Partial; % as Above)
│ │ │ ├── Simple: Pad/Fill "UNK" → If Contextual, BERT-Masked Fill
│ │ │ ├── Advanced: Sequence Impute (RNN) → Hybrid: Similarity-Based (Cosine on TF-IDF)
│ │ ├── Outliers (Rare Terms/OOV; Detect via Freq Threshold <0.001)
│ │ │ ├── Remove: Stopwords + Rare → Stem/Lemma (Porter/Snowball)
│ │ │ ├── Retain if Informative: Subword Tokenize (BPE/WordPiece)
│ │ │ └── Combination: Lemmatize + Embed (Word2Vec/FastText for OOV Handling)
│ │ ├── Duplicates (Exact → Semantic; Use Hash/Embed Dist)
│ │ │ ├── Exact: Drop → Fuzzy (Levenshtein >0.8)
│ │ │ ├── Semantic: Cluster (K-Means on Embeddings) + Dedup
│ │ │ └── Hybrid: Dedup + Paraphrase Detection (via Siamese Nets)
│ │ ├── Irrelevant (Low TF-IDF; Boilerplate)
│ │ │ ├── Filter: TF-IDF Threshold → Regex for Noise (URLs/Emails)
│ │ │ ├── Select: Topic Modeling (LDA) for Key Terms
│ │ │ └── Combination: Remove Stop + TF-IDF + Embed Selection
│ │ ├── High Dimensionality (Vocab Explosion Post-Tokenize)
│ │ │ ├── Reduce: SVD on BoW → Embeddings (GloVe/BERT) to Fixed Dim
│ │ │ ├── Advanced: Hashing Trick for Scalability → UMAP for Non-Linear
│ │ │ └── Hybrid: Tokenize + Embed + PCA → If Long Text, Chunk + Aggregate
│ │ └── Skewed (Power-Law Word Freq; Long-Tail)
│ │ ├── Balance: Subsampling Frequent → Augment Rare (Back-Translate)
│ │ ├── Transform: Log TF-IDF → Normalize Embeddings (L2)
│ │ └── Combination: Subsample + Embed + Quantile for Uniformity
│ ├── Overall Combinations: e.g., Noisy + High Dim → Clean (Lemma + Stop) + Embed (Transformer) + Reduce (SVD); For Tasks, Fine-Tune Pre-Trained (Trade-Off: Compute Heavy but Accurate)
│ └── When/Why: Always Normalize Case/Punct for Consistency; Use Contextual Embeds for Semantic Depth
├── Time-Series (Subdivide: Univariate → Multivariate; Stationary → Non; Seasonal → Irregular)
│ ├── Initial Assessment: Length (Short <100 → Long) + Frequency (High Hz → Low Daily) + Gaps
│ │ ├── Short: Avoid Over-Engineering
│ │ ├── Long/High Freq: Focus on Efficiency
│ │ └── Gappy: Prioritize Interpolation
│ ├── Challenge Layers (Intersections: e.g., Outliers + Non-Stationary → Decompose First)
│ │ ├── Missing (Gaps: Random → Systematic; Test via ACF)
│ │ │ ├── Simple: FFill/BFill → Linear/Spline Interp
│ │ │ ├── Advanced: Kalman/ARIMA Forecast → If Multivariate, Matrix Factorization
│ │ │ └── Hybrid: Interp + Smooth (EMA) for Noise
│ │ ├── Outliers (Spikes/Anomalies; Detect: ESD/Rolling Z)
│ │ │ ├── Mild: Median Filter → Winsorize per Window
│ │ │ ├── Extreme: STL Decomp + Replace Residuals
│ │ │ └── Combination: Detect (Prophet) + Impute (as Above)
│ │ ├── Duplicates (Timestamp Overlaps; Aggregate)
│ │ │ ├── Exact: Mean/Median per TS → If Events, Mode
│ │ │ ├── Near: Resample to Fixed Freq
│ │ │ └── Hybrid: Dedup + Roll Window Stats
│ │ ├── Irrelevant (Low Granger Causality; Lags via PACF)
│ │ │ ├── Filter: Cross-Corr Threshold → VAR Feature Select
│ │ │ ├── Select: Lasso on Lags → Attention Mechanisms
│ │ │ └── Combination: PACF + Embedded (XGBoost Importance)
│ │ ├── High Dimensionality (Many Series; Collinearity via Cointegration)
│ │ │ ├── Reduce: Dynamic Factor Models → Wavelets for Freq Bands
│ │ │ ├── Advanced: LSTM Autoencoder → Canonical Corr Analysis
│ │ │ └── Hybrid: Decompose + PCA on Residuals
│ │ └── Skewed/Non-Stationary (ADF p<0.05; Trends/Seasons)
│ │ ├── Stationarize: Diff/Log-Diff → HP Filter Detrend
│ │ ├── Transform: Box-Cox if Positive → Seasonal Adjust (X-13)
│ │ └── Combination: Decomp (Trend/Season/Residual) + Transform Each
│ ├── Overall Combinations: e.g., Non-Stat + Missing + Dim → Stationarize (Diff) + Interp (Kalman) + Reduce (Factor); Engineer Lags/Rolls Post-Clean
│ └── When/Why: Always Test Stationarity Pre-Model; Normalize for NN Inputs (Trade-Off: Reversibility for Forecasting)
└── Sensor/Streaming (Subdivide: Batch → Real-Time; Noisy → Clean; Drifting → Stable)
├── Initial Assessment: Velocity (Low → High Throughput) + Variety (Homogeneous → Heterogeneous Sensors)
│ ├── Low Velocity: Batch-Like Processing
│ ├── High: Stream-Optimized
│ └── Drifting: Monitor + Adapt
├── Challenge Layers (Intersections: e.g., Outliers + Drift → Adaptive Detection)
│ ├── Missing (Drops: Intermittent → Persistent; Window-Based)
│ │ ├── Simple: Window Impute (Mean) → Predictive (EWMA)
│ │ ├── Advanced: Kalman for State Estimation → Particle Filter if Non-Linear
│ │ └── Hybrid: Impute + Drift Adjust (via CUSUM)
│ ├── Outliers (Noise Spikes; Detect: MAD/EW Z-Score)
│ │ ├── Mild: Low-Pass Filter (Butterworth) → Clip
│ │ ├── Extreme: Robust Wavelet Denoise
│ │ └── Combination: Filter + Impute for Gaps Created
│ ├── Duplicates (Echoes; Stream Dedup)
│ │ ├── Exact: Sliding Window Drop → Bloom for Approx
│ │ ├── Near: Aggregate in Tumbling Windows
│ │ └── Hybrid: Dedup + Smooth
│ ├── Irrelevant (Sensor Redundancy; Real-Time Corr)
│ │ ├── Filter: Online Variance → Kalman Gain for Fusion
│ │ ├── Select: Incremental Mutual Info
│ │ └── Combination: Fuse (Bayes) + Select
│ ├── High Dimensionality (Multi-Sensor; Online Reduce)
│ │ ├── Linear: Streaming PCA → Feature Hash
│ │ ├── Non-Linear: Online Autoencoder
│ │ └── Hybrid: Hash + PCA → If Drifting, Adaptive Reset
│ └── Skewed (Sensor Bias; Running Stats)
│ ├── Correct: Online Normalize (Z-Score with Decay)
│ ├── Transform: Adaptive Quantile
│ └── Combination: Normalize + Filter for Stability
├── Overall Combinations: e.g., Noisy + High Velocity + Dim → Filter (Kalman) + Normalize Online + Reduce (Hash); Incorporate Physics Priors (e.g., Constraints) for Domain Rigor
└── When/Why: Batch for Accuracy if Latency Allows; Stream for Freshness (Trade-Off: Approx vs. Exact)
