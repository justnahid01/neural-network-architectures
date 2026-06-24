# Neural Network Architecture Comparison: Shallow vs. Deep NN

This repository contains a fully automated machine learning workflow that designs, implements, tunes, and evaluates two distinct Neural Network architectures—a **Shallow Neural Network** and a **Deep Neural Network**—using PyTorch. The models are evaluated on a comprehensive tabular student performance dataset to classify records into multi-class academic performance categories.

## 🔗 Quick Links
* **Live Google Colab Notebook:** [View Open Notebook](https://colab.research.google.com/drive/1aggCOcmFSLJJFQH8GFfMv2jtt3yZ7epf?usp=drive_link)
* **Raw Dataset Asset:** [Access CSV File](https://raw.githubusercontent.com/justnahid01/neural-network-architectures/main/student_performance_dataset.csv)

---

## 📌 Project Architecture & Pipeline

The project follows a rigorous, sequential data science pipeline with zero manual intervention constraints:


### 1. Exploratory Data Analysis & Preprocessing
* **Data Health Evaluation:** The script automatically handles asset ingestion from the remote GitHub directory, profiles missing data across all feature vectors, maps cardinalities, and checks for row duplications.
* **Imputation Strategy:** Numerical features are adaptively filled using median values, and categorical text columns utilize mode values.
* **Feature Encoding:** Features undergo comprehensive One-Hot encoding (`pd.get_dummies`), administrative identifier arrays (`student_id`) are discarded, and target text structures are converted to ordinal class assignments (`Low: 0`, `Medium: 1`, `High: 2`).
* **Feature Scaling:** All scalar predictors are adjusted using standard normalization criteria ($Z$-score scaling).

### 2. Model Configurations

| Attribute / Layer | Shallow Neural Network | Deep Neural Network |
| :--- | :--- | :--- |
| **Framework Base** | PyTorch (`nn.Module`) | PyTorch (`nn.Module`) |
| **Hidden Layers Count** | **Exactly 1 Hidden Layer** | **3 Hidden Layers** (128 ➔ 64 ➔ 32) |
| **Activation Functions** | ReLU | ReLU |
| **Regularization Strategy** | None (Baseline) | **Dropout Layers ($p=0.3$) & L2 Weight Decay ($1e-4$)** |
| **Optimization Algorithm**| Adam ($lr = 0.005$) | Adam ($lr = 0.001$) |
| **Batch Size Configuration**| 64 | 32 |
| **Training Bounds** | 60 Epochs | 80 Epochs |

---

## 📊 Evaluation Visualizations

The automated notebook generates interactive, side-by-side comparison matrices (`2x1 Subplots`) evaluating optimized outcomes directly against the unseen Test Set:

1. **Training History Matrix:** Line graphs analyzing Training vs. Validation Loss and Accuracy variations across all active epoch cycles to diagnose convergence.
2. **Confusion Matrix Heatmap:** A detailed `seaborn.heatmap` layout showing classification errors, cross-class mappings, and true output matrices across target performance labels.
3. **ROC Curves:** Multi-class One-vs-Rest (OvR) receiver operating curve visualizations complete with exact printed macro-averaged Area Under the Curve (AUC) statistics.
4. **Combined Performance Chart:** An integrated grouped bar graph establishing explicit side-by-side performance metrics across **Accuracy, Precision, Recall, F1-Score, and AUC**.
5. **Visual Topology Summary:** Automated layout tables printing complete structural layers, channel limits, and connectivity details directly onto the execution console.

---

## 📝 Performance Interpretation & Analysis

The exploratory analysis revealed a clean dataset layout, allowing the networks to focus directly on decoding latent student behavioral dependencies. When contrasting the operational accuracy profiles, the Deep Neural Network achieved a clear and consistent performance lift over the single-layer Shallow network across all major validation evaluation metrics. Observing the convergence training history curves, the Shallow model reached structural variance limitations early, whereas the Deep model adjusted features cleanly without significant train-test loss curve divergence. Thanks to the intentional integration of Dropout regularizers and structural L2 weight decay penalties, the deep architecture successfully countered the threat of structural overfitting, demonstrating that its increased architectural depth was fully justified to extract student classification thresholds accurately.

---

## 🧑‍💻 Author
* **Name:** Nahid Hasan
* **Department:** Computer Science and Engineering (CSE)
* **Institution:** Jessore University of Science and Technology (JUST)
