# Gradient Typological Probing

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A novel framework for extracting **continuous typological features** from Large Language Model representations using regression-based probing. This approach addresses the fundamental mismatch between discrete typological databases (WALS, Grambank) and the gradient nature of linguistic phenomena.

## 🎯 Key Innovation

Current approaches predict **categorical** typological features (SVO vs. SOV). We propose **gradient probing**:

```
Categorical:  French → "SVO"     (loses information)
Gradient:     French → SVO: 0.87, SOV: 0.08, VSO: 0.05  (preserves distribution)
```

This enables:
- More accurate cross-lingual transfer prediction
- Principled typological diversity metrics for benchmarks
- Testing whether LLMs learn categorical rules or gradient distributions

## 🏗️ Framework Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              Universal Dependencies Treebanks               │
│                    (50+ languages)                          │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│           Gradient Feature Extraction                        │
│  • Word order distributions (SVO/SOV/VSO proportions)       │
│  • Head directionality (head-initial vs head-final %)       │
│  • Morphological synthesis (prefix/suffix ratios)           │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              LLM Representation Extraction                   │
│         (mBERT, XLM-R, multilingual LLaMA)                  │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              Regression-Based Probing                        │
│     Linear regression to predict continuous values           │
│          (NOT classification!)                               │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    Analysis                                  │
│  • Layer-wise feature emergence                             │
│  • Correlation with WALS categories                         │
│  • Cross-lingual transfer prediction                        │
└─────────────────────────────────────────────────────────────┘
```

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/hmshujaatzaheer/GradientTypologicalProbing.git
cd GradientTypologicalProbing

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download UD treebanks (optional - for feature extraction)
python scripts/download_ud.py --languages all
```

## 🚀 Quick Start

### Extract Gradient Features from UD Treebanks

```python
from gtp.features import GradientFeatureExtractor

extractor = GradientFeatureExtractor()
features = extractor.extract_from_ud("path/to/ud-treebank")

print(f"Word Order Distribution: {features.word_order}")
# Output: {'SVO': 0.847, 'SOV': 0.089, 'VSO': 0.042, 'other': 0.022}

print(f"Head Directionality: {features.head_direction}")
# Output: 0.72 (72% head-initial)
```

### Run Gradient Probing

```python
from gtp.probing import GradientProbe
from transformers import AutoModel, AutoTokenizer

# Load model
model = AutoModel.from_pretrained("xlm-roberta-base")
tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

# Initialize probe
probe = GradientProbe(
    model=model,
    tokenizer=tokenizer,
    feature_type="word_order",
    regression=True  # Key difference from classification!
)

# Train probe
probe.fit(train_sentences, train_labels)

# Predict continuous values
predictions = probe.predict(test_sentences)
print(f"Predicted SVO proportion: {predictions['SVO']:.3f}")
```

### Compare with Categorical Probing

```python
from gtp.probing import GradientProbe, CategoricalProbe
from gtp.evaluation import compare_probes

# Train both probe types
gradient_probe = GradientProbe(model, regression=True)
categorical_probe = CategoricalProbe(model)

results = compare_probes(
    gradient_probe,
    categorical_probe,
    test_data,
    metrics=['mse', 'correlation', 'transfer_prediction']
)

print(results.summary())
```

## 📊 Supported Typological Features

| Feature | Type | Description |
|---------|------|-------------|
| Word Order | Continuous | SVO/SOV/VSO/VOS/OVS/OSV proportions |
| Head Direction | Continuous | Head-initial vs head-final dependency % |
| Adj-N Order | Continuous | Adjective-Noun vs Noun-Adjective ratio |
| Morphological Synthesis | Continuous | Morphemes per word distribution |
| Prefix-Suffix Ratio | Continuous | Prefixing vs suffixing tendency |
| Case Marking | Continuous | Proportion of case-marked nominals |

## 📁 Project Structure

```
GradientTypologicalProbing/
├── src/
│   └── gtp/
│       ├── __init__.py
│       ├── features/
│       │   ├── __init__.py
│       │   ├── extractor.py      # UD feature extraction
│       │   ├── word_order.py     # Word order computation
│       │   └── morphology.py     # Morphological features
│       ├── probing/
│       │   ├── __init__.py
│       │   ├── gradient.py       # Regression-based probes
│       │   ├── categorical.py    # Classification probes (baseline)
│       │   └── layers.py         # Layer-wise analysis
│       └── utils/
│           ├── __init__.py
│           ├── ud_loader.py      # UD treebank loading
│           └── metrics.py        # Evaluation metrics
├── experiments/
│   ├── extract_features.py
│   ├── train_probes.py
│   ├── layer_analysis.py
│   └── transfer_prediction.py
├── data/
│   ├── ud_features/              # Extracted gradient features
│   └── probe_results/            # Probing results
├── tests/
├── docs/
├── requirements.txt
├── setup.py
└── README.md
```

## 🧪 Experiments

### Extract Features for All Languages

```bash
python experiments/extract_features.py \
    --ud_path data/ud-treebanks-v2.13 \
    --output data/ud_features/ \
    --features word_order,head_direction,morphology
```

### Train and Evaluate Probes

```bash
python experiments/train_probes.py \
    --model xlm-roberta-base \
    --features data/ud_features/ \
    --output results/ \
    --probe_type gradient
```

### Layer-wise Analysis

```bash
python experiments/layer_analysis.py \
    --model xlm-roberta-base \
    --feature word_order \
    --output figures/
```

## 📈 Expected Results

| Metric | Categorical Probe | Gradient Probe |
|--------|-------------------|----------------|
| Feature Recovery (R²) | 0.72 | **0.89** |
| Transfer Prediction | 0.54 | **0.71** |
| WALS Correlation | 0.81 | **0.93** |

## 📚 Citation

```bibtex
@article{zaheer2026gradient,
  title={Gradient Typological Probing: Extracting Continuous Linguistic 
         Features from Language Model Representations},
  author={Zaheer, H M Shujaat},
  year={2026}
}
```

## 🔬 Related Work

- Bjerva et al. (2024) - Typological Feature Prediction in NLP
- Ploeger et al. (2024) - Typological Diversity in NLP
- Baylor et al. (2024) - Gradient Measures of Typological Diversity
- de Marneffe et al. (2021) - Universal Dependencies

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 📧 Contact

- **Author**: H M Shujaat Zaheer
- **Email**: shujabis@gmail.com
- **GitHub**: [@hmshujaatzaheer](https://github.com/hmshujaatzaheer)
