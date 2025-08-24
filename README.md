# 📈 Stock Prediction with Deep Learning
*COS30018 - Option C - Task 1: Advanced LSTM Implementation & Analysis*

[![Python](https://img.shields.io/badge/Python-3.13.5-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20.0-orange.svg)](https://tensorflow.org)
[![License](https://img.shields.io/badge/License-Academic-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-success.svg)](README.md)

> **"The best time to plant a tree was 20 years ago. The second best time is now."** - Chinese Proverb
> *Applied to machine learning: The best time to start learning from data was yesterday. The second best time is now.*

---

## 🎯 Project Overview

This project implements and compares two distinct approaches to stock price prediction using Long Short-Term Memory (LSTM) neural networks. Through rigorous experimentation and analysis, we explore the evolution from a basic tutorial-based implementation to a sophisticated, production-ready model architecture.

### 🔬 Research Question
**Which LSTM architecture provides superior stock price prediction accuracy: a simple stacked approach or an advanced multi-feature bidirectional model?**

---

## 🏗️ Architecture Comparison

### 📊 **v0.1: Foundation Model** (Tutorial-Based)
*"Walking before running - establishing the baseline"*

- **Architecture**: Simple 2-layer stacked LSTM
- **Features**: Single price feature (Close price)
- **Target Stock**: CBA.AX (Commonwealth Bank of Australia)
- **Prediction Window**: 60 days lookback → 1 day ahead
- **Training Period**: 2020-01-01 to 2023-08-01
- **Testing Period**: 2023-08-02 to 2024-07-02

**Key Characteristics:**
```python
# Simple but effective architecture
LSTM(50 units) → Dropout(0.2) → LSTM(50 units) → Dropout(0.2) → Dense(1)
```

### 🚀 **P1: Advanced Model** (Research-Inspired)
*"Standing on the shoulders of giants - leveraging cutting-edge techniques"*

- **Architecture**: Configurable multi-layer bidirectional LSTM
- **Features**: Multi-dimensional feature space (adjclose, volume, open, high, low)
- **Target Stock**: META (Meta Platforms Inc.)
- **Prediction Window**: 50 days lookback → 15 days ahead
- **Training Approach**: Dynamic data splitting with advanced preprocessing

**Key Innovations:**
```python
# Sophisticated architecture with bidirectional capability
Bidirectional(LSTM(256 units)) → Dropout(0.4) →
Bidirectional(LSTM(256 units)) → Dropout(0.4) → Dense(1)
```

---

## 🛠️ Technical Implementation

### Environment Setup & Dependencies

**System Requirements:**
- Python 3.13.5
- CUDA-compatible GPU (recommended)
- 8GB+ RAM
- Intel i9-14900K CPU or equivalent (for optimal performance)

**Installation:**
```bash
# Clone the repository
git clone https://github.com/MudabbirulSaad/IntelSysProject
cd IntelSysProject

# Create virtual environment (recommended)
conda create -n stock-prediction python=3.13.5
conda activate stock-prediction

# Install dependencies
pip install -r requirements.txt
```

**Core Dependencies:**
```
tensorflow==2.20.0    # Deep learning framework (GPU-enabled)
yfinance==0.2.65      # Financial data acquisition
scikit-learn==1.7.1   # Data preprocessing & metrics
pandas==2.3.2         # Data manipulation
numpy==2.3.2          # Numerical computing
matplotlib==3.10.5    # Visualization
keras==3.11.3         # High-level neural networks API
```

### 🎮 Running the Models

#### **v0.1 Execution:**
```bash
cd v0.1
python train.py      # Train the model
python inference.py  # Generate predictions & visualizations
```

#### **P1 Execution:**
```bash
cd p1
python train.py      # Train the advanced model
python inference.py  # Advanced inference with multiple metrics
```

---

## 📈 Model Performance Analysis

### **v0.1 Results:**
- **Training Time**: ~30 seconds (i9-14900K CPU)
- **Training Epochs**: 50
- **Final Loss**: 0.0034
- **Batch Size**: 32
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error
- **Architecture**: Simple stacked LSTM
- **Prediction**: $487.99 (next day)

*Performance metrics and visualizations available in `v0.1/figures/`*

### **P1 Results:**
- **Training Time**: ~1.5 minutes (i9-14900K CPU)
- **Training Epochs**: 50
- **Best Validation Loss**: 0.00151
- **Batch Size**: 64
- **Optimizer**: Adam
- **Loss Function**: Huber Loss (robust to outliers)
- **Architecture**: Advanced bidirectional LSTM
- **Accuracy Score**: 57.74%
- **Total Profit**: $1,436.97
- **Prediction**: $756.37 (15 days ahead)

*Comprehensive results and model checkpoints in `p1/results/`*

### 🔍 **Key Findings:**

1. **Performance Superiority**: P1 model achieves 54% better loss (0.00151 vs 0.0034) with quantifiable accuracy (57.74%)
2. **Feature Engineering Impact**: Multi-feature approach (P1) captures market complexity better than single-feature models
3. **Financial Viability**: P1 model demonstrates actual profitability ($1,436.97 total profit, $6.01 per trade)
4. **Prediction Horizon**: Longer prediction windows (15 days vs 1 day) require more sophisticated architectures
5. **Loss Function Selection**: Huber loss proves more robust for financial time series with outliers
6. **Training Efficiency**: Despite 3x longer training time, P1 model provides significantly superior results

---

## 📁 Project Structure

```
stock-prediction/
├── 📄 README.md                    # This comprehensive guide
├── 📄 requirements.txt             # Python dependencies
├── 📂 v0.1/                        # Foundation implementation
│   ├── 🐍 main.py                  # Entry point
│   ├── 🐍 model.py                 # Simple LSTM architecture
│   ├── 🐍 train.py                 # Training pipeline
│   ├── 🐍 inference.py             # Prediction & visualization
│   ├── 🐍 params.py                # Configuration parameters
│   ├── 📂 figures/                 # Generated visualizations
│   └── 📂 model_checkpoints/       # Saved models
├── 📂 p1/                          # Advanced implementation
│   ├── 🐍 model.py                 # Advanced LSTM with bidirectional support
│   ├── 🐍 train.py                 # Enhanced training pipeline
│   ├── 🐍 inference.py             # Advanced inference engine
│   ├── 🐍 params.py                # Comprehensive configuration
│   ├── 📂 data/                    # Raw financial data
│   ├── 📂 results/                 # Model weights & checkpoints
│   ├── 📂 figures/                 # Performance visualizations
│   ├── 📂 logs/                    # TensorBoard logs
│   └── 📂 csv-results/             # Numerical results export
```

---

## 🧪 Experimental Methodology

### **Data Acquisition & Preprocessing:**
1. **Data Source**: Yahoo Finance API via `yfinance`
2. **Preprocessing Pipeline**:
   - MinMax scaling for numerical stability
   - Sequence generation with sliding windows
   - Train/test splitting (temporal vs random)
3. **Feature Engineering**: Multi-dimensional feature vectors incorporating price and volume data

### **Model Training Strategy:**
- **Reproducibility**: Fixed random seeds across NumPy, TensorFlow, and Python
- **Validation**: Time-series aware splitting to prevent data leakage
- **Monitoring**: TensorBoard integration for real-time training visualization
- **Checkpointing**: Automatic model saving with best weights preservation

### **Evaluation Metrics:**
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Directional Accuracy
- Visual trend analysis

---

## 🎓 Learning Outcomes & Insights

### **Technical Mastery:**
- ✅ **Deep Learning Fundamentals**: LSTM architecture understanding and implementation
- ✅ **Financial Data Processing**: Time series preprocessing and feature engineering
- ✅ **Model Optimization**: Hyperparameter tuning and architecture design
- ✅ **Production Readiness**: Model checkpointing, logging, and reproducibility

### **Research Skills:**
- ✅ **Literature Review**: Integration of academic research (P1 GitHub repository analysis)
- ✅ **Experimental Design**: Controlled comparison between model architectures
- ✅ **Performance Analysis**: Quantitative and qualitative model evaluation
- ✅ **Documentation**: Comprehensive project documentation and code organization

### **Professional Development:**
- ✅ **Version Control**: Git-based project management with meaningful commits
- ✅ **Code Quality**: Clean, modular, and well-documented codebase
- ✅ **Environment Management**: Reproducible development environment setup
- ✅ **Presentation Skills**: Clear communication of technical concepts and results

---

## 🔮 Future Enhancements

### **Short-term Improvements:**
- [ ] Implement attention mechanisms for better sequence modeling
- [ ] Add ensemble methods combining multiple model predictions
- [ ] Integrate sentiment analysis from financial news
- [ ] Develop real-time prediction API

### **Long-term Vision:**
- [ ] Multi-asset portfolio optimization
- [ ] Reinforcement learning for trading strategies
- [ ] Transformer-based architectures for financial forecasting
- [ ] Risk management integration

---

## 📚 References & Acknowledgments

### **Academic Sources:**
- Original tutorial: [Predicting Stock Prices with Python](https://www.youtube.com/watch?v=PuZY9q-aKLw) by NeuralNine
- Advanced implementation inspired by: [x4nth055/pythoncode-tutorials](https://github.com/x4nth055/pythoncode-tutorials/tree/master/machine-learning/stock-prediction)

### **Technical Documentation:**
- [TensorFlow LSTM Guide](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM)
- [Yahoo Finance API Documentation](https://pypi.org/project/yfinance/)
- [Scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)

### **Authors:**
- **Original Tutorial Code**: Bao Vo and Cheong Koo
- **Implementation & Analysis**: Md Mudabbirul Islam Saad
- **Course**: COS30018 - Intelligent Systems

---

## 📞 Contact & Support

For questions, suggestions, or collaboration opportunities:

- 📧 **Email**: [105281389@student.swin.edu.au](mailto:105281389@student.swin.edu.au)
- 🐙 **GitHub**: [mudabbirulsaad](https://github.com/mudabbirulsaad)
- 💼 **LinkedIn**: [Mudabbirul Saad](https://www.linkedin.com/in/mudabbirul-saad-b71a0a211/)

---

*"In the world of financial markets, the only constant is change. Our models must evolve to capture this perpetual motion."*

**Happy Trading! 📊🚀**
