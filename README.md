# EntitySentiment — Entity-Based Sentiment Analysis

A comparative Natural Language Processing (NLP) project for entity-based sentiment classification of Twitter data using classical machine learning, deep learning, and transformer-based architectures.

## 1. Project Overview

Social media platforms contain large amounts of user-generated content expressing opinions about products, organizations, brands, and other entities. Automatically identifying these sentiments can help organizations better understand public opinion and customer feedback.

This project explores and compares six different machine learning and deep learning approaches to classify the sentiment of a tweet toward a specific entity.

The best-performing model, BERT, achieved **96.50% validation accuracy** and **96.43% Macro-F1 score** on the provided validation dataset.

## 2. Project Objectives

- Develop an entity-based sentiment classification system.
- Perform data cleaning and text preprocessing on social media data.
- Establish a classical machine learning baseline using Logistic Regression.
- Explore recurrent neural networks and word embeddings.
- Fine-tune pretrained transformer models for sentiment classification.
- Compare model performance using multiple evaluation metrics.

## 3. Dataset

**Dataset:** [Twitter Entity Sentiment Analysis — Kaggle](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)

The dataset contains tweets associated with specific entities and their corresponding sentiment labels.

### Dataset Features

| Feature | Description |
|---|---|
| ID | Tweet identifier |
| Entity | Target entity associated with the tweet |
| Sentiment | Assigned sentiment category |
| Text | Original tweet content |

### Sentiment Categories

- **Positive:** Expresses a favorable opinion toward the entity.
- **Negative:** Expresses an unfavorable opinion toward the entity.
- **Neutral:** Does not express a clearly positive or negative opinion.
- **Irrelevant:** The tweet is not relevant to the target entity.

### Dataset Statistics

| Processing Stage | Training Samples | Validation Samples |
|---|---:|---:|
| After removing missing values | 73,996 | 1,000 |
| After removing duplicates | 70,958 | 1,000 |
| After removing conflicting training labels | 70,228 | 1,000 |

### Class Distribution

| Sentiment | Training Samples | Validation Samples |
|---|---:|---:|
| Negative | 21,365 | 266 |
| Positive | 19,343 | 277 |
| Neutral | 17,204 | 285 |
| Irrelevant | 12,316 | 172 |
| **Total** | **70,228** | **1,000** |

The standalone BiLSTM experiment used 70,958 training samples, while the remaining models used 70,228 samples after additional conflicting-label removal.

## 4. Data Preprocessing

The preprocessing pipeline includes the following steps:

- Removal of samples containing missing text or sentiment labels.
- Removal of duplicate records based on entity, text, and sentiment.
- Identification and removal of conflicting sentiment annotations in most experiments.
- Text cleaning and normalization for classical ML and recurrent neural network models.
- Combination of entity information with tweet content.
- Encoding sentiment labels into numerical representations.
- Architecture-specific text vectorization and tokenization.
- Sequence padding and truncation for neural network models.

Different preprocessing techniques were applied depending on the requirements of each model architecture.

## 5. Project Workflow

```text
Twitter Dataset
       |
       v
Data Cleaning
       |
       v
Entity + Tweet Representation
       |
       v
Feature Extraction / Tokenization
       |
       v
Model Training
       |
       +--- Logistic Regression
       +--- BiLSTM
       +--- Word2Vec + BiLSTM
       +--- DistilBERT
       +--- Multilingual BERT
       +--- BERT
       |
       v
Model Evaluation
       |
       v
Performance Comparison
```

## 6. Models Implemented

### 6.1 TF-IDF + Logistic Regression

A classical machine learning baseline that converts textual data into numerical features using Term Frequency–Inverse Document Frequency (TF-IDF).

- TF-IDF feature extraction.
- Unigram-based text representation.
- Logistic Regression classifier.
- Hyperparameter tuning using GridSearchCV.
- Three-fold cross-validation.

### 6.2 Bidirectional LSTM (BiLSTM)

A recurrent neural network designed to capture sequential and contextual relationships within textual data.

- Text tokenization.
- Sequence padding.
- Trainable embedding layer.
- Bidirectional LSTM layer.
- Dropout regularization.
- Early stopping and learning rate reduction.
- Multiclass sentiment classification.

### 6.3 Word2Vec + BiLSTM

An embedding-based deep learning approach that combines semantic word representations with a recurrent neural network.

- Word2Vec embeddings trained on the training corpus.
- Pretrained embedding matrix constructed from learned word vectors.
- Frozen embedding layer.
- Bidirectional LSTM architecture.
- Dense classification layers.

### 6.4 DistilBERT

A lightweight transformer model designed to retain much of BERT's language understanding capability while reducing model complexity.

- Pretrained model: `distilbert-base-uncased`
- Transformer-based tokenization.
- Contextual text representations.
- Fine-tuning for four-class sentiment classification.
- Training using the Hugging Face Trainer API.

### 6.5 Multilingual BERT (mBERT)

A multilingual transformer architecture pretrained on text from multiple languages.

- Pretrained model: `bert-base-multilingual-cased`
- Contextual word representations.
- Transformer-based sequence classification.
- Fine-tuning on entity-based sentiment data.

### 6.6 BERT

A bidirectional transformer-based language model capable of capturing contextual relationships between words.

- Pretrained model: `bert-base-uncased`
- Contextual text representation.
- Transformer-based sequence classification.
- Fine-tuning using the Hugging Face Transformers library.
- Best-performing model among the six evaluated approaches.

## 7. Evaluation Metrics

The models were evaluated using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified samples |
| Precision | Proportion of predicted class instances that are correct |
| Recall | Proportion of actual class instances correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Macro-F1 | Unweighted average of F1-scores across all classes |
| Confusion Matrix | Distribution of correct and incorrect predictions across classes |

Macro-F1 was included to assess performance across all sentiment categories without assigning greater importance to majority classes.

## 8. Model Performance

### Overall Performance Comparison

| Model | Validation Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 85.50% | 84.90% |
| BiLSTM | 84.40% | 84.01% |
| Word2Vec + BiLSTM | 81.90% | 81.67% |
| DistilBERT | 95.90% | 95.76% |
| Multilingual BERT | 96.20% | 96.10% |
| **BERT** | **96.50%** | **96.43%** |

### Accuracy Comparison

```text
BERT                  96.50%  ███████████████████▎
Multilingual BERT     96.20%  ███████████████████▏
DistilBERT            95.90%  ███████████████████▏
Logistic Regression   85.50%  █████████████████▏
BiLSTM                84.40%  ████████████████▉
Word2Vec + BiLSTM     81.90%  ████████████████▍
```

## 9. Best Model — BERT

BERT achieved the highest observed accuracy and Macro-F1 score among the implemented models.

| Metric | Result |
|---|---:|
| Validation Accuracy | 96.50% |
| Macro-F1 Score | 96.43% |
| Correct Predictions | 965 |
| Incorrect Predictions | 35 |
| Evaluation Samples | 1,000 |

### Class-wise Performance

| Sentiment | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Irrelevant | 0.97 | 0.94 | 0.96 | 172 |
| Negative | 0.98 | 0.98 | 0.98 | 266 |
| Neutral | 0.97 | 0.94 | 0.96 | 285 |
| Positive | 0.94 | 0.99 | 0.96 | 277 |

### Confusion Matrix

| Actual / Predicted | Irrelevant | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|
| Irrelevant | **162** | 2 | 4 | 4 |
| Negative | 0 | **260** | 2 | 4 |
| Neutral | 5 | 2 | **269** | 9 |
| Positive | 0 | 1 | 2 | **274** |

## 10. Key Findings

- Transformer-based models outperformed both classical machine learning and recurrent neural network approaches on the provided validation dataset.
- BERT achieved the highest validation accuracy of 96.50% and Macro-F1 score of 96.43%.
- BERT outperformed the Logistic Regression baseline by 11 percentage points in validation accuracy.
- DistilBERT achieved competitive performance, with only a 0.60 percentage-point difference in accuracy compared to BERT.
- Logistic Regression outperformed both recurrent neural network approaches in the conducted experiments.
- The Word2Vec-based model did not outperform the BiLSTM model with trainable embeddings under the selected experimental configurations.
- BERT demonstrated strong classification performance across all four sentiment categories.

These observations highlight the effectiveness of pretrained transformer architectures for the investigated sentiment classification task.

## 11. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Classical Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Natural Language Processing | Hugging Face Transformers, Gensim |
| Word Embeddings | Word2Vec |
| Transformer Models | BERT, DistilBERT, mBERT |
| Development Environment | Kaggle Notebooks, Jupyter Notebook |
| Version Control | GitHub |

## 12. Repository Structure

```text
EntitySentiment/
│
├── notebooks/
│   ├── 01_logistic_regression.ipynb
│   ├── 02_bilstm.ipynb
│   ├── 03_word2vec_lstm.ipynb
│   ├── 04_distilbert.ipynb
│   ├── 05_mbert.ipynb
│   └── 06_bert.ipynb
│
└── README.md
```

### Notebook Description

| Notebook | Description |
|---|---|
| `01_logistic_regression.ipynb` | Classical ML baseline using TF-IDF and Logistic Regression |
| `02_bilstm.ipynb` | Bidirectional LSTM with trainable embeddings |
| `03_word2vec_lstm.ipynb` | Word2Vec embeddings combined with BiLSTM |
| `04_distilbert.ipynb` | Fine-tuning DistilBERT for sentiment classification |
| `05_mbert.ipynb` | Fine-tuning Multilingual BERT |
| `06_bert.ipynb` | Fine-tuning BERT and evaluating classification performance |

## 13. How to Run the Project

All experiments were conducted using Kaggle Notebooks.

1. Download or import the desired notebook from this repository.
2. Open the notebook in Kaggle.
3. Add the Twitter Entity Sentiment Analysis dataset.
4. Enable a GPU accelerator for deep learning and transformer experiments.
5. Run the notebook cells sequentially.

Each notebook contains its own preprocessing, model training, and evaluation code.

The dataset paths may need to be adjusted depending on the Kaggle environment.

## 14. Limitations

- The reported results are based on the dataset's provided validation set rather than a separate independent test set.
- Some transformer experiments use the validation dataset during model training and checkpoint selection.
- Data preprocessing and training strategies differ slightly across the implemented models.
- Potential overlap or near-duplicate content between training and validation datasets has not been fully investigated.
- The impact of entity information was not independently evaluated through an ablation study.
- Computational efficiency and inference latency were not systematically compared.

Therefore, the reported results should be interpreted as experimental validation performance rather than independently verified generalization performance.

## 15. Future Improvements

- Introduce an independent test dataset for more reliable evaluation.
- Standardize preprocessing and dataset splitting across all models.
- Investigate potential data leakage and near-duplicate samples.
- Evaluate the contribution of entity information through ablation experiments.
- Perform detailed error analysis on misclassified tweets.
- Compare model size, training time, and inference efficiency.

## 16. Conclusion

This project presents a comparative investigation of classical machine learning, recurrent neural networks, word embeddings, and pretrained transformer architectures for entity-based sentiment analysis.

Among the six implemented approaches, BERT achieved the best observed validation performance, followed closely by Multilingual BERT and DistilBERT. The results also demonstrate that traditional machine learning methods can remain competitive with more complex recurrent neural network architectures.

The project provides practical experience in natural language processing, data preprocessing, model development, transformer fine-tuning, hyperparameter tuning, and comparative performance evaluation.

## Acknowledgements

- Kaggle — Twitter Entity Sentiment Analysis Dataset
- Hugging Face — Pretrained Transformer Models
- Scikit-learn
- TensorFlow and Keras
- PyTorch
- Gensim
