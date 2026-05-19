# Analyse de Sentiment sur Actualités Financières (NLP)

## Contexte
Classification automatique du sentiment (positif, négatif, neutre) de titres d'actualités financières, avec application directe dans le trading algorithmique et la gestion de risque.

## Approche Double
1. **Approche classique** : TF-IDF + Machine Learning (Logistic Regression, Naive Bayes, Random Forest)
2. **Approche avancée** : FinBERT — modèle Transformer pré-entraîné spécifiquement sur des corpus financiers

## Résultats

### Modèles classiques (TF-IDF)
| Modèle | Accuracy |
|--------|----------|
| Régression Logistique | 73.40% |
| Random Forest | 73.61% |
| Naive Bayes | 70.93% |

### FinBERT (État de l'art)
| Phrase | Sentiment | Confiance |
|--------|-----------|-----------|
| "record profits this quarter" | POSITIVE | 94.50% |
| "Stock prices crashed" | NEGATIVE | 96.29% |
| "board approved the budget" | NEUTRAL | 84.28% |
| "major losses due to downturn" | NEGATIVE | 97.05% |

## Technologies
- Python, NLTK, Scikit-learn
- HuggingFace Transformers
- FinBERT (ProsusAI/finbert)
- TF-IDF (1-gram + 2-gram), WordCloud
- Pandas, NumPy, Matplotlib, Seaborn

## Structure