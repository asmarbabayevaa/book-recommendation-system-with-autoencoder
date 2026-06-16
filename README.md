# Book Recommendation System with Autoencoder

A deep learning recommendation system that uses autoencoders to learn user reading preferences and predict ratings for unread books. Supports three autoencoder architectures (Basic, Sparse, Denoising) with automatic hyperparameter tuning via Optuna.

---

## Overview

The model learns a compressed representation of each user's reading history by reconstructing the full user-book rating matrix. For any given user, it predicts ratings for books they haven't read yet — and recommends the top 10.

---

## How It Works

```
User-Book Rating Matrix (users × books)
         ↓
   MinMaxScaler [0, 1]
         ↓
   Autoencoder (encoder → bottleneck → decoder)
         ↓
   Reconstructed Matrix (predicted ratings for ALL books)
         ↓
   Filter unread books → Sort by predicted rating → Top 10
         ↓
   Recommended Book Titles
```

---

## Autoencoder Types

| Type | Description | Use Case |
|------|-------------|----------|
| **Basic** | Standard encoder-decoder | General purpose |
| **Sparse** | L1 regularization on activations | Forces compact representations |
| **Denoising** | Gaussian noise added to input | More robust, handles missing ratings better |

The best type is selected automatically by Optuna.

---

## Hyperparameter Tuning (Optuna)

| Parameter | Search Space |
|-----------|-------------|
| Autoencoder type | basic, sparse, denoising |
| Number of layers | 2 to 4 |
| Neurons per layer | 128 to 512 |
| Learning rate | 1e-5 to 1e-2 |
| Batch size | 32, 64, 128 |
| Optimizer | Adam, SGD, RMSprop |

Evaluated by minimizing **validation loss** (MSE).

---

## Requirements

```bash
pip install pandas numpy seaborn scikit-learn tensorflow optuna
```

---

## Dataset

The dataset contains:
- **10,000 books** with metadata including title, author, ISBN, ratings
- **User ratings** on a 1–5 scale
- **To-read lists** showing books users plan to read

> Note: `book['id']` is the internal sequential ID used in the rating matrix. `book['book_id']` is the external Goodreads ID — these are different columns.

---

## Key Design Decisions

- **User-book matrix** — rows are users, columns are books, values are ratings (0 = unread)
- **MinMaxScaler** — normalizes ratings to [0,1] for stable neural network training
- **Unread filter** — recommendations only include books the user hasn't rated yet
- **Top-10 ranking** — unread books sorted by predicted rating descending
