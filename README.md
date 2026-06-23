# 📈 Multivariate Multi-Horizon Time Series Forecasting - Crypto Coin

[Try Here](https://sugarcoat.kdandy.com/)

This project implements an advanced Deep Learning approach to forecast 24-hour future trajectories of cryptocurrency prices (Bitcoin). Moving beyond standard sequence models, this project establishes a foundational **Sequence-to-Sequence (Seq2Seq)** architecture built from scratch, integrating custom neural network components and training mechanisms.

## 🎯 Project Objectives
- Forecast multi-horizon time series data (predicting the next 24 hours simultaneously) using historical market data.
- Compare a standard **Baseline LSTM** against a complex **Seq2Seq LSTM** architecture.
- Engineer and implement custom neural network layers (`CustomDense`, `CustomDropout`, `CustomMultiHeadAttention`) with full serialization capabilities (`get_config()`).
- Gain granular control over model convergence by designing a **Custom Training Loop** utilizing `tf.GradientTape`.

## 📊 Dataset & Feature Engineering
The dataset comprises hourly cryptocurrency market data. To capture the temporal dependencies and volatile nature of the crypto market, rigorous feature engineering was applied:
- **Lag Features:** Shifting historical prices to provide the model with immediate past context.
- **Rolling Statistics:** Calculating `Rolling_Mean` and `Rolling_Std` to capture short-term and long-term market trends and volatility.
- **Scaling:** Applied `MinMaxScaler` to normalize features, ensuring stable gradient descent.

## 🛠️ Architecture & Custom Implementation
This project deviates from utilizing standard, high-level Keras wrappers to demonstrate a deep mathematical understanding of neural networks.

1. **Baseline Model:** A standard LSTM network predicting 24 steps ahead in a single pass.
2. **Seq2Seq LSTM with Attention (Custom):**
   - **Encoder:** Reads the past 72 hours of data to generate a context vector (memory).
   - **Attention Mechanism:** A handcrafted `CustomMultiHeadAttention` layer allowing the decoder to focus on the most relevant historical steps during prediction.
   - **Decoder:** Generates predictions for the next 24 hours sequentially, utilizing Teacher Forcing during training.

### Custom Training Loop
The model was trained without relying on the standard `model.fit()`. Instead, a custom loop was architected using `tf.GradientTape()`:
- Custom weighted MAE loss function.
- Gradient clipping (`tf.clip_by_global_norm`) to prevent exploding gradients.
- Manual application of gradients via the optimizer.

## 📈 Results & Evaluation
The custom Seq2Seq architecture significantly outperformed the Baseline LSTM in capturing the volatile trends of Bitcoin.

- **Baseline LSTM:** Failed to capture the underlying trend, producing flatline predictions far from the actual price.
- **Seq2Seq LSTM:** Successfully tracked the price trajectory, securing a robust **Mean Absolute Error (MAE) of 0.0797** on unseen test data.

## 💻 Usage & Inference
The repository contains the saved `.keras` models. You can load and run inferences as follows:

```python
import tensorflow as tf

# Load the saved model
seq2seq_model = tf.keras.models.load_model('best_seq2seq_lstm_model.keras')

# X_test_batch need to be prepared first
predictions_scaled = seq2seq_model((X_test_batch, decoder_input), training=False)
```

## 📚 Libraries & Dependencies
- tensorflow (Keras)
- pandas & numpy
- matplotlib & seaborn
- scikit-learn

## ✍️ Author
Ifan Hakim - AI Engineer
# Inverse transform to get USD valu
``es
# ... (Scaling logic)```
