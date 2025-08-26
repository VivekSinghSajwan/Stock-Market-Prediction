# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

# Define stock and time period
start = '2012-01-01'
end = '2022-12-21'
stock = 'GOOG'

# Download stock data
data = yf.download(stock, start, end)
data.reset_index(inplace=True)

# Moving averages
ma_100_days = data.Close.rolling(100).mean()
ma_200_days = data.Close.rolling(200).mean()

# Plot 100-day moving average
plt.figure(figsize=(8,6))
plt.plot(ma_100_days, 'r', label="100-day MA")
plt.plot(data.Close, 'g', label="Closing Price")
plt.legend()
plt.show()

# Plot 100-day & 200-day moving averages
plt.figure(figsize=(8,6))
plt.plot(ma_100_days, 'r', label="100-day MA")
plt.plot(ma_200_days, 'b', label="200-day MA")
plt.plot(data.Close, 'g', label="Closing Price")
plt.legend()
plt.show()

# Train-test split
data.dropna(inplace=True)
data_train = pd.DataFrame(data.Close[0:int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

print("Training data size:", data_train.shape[0])
print("Testing data size:", data_test.shape[0])

# Scaling data
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0,1))

data_train_scale = scaler.fit_transform(data_train)

# Creating training dataset (X = past 100 days, Y = next day)
x, y = [], []
for i in range(100, data_train_scale.shape[0]):
    x.append(data_train_scale[i-100:i])
    y.append(data_train_scale[i, 0])

x, y = np.array(x), np.array(y)

# Building the LSTM model
from keras.models import Sequential
from keras.layers import Dense, Dropout, LSTM, Input

model = Sequential()
model.add(Input(shape=(100, 1)))   # Input layer
model.add(LSTM(units=50))          # LSTM layer
model.add(Dropout(0.2))            # Dropout for regularization
model.add(Dense(units=1))          # Output layer

model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(x, y, epochs=50, batch_size=32, verbose=1)

# Model summary
model.summary()

# Preparing test dataset
pas_100_days = data_train.tail(100)
data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
data_test_scale = scaler.fit_transform(data_test)

x_test, y_test = [], []
for i in range(100, data_test_scale.shape[0]):
    x_test.append(data_test_scale[i-100:i])
    y_test.append(data_test_scale[i, 0])

x_test, y_test = np.array(x_test), np.array(y_test)

# Predictions
y_predict = model.predict(x_test)

# Inverse scaling
scale = 1 / scaler.scale_
y_predict = y_predict * scale
y_test = y_test * scale

# Plot predictions vs original
plt.figure(figsize=(10,8))
plt.plot(y_predict, 'r', label='Predicted Price')
plt.plot(y_test, 'g', label='Original Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()

# Save model
model.save('Stock_Predictions_Model.keras')
