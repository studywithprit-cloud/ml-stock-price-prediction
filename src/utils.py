import matplotlib.pyplot as plt

def plot_predictions(true_prices, predicted_prices):
    plt.plot(true_prices, label='True Price')
    plt.plot(predicted_prices, label='Predicted Price')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.show()
