import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class Backtester:
    def __init__(self, data, strategy, initial_capital=100000):
        self.data = data
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position = 0  # 0: no position, 1: long, -1: short
        self.trades = []
        self.results = None

    def run(self):
        self.data['signal'] = self.strategy(self.data)
        self.data['returns'] = self.data['Close'].pct_change()

        for i in range(1, len(self.data)):
            signal = self.data['signal'][i]
            price = self.data['Close'][i]
            returns = self.data['returns'][i]

            if signal == 1 and self.position == 0:  # Buy
                self.position = 1
                self.trades.append({'date': self.data.index[i], 'price': price, 'quantity': self.capital / price, 'type': 'buy'})
                self.capital = 0 # All capital is used to buy
            elif signal == -1 and self.position == 0:  # Sell (short)
                self.position = -1
                self.trades.append({'date': self.data.index[i], 'price': price, 'quantity': self.capital / price, 'type': 'sell'})
                self.capital = 0 # All capital is used to short
            elif signal == 0 and self.position != 0: # Close position
                if self.position == 1: # Close long position
                    self.capital = self.trades[-1]['quantity'] * price
                    self.trades.append({'date': self.data.index[i], 'price': price, 'quantity': self.trades[-1]['quantity'], 'type': 'sell'})
                elif self.position == -1: # Close short position
                    self.capital = self.trades[-1]['quantity'] * self.trades[-1]['price'] - self.trades[-1]['quantity'] * price
                    self.trades.append({'date': self.data.index[i], 'price': price, 'quantity': self.trades[-1]['quantity'], 'type': 'buy'})
                self.position = 0

        # If still holding a position at the end, close it
        if self.position != 0:
            price = self.data['Close'].iloc[-1]
            if self.position == 1:
                self.capital = self.trades[-1]['quantity'] * price
                self.trades.append({'date': self.data.index[-1], 'price': price, 'quantity': self.trades[-1]['quantity'], 'type': 'sell'})
            elif self.position == -1:
                self.capital = self.trades[-1]['quantity'] * self.trades[-1]['price'] - self.trades[-1]['quantity'] * price
                self.trades.append({'date': self.data.index[-1], 'price': price, 'quantity': self.trades[-1]['quantity'], 'type': 'buy'})
            self.position = 0

        self.results = {'final_capital': self.capital, 'trades': self.trades}
        return self.results

    def plot_results(self):
        if self.results is None:
            print("Run the backtester first.")
            return

        trades_df = pd.DataFrame(self.trades)
        trades_df['date'] = pd.to_datetime(trades_df['date'])
        trades_df = trades_df.set_index('date')

        plt.figure(figsize=(12, 6))
        plt.plot(self.data['Close'], label='Price')

        buy_trades = trades_df[trades_df['type'] == 'buy']
        sell_trades = trades_df[trades_df['type'] == 'sell']

        plt.scatter(buy_trades.index, self.data.loc[buy_trades.index]['Close'], marker='^', color='green', label='Buy')
        plt.scatter(sell_trades.index, self.data.loc[sell_trades.index]['Close'], marker='v', color='red', label='Sell')

        plt.title('Backtesting Results')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.show()

def moving_average_strategy(data, short_window=20, long_window=50):
    """
    A simple moving average crossover strategy.
    """
    short_ma = data['Close'].rolling(window=short_window).mean()
    long_ma = data['Close'].rolling(window=long_window).mean()

    signals = np.zeros(len(data))
    signals[short_ma > long_ma] = 1
    signals[short_ma < long_ma] = -1

    # Shift signals by one to avoid lookahead bias
    signals = pd.Series(signals).shift(1).fillna(0)
    return signals

if __name__ == '__main__':
    # Generate synthetic data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=200, freq='D')
    prices = np.cumsum(np.random.randn(200)) + 100  # Simulate price movements
    data = pd.DataFrame({'Close': prices}, index=dates)

    # Initialize and run the backtester
    backtester = Backtester(data, moving_average_strategy)
    results = backtester.run()

    # Print results
    print("Final Capital:", results['final_capital'])
    print("Number of Trades:", len(results['trades']) // 2) # Divide by 2 since each trade has a buy and sell

    # Plot results
    backtester.plot_results()