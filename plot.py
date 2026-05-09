import os
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from pandas.plotting import lag_plot

from preprocessing import df

# =========================
# Setup
# =========================
OUTPUT_DIR = "outputs/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    filename='logs/visualize.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def save_plot(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path)
    plt.close()
    logging.info(f"Saved plot: {path}")

try:
    logging.info("Visualization started")

    # Time series
    plt.figure(figsize=(12,5))
    plt.plot(df.index, df['Egg Sales'])
    plt.title("Time Series")
    save_plot("timeseries.png")

    # Rolling
    for w in [7, 30]:
        df[f'roll_{w}'] = df['Egg Sales'].rolling(w).mean()
        plt.figure(figsize=(12,5))
        plt.plot(df['Egg Sales'], label='Original')
        plt.plot(df[f'roll_{w}'], label=f'{w}-MA')
        plt.legend()
        save_plot(f"rolling_{w}.png")

    # Histogram
    plt.figure()
    plt.hist(df['Egg Sales'], bins=30)
    save_plot("distribution.png")

    # Weekly seasonality
    df['dow'] = df.index.dayofweek
    sns.boxplot(x='dow', y='Egg Sales', data=df)
    save_plot("weekly_boxplot.png")

    # Lag plot
    plt.figure()
    lag_plot(df['Egg Sales'], lag=7)
    save_plot("lag7.png")

    # Decomposition
    dec = seasonal_decompose(df['Egg Sales'], model='additive', period=7)
    fig = dec.plot()
    fig.set_size_inches(12,8)
    plt.savefig(os.path.join(OUTPUT_DIR, "decomposition.png"))
    plt.close()

    # ACF/PACF
    plt.figure()
    plot_acf(df['Egg Sales'], lags=40)
    save_plot("acf.png")

    plt.figure()
    plot_pacf(df['Egg Sales'], lags=40)
    save_plot("pacf.png")

    logging.info("Visualization completed")

except Exception as e:
    logging.error(f"Error in visualize: {str(e)}")