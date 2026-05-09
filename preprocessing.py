import pandas as pd
import numpy as np
import os

import logging

logging.basicConfig(
    filename='app.log',        # file where logs will be saved
    level=logging.INFO,        # minimum level to log
    format='%(asctime)s - %(levelname)s - %(message)s'
)


df= pd.read_csv("D:/DATA science projects/timeseries/train_egg_sales.csv", sep=";")

    



if df['Date'].dtype == 'object':
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)


df=df
logging.info(df.head())
logging.info(df.dtypes)
logging.info(df.describe)


    
    




