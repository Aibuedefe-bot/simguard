import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

data = pd.read_csv('../data/raw/telecom_sim_swap_dataset.csv')


def load_data():
    #print(data.head(2))
    #print(data.tail(2))
    #print(data.shape)
    print(data.info())
    #print(data.dtypes)
    #print(data.describe())

def view_data():
    print(data['Is_Fraud'])
    print(data[['Customer_Segment', 'Is_Fraud']])

    print(data.iloc[0])

def fraudlent_count():
    # fraud = data['Is_Fraud'] == 0
    fraud = data[data['Is_Fraud'] == 0]
    print(fraud)

def mean_min_max():
    print(data['Is_Fraud'].mean())
    print(data['Is_Fraud'].min())
    print(data['Is_Fraud'].max())

def plot_data():
    plt.figure(figsize=(10, 6))
    plt.plot(data['Is_Fraud'], data['Customer_Segment'])
    plt.title('Fraudulent vs Customer Segment')
    plt.xlabel('Is_Fraud')
    plt.ylabel('Customer_Segment')
    plt.show()

def plot_data_with_grid():
    plt.figure(figsize=(10, 6))
    plt.plot(data['Is_Fraud'], data['Customer_Segment'], color="red", linestyle="--", marker="o", markersize=5, markerfacecolor="blue")
    plt.title('Fraudulent vs Customer Segment Style with Grid')
    plt.xlabel('Is_Fraud')
    plt.ylabel('Customer_Segment')
    plt.grid(True)
    plt.show()

def plot_data_multiple_lines():
    plt.figure(figsize=(10, 6))
    plt.plot(data['Is_Fraud'], data['Customer_Segment'], color="red", linestyle="--", marker="o", markersize=5, markerfacecolor="blue")
    plt.plot(data['Is_Fraud'], data['Account_Age_Days'], color="green", linestyle="-.", marker="s", markersize=5, markerfacecolor="orange")
    plt.title('Fraudulent vs Customer Segment and Account Age Style with Grid')
    plt.xlabel('Is_Fraud')
    plt.ylabel('Customer_Segment and Account_Age_Days')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    #load_data()
    #view_data()
    #fraudlent_count()
    #mean_min_max()
    #plot_data()
    #plot_data_with_grid()
    plot_data_multiple_lines()