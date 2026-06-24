import pandas as pd

def load_and_clean_data(filepath):
    # Load dataset
    data = pd.read_csv(filepath, parse_dates=['Date'])
    
    # Handle missing values
    data = data.dropna()
    
    # Sort by date
    data = data.sort_values(by='Date')
    
    # Reset index
    data = data.reset_index(drop=True)
    
    return data

if __name__ == "__main__":
    dataset = load_and_clean_data("../data/historical_data.csv")
    print(dataset.head())
