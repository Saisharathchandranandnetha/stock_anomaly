from data.loader import download_data, load_universe
from data.processor import get_universe_tickers
import pandas as pd

def verify():
    print("Verifying Data Loader changes...")
    path = download_data()
    print(f"Data Path: {path}")
    
    universe = get_universe_tickers()
    data = load_universe(path, universe)
    
    if not data:
        print("FAILED: No data loaded.")
        return
        
    print(f"Successfully loaded {len(data)} tickers.")
    for t, df in data.items():
        print(f"Ticker: {t}")
        print(f"Rows: {len(df)}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"First Date: {df['Date'].min()}")
        print(f"Last Date: {df['Date'].max()}")
        print("Data Sample:")
        print(df.head(2))
        break # Just show one to be concise
        
    print("VERIFICATION SUCCESSFUL: Local data loaded.")

if __name__ == "__main__":
    verify()
