import pandas as pd
import os

def generate_daily_card(all_data, output_path='daily_anomaly_card.csv'):
    """
    Generates A: Daily Anomaly Card (CSV)
    date, ticker, anomaly_flag, type, ret, ret_z, volz, range_pct, why
    """
    # Combined Flag
    df['anomaly_flag'] = df['rule_anomaly'] | df['kmeans_anomaly'] | df['dbscan_anomaly']
    
    def get_type_why(row):
        types = []
        whys = []
        
        # Rule Reasons
        if row['rule_reason']:
            types.append(row['rule_reason'])
            whys.append(f"Rule: {row['rule_reason']}")
            
        # KMeans
        if row['kmeans_anomaly']:
            whys.append(f"KMeans (Dist: {row['kmeans_dist']:.2f})")
            if not row['rule_reason']:
                types.append("clustering_anomaly")
                
        # DBSCAN
        if row['dbscan_anomaly']:
            whys.append("DBSCAN (Noise)")
            if not row['rule_reason'] and not row['kmeans_anomaly']:
                types.append("density_anomaly")
                
        return "+".join(types), "; ".join(whys)

    # Apply (might be slow, optimize if needed)
    # Vectorized approach is hard with complex string logic.
    # Iteration is fine for ~2000 rows x 10 tickers = 20k rows.
    
    type_col = []
    why_col = []
    
    for _, row in df.iterrows():
        if row['anomaly_flag']:
            t, w = get_type_why(row)
            type_col.append(t)
            why_col.append(w)
        else:
            type_col.append("")
            why_col.append("")
            
    df['type'] = type_col
    df['why'] = why_col
    
    # Select columns
    out_cols = [
        'Date', 'ticker', 'anomaly_flag', 'type', 
        'ret', 'ret_z', 'volz', 'range_pct', 'why'
    ]
    
    out_df = df[out_cols]
    out_df.columns = ['date', 'ticker', 'anomaly_flag', 'type', 'ret', 'ret_z', 'volz', 'range_pct', 'why']
    
    out_df.to_csv(output_path, index=False)
    print(f"Generated {output_path}")
    return out_df

def generate_market_card(market_df, output_path='market_day_table.csv'):
    """
    Generates B: Market-Day Table (CSV)
    date, market_ret, breadth, market_anomaly_flag
    """
    market_df.columns = ['date', 'market_ret', 'breadth', 'market_anomaly_flag']
    market_df.to_csv(output_path, index=False)
    print(f"Generated {output_path}")

def generate_monthly_report(anomaly_df, market_df, output_path='monthly_report.txt'):
    """
    Generates D: Monthly Mini-Report
    """
    with open(output_path, 'w') as f:
        # Mini-report structure not strictly defined but "Tabular summary... Date, Ticker..."
        # We'll group by Month.
        
        anomaly_df['Date'] = pd.to_datetime(anomaly_df['date'])
        anomaly_df['Month'] = anomaly_df['Date'].dt.to_period('M')
        
        for month, group in anomaly_df.groupby('Month'):
            f.write(f"\n{'='*20}\nREPORT FOR {month}\n{'='*20}\n")
            
            # Anomalies
            anomalies = group[group['anomaly_flag'] == True]
            if len(anomalies) == 0:
                f.write("No anomalies detected.\n")
            else:
                f.write(f"{'Date':<12} {'Ticker':<8} {'Type':<20} {'MarketFlag':<5} {'Explanation'}\n")
                f.write("-" * 80 + "\n")
                
                for _, row in anomalies.iterrows():
                    date_str = row['Date'].strftime('%Y-%m-%d')
                    
                    # Look up market flag
                    m_row = market_df[market_df['date'] == row['Date']]
                    m_flag = "YES" if (not m_row.empty and m_row.iloc[0]['market_anomaly_flag']) else "NO"
                    
                    f.write(f"{date_str:<12} {row['ticker']:<8} {row['type'][:20]:<20} {m_flag:<5} {row['why']}\n")
                    
        print(f"Generated {output_path}")
