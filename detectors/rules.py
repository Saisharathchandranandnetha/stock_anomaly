import pandas as pd
import numpy as np

def apply_rules(df):
    """
    Applies strict rule-based anomaly detection.
    Triggers: |ret_z| > 2.5, volz > 2.5, range_pct > 95
    """
    df = df.copy()
    
    # Initialize columns
    df['rule_anomaly'] = False
    df['rule_reason'] = ""
    
    # Masks
    mask_ret_z_high = df['ret_z'].abs() > 2.5
    mask_vol_z_high = df['volz'] > 2.5
    mask_range_high = df['range_pct'] > 95.0
    
    # Combined Anomaly Flag (ANY trigger)
    df['rule_anomaly'] = mask_ret_z_high | mask_vol_z_high | mask_range_high
    
    # Generate labels (Reasons)
    # We will accumulate strings
    reasons = []
    
    for idx, row in df.iterrows():
        r = []
        if row['ret'] < 0 and abs(row['ret_z']) > 2.5:
            r.append("crash")
        elif row['ret'] > 0 and abs(row['ret_z']) > 2.5:
            r.append("spike")
            
        if row['volz'] > 2.5:
            r.append("volume_shock")
            
        if row['range_pct'] > 95.0:
            r.append("range_extreme") # Implicit label for range anomaly
            
        if not r and row['rule_anomaly']:
            # Fallback if anomaly flag is true but specific logic above missed (unlikely given logic)
            r.append("unknown_rule")
            
        df.at[idx, 'rule_reason'] = "+".join(r)
        
    return df
