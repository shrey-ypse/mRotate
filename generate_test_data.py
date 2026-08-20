import pandas as pd
import numpy as np

def generate_messy_sales_data():
    np.random.seed(42)
    n_rows = 1500
    
    # Generate Transaction ID (with duplicates)
    tx_ids = np.random.randint(100000, 100500, size=n_rows)
    
    # Generate Customer ID
    cust_ids = np.random.randint(5000, 5200, size=n_rows)
    
    # Generate Dates (some in different formats, some with extra spaces)
    dates = []
    for _ in range(n_rows):
        day = np.random.randint(1, 28)
        month = np.random.randint(1, 12)
        fmt = np.random.choice(['2023-{:02d}-{:02d}', '{:02d}/{:02d}/2023', '{:02d}-Dec-2023'])
        date_str = fmt.format(month, day)
        if np.random.rand() < 0.1:
            date_str = "  " + date_str + "  "  # leading/trailing spaces
        dates.append(date_str)
        
    # Generate Product Category (with spaces and case issues)
    categories = np.random.choice(
        [' Electronics ', 'Clothing', ' Books', 'Home & Kitchen', 'clothing', 'ELECTRONICS'], 
        size=n_rows
    )
    
    # Generate Quantity (some missing, some negative anomalies)
    qty = np.random.randint(1, 10, size=n_rows).astype(float)
    qty[np.random.choice(n_rows, size=50, replace=False)] = np.nan  # missing
    qty[np.random.choice(n_rows, size=15, replace=False)] = -2.0    # anomaly
    
    # Generate Unit Price (some formatted as strings with currency symbols, some missing)
    prices = []
    for _ in range(n_rows):
        price = round(np.random.uniform(5.0, 150.0), 2)
        if np.random.rand() < 0.15:
            price_str = f"${price}"
        else:
            price_str = str(price)
        prices.append(price_str)
    
    # Inject missing prices
    prices = np.array(prices, dtype=object)
    prices[np.random.choice(n_rows, size=40, replace=False)] = np.nan
    
    # Payment Method (case differences)
    payment = np.random.choice(['Credit Card', 'Cash', 'cash', 'E-Wallet', 'credit card'], size=n_rows)
    
    # Construct DataFrame
    df = pd.DataFrame({
        'Transaction_ID': tx_ids,
        'Customer_ID': cust_ids,
        'Date': dates,
        'Category': categories,
        'Quantity': qty,
        'Unit_Price': prices,
        'Payment': payment
    })
    
    # Inject duplicate rows
    dupes = df.sample(n=75, random_state=42)
    df = pd.concat([df, dupes], ignore_index=True)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    df.to_csv('retail_sales_messy.csv', index=False)
    print(f"Generated 'retail_sales_messy.csv' with {df.shape[0]} rows and {df.shape[1]} columns.")
    print("Anomalies injected: duplicates, negative quantities, currency symbols in prices, missing values, date format mismatches.")

if __name__ == "__main__":
    generate_messy_sales_data()
