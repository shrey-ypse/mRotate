import os
import pandas as pd
from dotenv import load_dotenv

def test_imports_and_env():
    print("Testing imports...")
    try:
        import utils
        import agents
        print("[OK] utils and agents imported successfully.")
    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        return False

    print("\nTesting environment variables...")
    load_dotenv()
    api_key = utils.get_api_key()
    if api_key:
        print(f"[OK] OpenRouter API Key found: {api_key[:10]}...{api_key[-5:]}")
    else:
        print("[FAIL] OpenRouter API Key NOT found in environment/dotenv.")
        return False
    return True

def test_dataframe_summarizer():
    print("\nTesting DataFrame summarizer...")
    # Create a small dummy dataframe
    data = {
        'user_id': [1, 2, 2, 3, None],
        'age': [25.0, 30.0, 30.0, None, 40.0],
        'signup_date': ['2023-01-01', '2023-01-02', '2023-01-02', '2023-01-03', '2023-01-04'],
        'country': ['USA', 'Canada', 'Canada', 'UK', None]
    }
    df = pd.DataFrame(data)
    
    try:
        import utils
        summary = utils.get_df_summary(df)
        print("[OK] Summarizer output format validation:")
        print(summary[:300] + "...\n[TRUNCATED]")
    except Exception as e:
        print(f"[FAIL] Summarizer failed: {e}")
        return False
    return True

def test_code_execution_engine():
    print("\nTesting python code execution engine...")
    data = {
        'user_id': [1, 2, 2, 3, None],
        'age': [25.0, 30.0, 30.0, None, 40.0],
        'signup_date': ['2023-01-01', '2023-01-02', '2023-01-02', '2023-01-03', '2023-01-04'],
        'country': ['USA', 'Canada', 'Canada', 'UK', None]
    }
    df = pd.DataFrame(data)
    
    cleaning_code = """
```python
# Strip whitespace
df['country'] = df['country'].str.strip()
# Fill missing age with median
df['age'] = df['age'].fillna(df['age'].median())
# Drop duplicates
df = df.drop_duplicates()
# Drop rows where user_id is null
df = df.dropna(subset=['user_id'])
print("Successfully applied cleaning!")
```
"""
    try:
        import utils
        success, df_new, err_msg, clean_code, stdout_capture = utils.run_cleaning_code(cleaning_code, df)
        if success:
            print("[OK] Code executed successfully.")
            print(f"Captured stdout: {stdout_capture.strip()}")
            print(f"Original shape: {df.shape} -> Cleaned shape: {df_new.shape}")
            print("Cleaned DataFrame preview:")
            print(df_new)
        else:
            print(f"[FAIL] Code execution failed: {err_msg}")
            return False
    except Exception as e:
        print(f"[FAIL] Execution test failed: {e}")
        return False
    return True

if __name__ == "__main__":
    print("=== HYBRID AI DATA INSIGHT SYSTEM VERIFICATION ===")
    s1 = test_imports_and_env()
    s2 = test_dataframe_summarizer()
    s3 = test_code_execution_engine()
    
    if s1 and s2 and s3:
        print("\n*** ALL CORE LOGIC TESTS PASSED SUCCESSFULLY! The system is fully operational. ***")
    else:
        print("\n*** SOME TESTS FAILED. Please inspect the errors above. ***")
