import requests

def list_free_models():
    try:
        url = "https://openrouter.ai/api/v1/models"
        response = requests.get(url)
        if response.status_code == 200:
            models = response.json().get("data", [])
            print("--- Active Free Models on OpenRouter ---")
            free_models = [m.get("id") for m in models if m.get("id", "").endswith(":free")]
            for model_id in sorted(free_models):
                print(model_id)
        else:
            print(f"Failed to fetch models. Status code: {response.status_code}")
    except Exception as e:
        print(f"Error fetching models: {e}")

if __name__ == "__main__":
    list_free_models()
