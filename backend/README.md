# Expert backend

`expert_backend.py` serves the two expert models (Meditron3-Gemma2-2B and Qwen2.5-3B-Instruct, 4-bit) to the Streamlit app.

Run it on a GPU notebook (Colab or Kaggle T4):

```python
!pip install -q fastapi uvicorn bitsandbytes accelerate pyngrok
import os
from getpass import getpass
os.environ["NGROK_AUTHTOKEN"] = getpass("ngrok authtoken: ")
os.environ["NGROK_DOMAIN"] = "your-name.ngrok-free.dev"
!python expert_backend.py
```

Then set the printed URL as `BACKEND_URL` in the Streamlit app secrets. Check `<URL>/health` returns `{"status": "ok"}`.

Never commit the ngrok authtoken. If the backend is offline, the app falls back to `answer_cache.json`.
