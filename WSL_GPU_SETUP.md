# WSL + GPU setup for NTI RAG MVP

## Goal
Run local embedding generation in WSL with NVIDIA GPU acceleration and optionally move FAISS search to GPU.

## Suggested stack
- WSL 2 + Ubuntu
- Python 3.11
- PyTorch with CUDA 11.8 wheels
- sentence-transformers on CUDA
- optional FAISS GPU via conda

## Commands
```bash
cd /mnt/c/Users/dimaa/natasha/diploma/project
conda create -n nti-wsl python=3.11 -y
conda activate nti-wsl
pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio
pip install -r requirements.txt
conda install -c pytorch -c nvidia -c conda-forge faiss-gpu=1.14.1 -y
cp .env.example .env
```

## Recommended `.env`
```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_key
OPENAI_CHAT_MODEL=gpt-4o-mini

EMBEDDING_PROVIDER=huggingface
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBEDDING_DEVICE=auto
EMBEDDING_BATCH_SIZE=64
USE_FAISS_GPU=true
```

## Validation
```bash
python - <<'PY'
import torch
print('cuda_available =', torch.cuda.is_available())
print('device_count =', torch.cuda.device_count())
if torch.cuda.is_available():
    print('gpu =', torch.cuda.get_device_name(0))
PY
```

## Build the index
```bash
python ingestion.py --data-root ./data/nti --index-dir ./storage/index
```

## Run UI
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
