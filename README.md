# NTI Multi-Agent RAG MVP

Минимально жизнеспособный проект для:

* индексации и очистки PDF-материалов НТИ;
* гибридного поиска (BM25 + semantic / FAISS);
* генерации тестовых заданий через мультиагентную схему Author → Critic → Validator;
* работы через Streamlit;
* ускорения на GPU в WSL для локальных эмбеддингов.

## Структура

* `ingestion.py` — извлечение текста из PDF, очистка, чанкинг, построение FAISS-индекса.
* `rag\_engine.py` — загрузка индекса, гибридный retrieval, форматирование цитируемого контекста.
* `agents.py` — мультиагентный pipeline на LangGraph.
* `app.py` — интерфейс Streamlit.
* `.env.example` — базовые настройки, включая WSL/GPU-переменные.

## Быстрый старт на Windows

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\activate
pip install -U pip
pip install -r requirements.txt
copy .env.example .env
```

1. Заполните `.env`.
2. Разместите PDF в каталоге `data/nti` с верхним уровнем:

   * `Для новичков`
   * `Для продвинутых`
   * `Для профи`
3. Постройте индекс:

```powershell
python ingestion.py --data-root .\\data\\nti --index-dir .\\storage\\index
```

4. Запустите интерфейс:

```powershell
streamlit run app.py
```

## Режим WSL + GPU

Этот режим имеет смысл, если вы хотите ускорить **локальные эмбеддинги** через `sentence-transformers`.
Если у вас `EMBEDDING\_PROVIDER=openai`, локальный GPU для эмбеддингов не используется.

### Рекомендуемый путь

Используйте отдельное окружение **внутри WSL**, а не Windows-venv.

### 1\. Проверка GPU в WSL

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is\_available(), torch.cuda.get\_device\_name(0) if torch.cuda.is\_available() else 'no-gpu')"
```

### 2\. Создание conda-окружения в WSL

```bash
conda create -n nti-wsl python=3.11 -y
conda activate nti-wsl
```

### 3\. Установка PyTorch с CUDA

Для CUDA 11.8:

```bash
pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio
```

### 4\. Установка базовых зависимостей проекта

```bash
pip install -r requirements.txt
```

### 5\. Опционально: заменить CPU-FAISS на GPU-FAISS

Для Linux/WSL лучше ставить `faiss-gpu` через conda:

```bash
conda install -c pytorch -c nvidia -c conda-forge faiss-gpu=1.14.1 -y
```

Если оставите `faiss-cpu`, проект все равно будет работать быстро на вашем объеме данных, а основной выигрыш даст GPU на этапе эмбеддингов.

### 6\. Настройка `.env` для локальных GPU-эмбеддингов

```dotenv
LLM\_PROVIDER=openai
OPENAI\_API\_KEY=your\_openai\_key
OPENAI\_CHAT\_MODEL=gpt-4o-mini

EMBEDDING\_PROVIDER=huggingface
EMBEDDING\_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBEDDING\_DEVICE=auto
EMBEDDING\_BATCH\_SIZE=64
USE\_FAISS\_GPU=true
```

### 7\. Сборка индекса в WSL

```bash
python ingestion.py --data-root ./data/nti --index-dir ./storage/index
```

### 8\. Запуск Streamlit в WSL

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Открывайте в Windows-браузере:

```text
http://localhost:8501
```

## Практические замечания

* GPU используется автоматически для HuggingFace-эмбеддингов, если `EMBEDDING\_DEVICE=auto` и `torch.cuda.is\_available()` возвращает `True`.
* FAISS GPU включается только если установлен GPU-вариант `faiss` и в `.env` задано `USE\_FAISS\_GPU=true`.
* Для небольшого корпуса PDF ускорение от GPU на retrieval обычно меньше, чем ускорение на этапе эмбеддингов.
* Самый безопасный и быстрый старт: GPU для эмбеддингов + FAISS CPU.

