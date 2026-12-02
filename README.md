# MeetBrief AI — AI Video & Meeting Intelligence Assistant

**Turn YouTube videos and meeting recordings into structured summaries, action items, key decisions, open questions, and an interactive RAG-powered Q&A chat.**

---

## Preview

### Meeting Overview & Insights
![MeetBrief AI Meeting Overview](assets/meeting_overview.jpg)

### AI Chat with Meeting Transcript (RAG)
![MeetBrief AI Chat](assets/ai_chat.png)

---

## Key Features

- **Multi-Source Audio & Video Input:** Paste any **YouTube URL** (`yt-dlp`) or upload local audio/video files (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.flac`, `.mkv`, `.mov`).
- **Multilingual Speech-to-Text:** Supports **English** (OpenAI Whisper) and **Hinglish** (Sarvam AI STT).
- **Automated Meeting Intelligence (Groq + LangChain LCEL):**
  - Auto-generated meeting title and concise bullet-point summary
  - Extracted **Action Items** with owner, deadline, and completion tracking
  - **Key Decisions** & **Open Questions**
- **Interactive AI Chat (RAG):** Ask follow-up questions grounded strictly in the meeting transcript using **ChromaDB** + **HuggingFace Embeddings** (`all-MiniLM-L6-v2`).
- **Persistent Meeting History:** Processed meetings, action-item progress, and chat threads are saved locally so they survive browser refreshes.
- **One-Click Exports:** Download the full transcript (`.txt`) or structured meeting notes (`.md`).

---

## Project Structure

```text
Video-Agent/
├── app.py                  # Streamlit web application (UI + session persistence)
├── main.py                 # Core pipeline & CLI entry point
├── core/
│   ├── transcriber.py      # Speech-to-text (Whisper / Sarvam AI)
│   ├── summarizer.py       # Map-reduce summarization & title generation
│   ├── extractor.py        # Action items, key decisions & open questions
│   ├── vector_store.py     # ChromaDB & HuggingFace embeddings setup
│   └── rag_engine.py       # LangChain LCEL RAG Q&A chain
├── utils/
│   └── audio_processor.py  # YouTube download, WAV conversion & chunking
├── assets/                 # UI screenshots for documentation
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── .gitignore              # Excluded secrets, venv, media & runtime data
```

---

## Getting Started

### 1. Prerequisites
- **Python 3.10+**
- **FFmpeg** installed and available on your system `PATH` (required by `pydub` and `yt-dlp`).

### 2. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```

Edit `.env`:
```env
GROQ_API_KEY=your_groq_api_key_here
WHISPER_MODEL=tiny
SARVAM_API_KEY=your_sarvam_api_key_here
SARVAM_STT_MODEL=saaras:v2.5
```

### 5. Run the App
**Streamlit Web UI:**
```bash
streamlit run app.py
```

**CLI Mode:**
```bash
python main.py
```

---

## Tech Stack

- **Frontend:** Streamlit
- **LLM & Orchestration:** Groq (`ChatGroq`), LangChain (LCEL)
- **Speech-to-Text:** OpenAI Whisper, Sarvam AI
- **Vector Store & Embeddings:** ChromaDB, Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Media Processing:** `yt-dlp`, `pydub`, FFmpeg

