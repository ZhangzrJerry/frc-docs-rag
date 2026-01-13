# FRC Q&A Assistant

This is an intelligent Q&A system built with [AgentScope](https://github.com/modelscope/agentscope) and Large Language Models (LLMs), designed specifically for FRC (FIRST Robotics Competition) teams. It utilizes RAG (Retrieval-Augmented Generation) technology to provide accurate technical support based on official documentation.

## ✨ Features

*   **🤖 Flexible Model Support**: Supports any OpenAI-compatible API, including:
    *   **Remote APIs**: OpenAI (GPT-4o), DeepSeek, Moonshot, etc.
    *   **Local Models**: Local LLMs deployed via LM Studio, Ollama, etc. (e.g., Qwen, Llama).
*   **📚 Multi-Source RAG**: Retrieves information from a comprehensive set of FRC documentation using `KeywordRetrieval` (BM25):
    *   FRC Official Documentation
    *   AdvantageKit
    *   AdvantageScope
    *   Choreo
    *   Phoenix 5 & 6 Documentation
    *   PhotonVision
*   **💬 Streaming Chat Interface**: A dual-column Streamlit interface with typewriter-style streaming responses.
*   **🔍 Source Citation**: Displays referenced documentation sources immediately during answer generation to ensure credibility.
*   **💾 Persistent Storage**: Saves chat history and model configurations in browser LocalStorage.
*   **⚙️ Easy Configuration**: Configure the Model Base URL, API Key, and Model Name directly from the frontend UI.

## 🛠️ Installation

### 1. Prerequisites
Ensure you have Python 3.9+ installed.

### 2. Install Dependencies
```bash
pip install -r qa_system/requirements.txt
```

### 3. Prepare Knowledge Base
This project relies on local documentation files. Please ensure the `knowledge` directory contains the following documentation structures (built or downloaded from their respective open-source projects):
*   `knowledge/frc-docs/source/docs`
*   `knowledge/AdvantageKit/docs/docs`
*   `knowledge/AdvantageScope/docs/docs`
*   `knowledge/Choreo/docs`
*   `knowledge/Phoenix5-Documentation/source`
*   `knowledge/Phoenix6-Documentation/source/docs`
*   `knowledge/photonvision/docs/source/docs`

## 🚀 Quick Start

### 1. Prepare Model API
You need an OpenAI-compatible API. This can be:
*   **A Remote Provider**: e.g., OpenAI, DeepSeek. Get your `API Key` and the `Base URL`.
*   **A Local Service**: e.g., LM Studio running at `http://localhost:1234/v1`.

### 2. Run the Application
Run the following command in the project root directory:
```bash
streamlit run app.py
```

### 3. Configure Model
1.  Open your browser and navigate to `http://localhost:8501`.
2.  Click the **⚙️ Configuration** button at the bottom of the left sidebar.
3.  Enter your model configuration:
    *   **Base URL**: 
        *   Remote: e.g., `https://api.openai.com/v1` or `https://api.deepseek.com`
        *   Local: e.g., `http://localhost:1234/v1`
    *   **API Key**: Your API key (or any string like `lm-studio` for local models without auth).
    *   **Model Name**: e.g., `gpt-4o`, `deepseek-chat`, or `qwen2.5-coder-14b-instruct`.
4.  Click **Save Configuration**.

### 4. Start Chatting
You can now ask technical questions about FRC! For example:
> "How do I choose the right Robot Framework?"
> "How to calibrate the camera in PhotonVision?"

## 📂 Project Structure

```
├── app.py                  # Main Streamlit Frontend Application
├── qa_system/              # Core Backend Modules
│   ├── service.py          # Chat Service, Agent Management, Model Config
│   ├── keyword_retrieval.py # RAG Implementation (Keyword Retrieval)
│   ├── verify_system.py    # System Verification Script
│   └── requirements.txt    # Project Dependencies
└── knowledge/              # Documentation Data (User Provided)
```
