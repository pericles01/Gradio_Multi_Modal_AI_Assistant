# 🤖 Gradio Multi-Modal Chatbot  
![chatbot](./gradio_multi_modal_chatbot.png)

Welcome to my glorious quest to tame the mighty beasts known as **Large Language Models (LLMs)**!  
Some people climb mountains… I tried to recreate ChatGPT, Gemini, and Claude in my own garage (well, Python environment).  
Call it curiosity, madness, or simply **#LearningByDoing**, but it’s been one heck of a ride. 🔥

---

# 🚀 What Can This Chatbot Do?

Short answer?  
**Basically anything its OpenAI, Gemini, or Claude overlords can do.**

Long answer?  
- 📝 Text conversations like a polite (or chaotic) AI assistant  
- 🎤 Voice input—because typing is *so* 2023  
- 🤹 Multi-model juggling: OpenAI, Gemini & Claude via their Python APIs  
- 🌐 Powered by Gradio, because I’m not a web dev wizard… yet

If those frontier models can handle it, this chatbot will *at least try really hard*. 😄

---

# 🛠️ Installation (a.k.a. Summoning the Beast)

### 1️⃣ Clone the repo  
```bash
git clone <your-repo-url>
cd your-project
```

### 2️⃣ Create a fresh virtual environment & install dependencies

```bash
python3 -m venv /path/to/new/virtual/environment
pip3 install -r requirements.txt
```

### 3️⃣ Add your API keys

Grab your shiny keys from:

* 🔑 OpenAI → https://platform.openai.com/api-keys

* 🔑 Anthropic → https://console.anthropic.com/

* 🔑 Google Gemini → https://ai.google.dev/gemini-api

Then drop them into a .env file, replacing xxxx with your API key

```
OPENAI_API_KEY=xxxx
GOOGLE_API_KEY=xxxx
ANTHROPIC_API_KEY=xxxx
```

### 4️⃣ Launch the Chatbot 🔥
```bash
python3 main.py
```
That’s it! You’re officially talking to a multi-modal monstrosity built with love. Enjoy! 😄
