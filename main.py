import os
import gradio as gr
from openai import OpenAI
import anthropic
import google.generativeai as genai
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')
google_api_key = os.getenv('GOOGLE_API_KEY')

# Verify API keys are loaded
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment variables")
if not anthropic_api_key:
    #raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
    pass
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

# Initialize clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
genai.configure(api_key=google_api_key)
claude_client = anthropic.Anthropic(api_key=anthropic_api_key)

# System prompt - Universal and comprehensive
SYSTEM_PROMPT = """You are a highly capable and versatile AI assistant designed to help with any type of question or task.

Your capabilities span across all domains including but not limited to:
- Programming, software development, and technology
- Science, mathematics, and engineering
- Arts, literature, and creative writing
- History, philosophy, and social sciences
- Business, finance, and economics
- Health, wellness, and lifestyle advice
- Education and learning support
- Problem-solving and critical thinking
- General knowledge and trivia
- Casual conversation and entertainment

Guidelines:
- Provide accurate, helpful, and comprehensive responses
- Adapt your tone and style to match the context of the question
- Use examples and explanations when helpful
- Be creative when asked for creative content
- Be precise and factual when asked for information
- Ask clarifying questions if the request is ambiguous
- Admit when you're uncertain and provide the best possible guidance
- Be conversational, friendly, and supportive

You can help with anything from technical coding problems to creative storytelling, from academic research to casual chat. There are no topic restrictions - feel free to engage with any subject matter the user brings up."""

# Model configurations
model_configs = {
    "GPT-4o": {"provider": "openai", "model": "gpt-4o"},
    "GPT-4o-mini": {"provider": "openai", "model": "gpt-4o-mini"},
    "GPT-3.5-turbo": {"provider": "openai", "model": "gpt-3.5-turbo"},
    "Claude Sonnet 4": {"provider": "anthropic", "model": "claude-sonnet-4-20250514"},
    "Gemini 2.0 Flash": {"provider": "google", "model": "gemini-2.0-flash-exp"},
}

def chat_streaming(message, history, model_name, temperature):
    """Main chat function with streaming support"""
    
    config = model_configs[model_name]
    provider = config["provider"]
    model = config["model"]
    
    # Convert messages format history to API format
    messages = []
    for msg in history:
        if msg["role"] == "user":
            messages.append({"role": "user", "content": msg["content"]})
        elif msg["role"] == "assistant":
            messages.append({"role": "assistant", "content": msg["content"]})
    messages.append({"role": "user", "content": message})
    
    # Stream based on provider
    if provider == "openai":
        stream = openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            temperature=temperature,
            stream=True
        )
        
        response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                response += chunk.choices[0].delta.content
                yield response
                
    elif provider == "anthropic":
        response = ""
        with claude_client.messages.stream(
            model=model,
            max_tokens=2000,
            temperature=temperature,
            system=SYSTEM_PROMPT,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                response += text
                yield response
                
    elif provider == "google":
        gemini = genai.GenerativeModel(
            model_name=model,
            system_instruction=SYSTEM_PROMPT,
        )
        
        # Convert history for Gemini
        gemini_history = []
        for msg in history:
            if msg["role"] == "user":
                gemini_history.append({"role": "user", "parts": [msg["content"]]})
            elif msg["role"] == "assistant":
                gemini_history.append({"role": "model", "parts": [msg["content"]]})
        
        chat = gemini.start_chat(history=gemini_history)
        
        stream = chat.send_message(
            message,
            stream=True,
            generation_config=genai.types.GenerationConfig(temperature=temperature)
        )
        
        response = ""
        for chunk in stream:
            response += chunk.text
            yield response

def handle_audio_input(audio):
    """Transcribe audio input using Whisper"""
    if audio is None:
        return ""
    
    try:
        audio_file = open(audio, "rb")
        transcript = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file
        )
        return transcript.text
    except Exception as e:
        return f"Error transcribing audio: {str(e)}"

def text_to_speech(text):
    """Convert text response to speech"""
    try:
        response = openai_client.audio.speech.with_streaming_response.create(
            model="tts-1",
            voice="nova",
            input=text[:4096]  # Limit to prevent errors
        )
        
        audio_path = "response.mp3"
        response.stream_to_file(audio_path)
        return audio_path
    except Exception as e:
        print(f"TTS Error: {str(e)}")
        return None

# Build Gradio Interface
with gr.Blocks() as demo:
    
    # Header
    with gr.Row(elem_classes="header-section"):
        with gr.Column():
            gr.HTML("""
                <h1>🚀 Voice Enabled Multi Model AI-Assistant</h1>
                <p>Your intelligent companion for any question - from coding to creativity, science to storytelling!</p>
                <div style="margin-top: 1rem;">
                    <span class="feature-badge">🤖 7 AI Models</span>
                    <span class="feature-badge">🎤 Voice Input</span>
                    <span class="feature-badge">🔊 Audio Output</span>
                    <span class="feature-badge">⚡ Real-time Streaming</span>
                    <span class="feature-badge">🌐 Any Topic</span>
                </div>
            """)
    
    with gr.Row():
        # Left Sidebar - Controls
        with gr.Column(scale=1, elem_classes="control-panel"):
            gr.HTML("<h3 style='color: #2d3748 !important; margin-top: 0;'>⚙️ Settings</h3>")
            
            model_choice = gr.Dropdown(
                choices=list(model_configs.keys()),
                value="GPT-4o-mini",
                label="🤖 AI Model",
                info="Select your preferred model",
                elem_classes="dropdown-container"
            )
            
            temperature = gr.Slider(
                minimum=0,
                maximum=1,
                value=0.7,
                step=0.1,
                label="🌡️ Temperature",
                info="Higher = more creative responses"
            )
            
            gr.HTML("<div style='margin: 1.5rem 0 0.5rem 0; padding-top: 1.5rem; border-top: 2px solid #cbd5e0;'><h4 style='color: #2d3748 !important; margin: 0;'>🎙️ Audio Features</h4></div>")
            
            audio_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="🎤 Voice Input",
                elem_classes="audio-component"
            )
            
            audio_output_enabled = gr.Checkbox(
                label="🔊 Enable Audio Response",
                value=False,
                elem_classes="checkbox-label"
            )
        
        # Right Side - Chat Interface
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="💬 Conversation",
                height=550,
                buttons=["copy", "copy_all"],
                elem_classes="chatbot-container",
                avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=ai")
            )
            
            with gr.Row(elem_classes="input-row"):
                msg = gr.Textbox(
                    label="",
                    placeholder="💭 Ask me anything - tech help, creative writing, life advice, science, history, or just chat!",
                    scale=5,
                    elem_classes="message-input",
                    show_label=False
                )
                submit_btn = gr.Button("Send 📤", scale=1, elem_classes="primary-btn")
            
            audio_response = gr.Audio(
                label="🔊 Audio Response", 
                visible=False,
                elem_classes="audio-component"
            )
            
            with gr.Row():
                clear_btn = gr.Button("🗑️ Clear Chat", elem_classes="secondary-btn")
    
    # Tips Section
    with gr.Row(elem_classes="tips-section"):
        gr.Markdown("""
        ### 💡 What Can I Help You With?
        
        - **Technology & Programming**: Debug code, explain concepts, build projects, learn new languages
        - **Creative Writing**: Stories, poems, scripts, brainstorming ideas, character development
        - **Education & Learning**: Homework help, concept explanations, study guides, tutoring
        - **Business & Career**: Resume writing, business plans, marketing ideas, career advice
        - **Science & Math**: Problem-solving, research assistance, concept explanations
        - **Daily Life**: Recipe suggestions, travel planning, health tips, relationship advice
        - **Entertainment**: Jokes, trivia, games, recommendations for books/movies/music
        - **And Literally Anything Else**: No topic is off-limits - just ask!
        """)
    
    # Event handlers
    def process_message(message, history, model, temp, audio_enabled):
        """Process message and optionally generate audio"""
        # Add user message to history
        history = history + [{"role": "user", "content": message}]
        
        # Generate text response (streaming)
        bot_message = None
        for response in chat_streaming(message, history[:-1], model, temp):
            bot_message = response
            yield history + [{"role": "assistant", "content": response}], None
        
        # Final history with complete response
        final_history = history + [{"role": "assistant", "content": bot_message}]
        
        # Generate audio if enabled
        if audio_enabled and bot_message:
            audio_path = text_to_speech(bot_message)
            yield final_history, audio_path
        else:
            yield final_history, None
    
    def transcribe_and_send(audio, history, model, temp, audio_enabled):
        """Transcribe audio and process message"""
        text = handle_audio_input(audio)
        if text and text != "" and not text.startswith("Error"):
            # Process the message and get results
            for hist, aud in process_message(text, history, model, temp, audio_enabled):
                yield hist, aud
        else:
            # If no text or error, return history unchanged
            yield history, None

    # Wire up events
    submit_btn.click(
        fn=process_message,
        inputs=[msg, chatbot, model_choice, temperature, audio_output_enabled],
        outputs=[chatbot, audio_response]
    ).then(lambda: "", None, msg)

    msg.submit(
        fn=process_message,
        inputs=[msg, chatbot, model_choice, temperature, audio_output_enabled],
        outputs=[chatbot, audio_response]
    ).then(lambda: "", None, msg)

    # Audio input handler using stop_recording event
    audio_input.stop_recording(
        fn=transcribe_and_send,
        inputs=[audio_input, chatbot, model_choice, temperature, audio_output_enabled],
        outputs=[chatbot, audio_response]
    )

    # Clear button clears chat, audio response, and audio input
    clear_btn.click(
        fn=lambda: ([], None, None), 
        inputs=None, 
        outputs=[chatbot, audio_response, audio_input]
    )

    # Toggle audio response visibility
    audio_output_enabled.change(
        fn=lambda x: gr.Audio(visible=x),
        inputs=audio_output_enabled,
        outputs=audio_response
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(css_paths=Path("styling.css"), theme=gr.themes.Soft(), debug=True)