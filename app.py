import gradio as gr
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import re

MODEL_NAME = "your-username/monk-gpt"  # CHANGE THIS to your HF username/repo
MAX_LENGTH = 250
TEMPERATURE = 0.8
TOP_P = 0.9

print("Loading Monk GPT model...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

# Set padding token
tokenizer.pad_token = tokenizer.eos_token

# Move to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()
print(f"Model loaded on {device}")

def generate_response(question, max_length, temperature, top_p):
    """
    Generate a philosophical response from the monk.
    """
    if not question or question.strip() == "":
        return "Please ask a question, seeker."
    
    # Format the input
    prompt = f"Q: {question} A:"
    
    # Tokenize
    inputs = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the answer part
    if "A:" in response:
        response = response.split("A:")[-1].strip()
    else:
        response = response[len(prompt):].strip()
    
    # Clean up any remaining Q: or A: artifacts
    response = re.sub(r'^Q:.*?A:', '', response).strip()
    
    return response

def chat_function(question, max_length, temperature, top_p):
    try:
        response = generate_response(
            question, 
            int(max_length), 
            float(temperature), 
            float(top_p)
        )
        return response
    except Exception as e:
        return f"🙏 The monk is deep in meditation. Please try again.\n\nError: {str(e)}"

SAMPLE_QUESTIONS = [
    "What is the meaning of life?",
    "How do I find inner peace?",
    "Why do we suffer?",
    "How do I let go of past mistakes?",
    "What is true love?",
    "How do I deal with loneliness?",
    "What is the purpose of work?",
    "How do I forgive someone who hurt me?",
    "What happens after death?",
    "How do I find my purpose?",
    "Why am I so afraid of failure?",
    "How do I stay calm in difficult times?",
    "What is the secret to happiness?",
    "How do I overcome anxiety?",
    "What is the nature of the mind?"
]

# ==================== GRADIO INTERFACE ====================
with gr.Blocks(
    title="🧘 Monk GPT - Philosophical Wisdom",
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="purple",
        neutral_hue="slate",
    ),
    css="""
        .gradio-container { max-width: 1200px; margin: 0 auto; }
        .monk-header { text-align: center; padding: 1.5rem 0; }
        .monk-avatar { font-size: 4rem; }
        .response-box { min-height: 200px; }
        .example-btn { margin: 4px; }
        .footer { text-align: center; padding: 1.5rem 0; color: #666; font-size: 0.9rem; }
        .monk-quote { font-style: italic; color: #4a5568; padding: 1rem; background: #f7fafc; border-radius: 10px; }
    """
) as demo:
    
    # Header
    gr.Markdown("""
    <div class="monk-header">
        <div class="monk-avatar">🧘</div>
        <h1 style="font-size: 2.5rem; margin: 0.5rem 0;">Monk GPT</h1>
        <p style="font-size: 1.2rem; color: #4a5568; max-width: 600px; margin: 0 auto;">
            Seek wisdom about life, love, death, career, and the nature of existence.
        </p>
    </div>
    """)
    
    # Main Layout
    with gr.Row():
        with gr.Column(scale=2):
            # Question Input
            question_input = gr.Textbox(
                label="Your Question",
                placeholder="What troubles your heart today, seeker?",
                lines=3,
                max_lines=5,
                elem_classes="question-input"
            )
            
            # Buttons
            with gr.Row():
                submit_btn = gr.Button("🧘 Seek Wisdom", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear", variant="secondary", size="lg")
            
            # Advanced Settings
            with gr.Accordion("⚙️ Advanced Settings", open=False):
                with gr.Row():
                    max_length_slider = gr.Slider(
                        minimum=50,
                        maximum=500,
                        value=250,
                        step=10,
                        label="Response Length"
                    )
                    temperature_slider = gr.Slider(
                        minimum=0.1,
                        maximum=1.5,
                        value=0.8,
                        step=0.05,
                        label="Creativity (Temperature)"
                    )
                    top_p_slider = gr.Slider(
                        minimum=0.5,
                        maximum=1.0,
                        value=0.9,
                        step=0.05,
                        label="Diversity (Top-P)"
                    )
        
        with gr.Column(scale=2):
            # Response Output
            response_output = gr.Textbox(
                label="Monk's Wisdom",
                lines=12,
                max_lines=20,
                interactive=False,
                elem_classes="response-box",
                placeholder="The monk will answer here..."
            )
    
    # Example Questions Section
    gr.Markdown("### 💭 Ask the Monk")
    gr.Markdown("Click any question below to ask the monk:")
    
    # Create example buttons in a grid
    example_buttons = []
    for i, question in enumerate(SAMPLE_QUESTIONS):
        btn = gr.Button(
            question, 
            size="sm", 
            variant="secondary",
            elem_classes="example-btn"
        )
        example_buttons.append(btn)
        
        # Connect each button to set the question
        btn.click(
            fn=lambda q=question: q,
            inputs=[],
            outputs=question_input
        )
    
    # Additional feature: Random question generator
    with gr.Row():
        random_btn = gr.Button("🎲 Surprise Me!", variant="secondary", size="sm")
        random_btn.click(
            fn=lambda: SAMPLE_QUESTIONS[__import__('random').randint(0, len(SAMPLE_QUESTIONS)-1)],
            inputs=[],
            outputs=question_input
        )
    
    # Event Handlers
    submit_btn.click(
        fn=chat_function,
        inputs=[question_input, max_length_slider, temperature_slider, top_p_slider],
        outputs=response_output
    )
    
    question_input.submit(
        fn=chat_function,
        inputs=[question_input, max_length_slider, temperature_slider, top_p_slider],
        outputs=response_output
    )
    
    clear_btn.click(
        fn=lambda: ("", ""),
        outputs=[question_input, response_output]
    )
    
    # Footer
    gr.Markdown("""
    <div class="footer">
        <p>🧘 Trained on 3500+ philosophical conversations</p>
        <p style="font-size: 0.8rem; color: #888;">
            The monk's words are for reflection, not advice. Use wisely.
        </p>
    </div>
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False  
    )