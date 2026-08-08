import os
import json
from dotenv import load_dotenv

# Load environment variables (.env containing GROQ_API_KEY or GEMINI_API_KEY)
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

# prompt template string#
prompt_template_str = """
Your task is to explain the following concept **{concept}**in simple terms, i.e.
1. clear and intutive
2. concise(in 100 words)
3. Tailored specifically to me and what I already know

Use the following information about me to personalise the explaination:

-Role: Technical Project Manager in Banking and finance domain
-Background: Comfortable with python programming and software development workflows.
-Professional Interests : Development Tooling, code optimisation, documentation and LLM applications.
-Goals: To understand the concept in a way that I can explain it to my team and apply it in our projects.

The personalisation should be subtle and natural. Avoid forced references to my background or interests. Focus on making the explanation clear, engaging, and easy to understand.

"""
# creating prompt template
prompt_template = PromptTemplate.from_template(template=prompt_template_str)

# creating Model interface
model = init_chat_model(
    model=os.environ.get("GROQ_MODEL_NAME", "llama-3.3-70b-versatile"),
    model_provider="groq",
    api_key=os.environ.get("GROQ_API_KEY"),
)


def generate_explanation(input_string):
    # creating prompt
    prompt = prompt_template.format(concept=input_string)

    # generating explanation
    response = model.invoke(prompt)
    return response.content

### Simple UI

import gradio as gr

demo=gr.Interface(
    fn=generate_explanation,
    inputs=[gr.Textbox(label="Enter a concept to explain", lines=1)],
    outputs=[gr.Textbox(label="Explanation", lines=10)],
    flagging_mode="never",
    title="Concept Explainer",
    description="Enter a concept, and the model will provide a clear and concise explanation tailored to your background and interests.",
)

demo.launch()
