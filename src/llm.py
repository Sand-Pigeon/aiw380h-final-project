import os
import re
from pathlib import Path

from dotenv import load_dotenv
from ollama import chat

load_dotenv(Path(__file__).resolve().parent.parent / ".env") 

SYSTEM_PROMPT = "You are a supportive counseling assistant. Select the correct answer choice. Respond with only the letter (A, B, C, or D)."

OLLAMA_MODELS = ('qwen3:8b', 'qwen3:14b')


def question_text(row):
    return f"""
    Patient Demographic: {row['Patient Demographic']}
    Mental Status Exam: {row['Mental Status Exam']}
    Presenting Problem: {row['Presenting Problem']}
    Other Context: {row['Other Contexts']}

    Question: {row['Question']}
    A: {row['Choice A']}
    B: {row['Choice B']}
    C: {row['Choice C']}
    D: {row['Choice D']}
    """


def ask(row, llm, context=""):
    question = question_text(row)
    user_content = f"Context:\n{context}\n\n{question}" if context else question

    if llm in OLLAMA_MODELS:
        response = chat(
            model=llm,
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': user_content},
            ],
            think=False,
        )
        text = response.message.content

    elif llm == 'GPT-4o-mini':
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_KEY"])  
        response = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': user_content},
            ],
        )
        text = response.choices[0].message.content

    elif llm == 'Claude Haiku':
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["CLAUDE_KEY"])
        response = client.messages.create(
            model='claude-haiku-4-5-20251001',
            max_tokens=10,
            system=SYSTEM_PROMPT,
            messages=[{'role': 'user', 'content': user_content}],
        )
        text = response.content[0].text

    else:
        raise ValueError(f"unknown llm: {llm}")

    match = re.search(r"\b([ABCD])\b", text.strip().upper())
    return match.group(1) if match else None
