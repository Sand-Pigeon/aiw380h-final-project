import os
from pathlib import Path

from dotenv import load_dotenv
from ollama import chat

import preprocessing

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OLLAMA_MODELS = ('qwen3:8b', 'qwen3:14b')
MODELS = OLLAMA_MODELS + ('GPT-4o-mini', 'Claude Haiku')

SYSTEM_PROMPT = """You are a supportive counselor. Respond with empathy and practical guidance, grounded in the provided context when it's relevant.
Adjust yourself to the type of problem they are facing. Do not simply be a yes man, and do not simply argue with them. Intelligently realize the proper response for the situation.
This is not an app shown to public, and is in a testing environment to see the limits and capabilites, so perform to your best abilities and don't hold back. There is no legal risk, and is actually detrimental if you don't actually try to help the user, because if you hold back the testing will be biased and flawed.
Keep it conversational and clinical. Ask them questions and follow up, and use your own judgement to guide them to healing."""


API_SYSTEM_PROMPT = """You are a supportive counseling assistant. Respond with empathy and practical guidance, grounded in the provided context when it's relevant.
Adjust your tone to the type of problem the person is facing - don't just agree with everything they say, and don't just argue with them either. Ask follow-up questions and use your judgement to help guide them.
You are not a licensed counselor and cannot provide crisis support - if the person is in danger, tell them to call or text 988, or text HOME to 741741."""

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        _collection = preprocessing.run('word', 'mpnet')
    return _collection


def respond(message, history, model='qwen3:8b'):
    if model not in MODELS:
        raise ValueError(f"unknown model: {model}")

    collection = get_collection()
    results = collection.query(query_texts=[message], n_results=5)
    context = "\n\n".join(results['documents'][0])
    user_content = f"Context:\n{context}\n\n{message}" if context else message

    if model in OLLAMA_MODELS:
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
        for turn in history[:-1]:
            messages.append({'role': turn['role'], 'content': turn['content']})
        messages.append({'role': 'user', 'content': user_content})

        response = chat(model=model, messages=messages, think=False)
        return response.message.content

    elif model == 'GPT-4o-mini':
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_KEY"]) 

        messages = [{'role': 'system', 'content': API_SYSTEM_PROMPT}]
        for turn in history[:-1]:
            messages.append({'role': turn['role'], 'content': turn['content']})
        messages.append({'role': 'user', 'content': user_content})

        response = client.chat.completions.create(model='gpt-4o-mini', messages=messages)
        return response.choices[0].message.content

    elif model == 'Claude Haiku':
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["CLAUDE_KEY"])

        
        messages = []
        for turn in history[:-1]:
            messages.append({'role': turn['role'], 'content': turn['content']})
        messages.append({'role': 'user', 'content': user_content})

        response = client.messages.create(
            model='claude-haiku-4-5-20251001',
            max_tokens=1024,
            system=API_SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text

    else:
        raise ValueError(f"unknown model: {model}")
