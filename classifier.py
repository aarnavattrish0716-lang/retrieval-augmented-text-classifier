import os
import json
 
from dotenv import load_dotenv
from groq import Groq
 
load_dotenv()
 
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)
 
MODEL_NAME = "llama-3.1-8b-instant"
 
 
class RateLimitHit(Exception):
    pass
 
 
def build_prompt(post, similar_examples, valid_level1, valid_level2):
    prompt = (
        "You are an expert text classification system for customer reviews.\n"
        "Use ONLY the allowed labels below. A review can map to zero, one, or multiple "
        "level1/level2 pairs. Only include pairs clearly supported by the review, "
        "never guess, never invent labels. Reply with ONLY a JSON array, no markdown, "
        "no explanation. If nothing fits, reply [].\n"
        "Format: [{\"level1\": \"...\", \"level2\": \"...\"}]\n"
    )
 
    prompt += "\nAllowed Level 1 Labels: " + ", ".join(valid_level1)
    prompt += "\nAllowed Level 2 Labels: " + ", ".join(valid_level2)
 
    prompt += "\n\nExamples:\n"
 
    for example in similar_examples:
        mappings_text = ", ".join(
            f"{level1}->{level2}" for level1, level2 in example["mappings"]
        )
        prompt += f"Post: {example['post']}\nMappings: {mappings_text}\n\n"
 
    prompt += f"Now classify this review:\n{post}\n\nReturn ONLY the JSON array."
 
    return prompt
 
 
def classify_post(post, similar_examples, valid_level1, valid_level2):
    prompt = build_prompt(post, similar_examples, valid_level1, valid_level2)
 
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=300
        )
    except Exception as e:
        if "rate_limit_exceeded" in str(e) or "429" in str(e):
            raise RateLimitHit(str(e))
        raise
 
    text = response.choices[0].message.content.strip()
    text = text.replace("```json", "").replace("```", "").strip()
 
    try:
        prediction = json.loads(text)
    except json.JSONDecodeError:
        print("Invalid JSON returned by Groq:")
        print(text)
        return []
 
    validated = []
    seen = set()
 
    for item in prediction:
        level1 = str(item.get("level1", "")).strip()
        level2 = str(item.get("level2", "")).strip()
 
        if level1 in valid_level1 and level2 in valid_level2:
            pair = (level1, level2)
 
            if pair not in seen:
                seen.add(pair)
                validated.append({"level1": level1, "level2": level2})
 
    return validated[:8]
 
