from google import genai
from google.genai import types
import os
import dotenv
import pandas as pd
dotenv.load_dotenv()

# The new SDK automatically looks for the GEMINI_API_KEY environment variable.
# You can also pass it explicitly: client = genai.Client(api_key="YOUR_KEY")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
def should_answer_comment(comment_text):
    """
    Instance 1: The Gatekeeper (using the new client.models.generate_content)
    """
    prompt = f"""
    Analyze the following live lecture comment: "{comment_text}"
    Respond with ONLY 'YES' if it is a relevant educational question, otherwise 'NO'.
    """
    
    # Using Gemini 1.5 Flash for speed and lower cost
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    
    return response.text.strip().upper() == "YES"

def generate_lecture_reply(comment_text, lecture_context):
    """
    Instance 2: The Expert
    """
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=[
            f"Lecture Context: {lecture_context}",
            f"Student Question: {comment_text}",
            "Answer concisely in 1-2 sentences."
        ]
    )
    
    return response.text.strip()

# --- Execution Logic ---

comments_df = pd.read_csv('Comments.csv')
for i in range(len(comments_df)):
    comment = comments_df["messageText"][i]

    if comments_df["slideContext"][i] is not None:
        context = comments_df["slideContext"][i]
    else:
        context = "Context not found in the slidex"
    print(f"Comment: {comment}, Context: {context}")
    if should_answer_comment(comment):
        answer = generate_lecture_reply(comment, context)
        print(f"Comment: {comment}\nAI Reply: {answer}")
        print("=====================================================================================\n\n")
    else:
        print("Comment filtered out.")