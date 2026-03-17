import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def get_clinical_report(prediction_result: dict) -> str:
    """
    Generate a structured clinical report using OpenAI based on LUNA16 model findings.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ OpenAI API Key not found. Please configure .env file."

    client = OpenAI(api_key=api_key)
    
    label = prediction_result.get("label", "Unknown")
    confidence = prediction_result.get("confidence", 0.0)
    num_nodules = prediction_result.get("num_nodules", 0)
    
    model_id = os.getenv("OPENAI_MODEL_ID", "gpt-4o-mini")

    system_prompt = (
        "You are RadiologyAI, a specialized assistant for thoracic imaging. "
        "Your task is to synthesize a professional medical report from AI model outputs of a LUNA16 CT scan. "
        "Use technical radiology terminology. Be precise and objective."
    )

    user_content = (
        f"Generate a medical report based on the following AI analysis:\n"
        f"- Finding: {label}\n"
        f"- Confidence: {confidence:.2%}\n"
        f"- Number of distinct segmentation regions (nodules): {num_nodules}\n\n"
        "The report should include:\n"
        "1. **OBSERVATIONS**: Technical description of the finding.\n"
        "2. **DIAGNOSTIC ASSESSMENT**: Level of certainty and malignancy risk.\n"
        "3. **RECOMMENDATIONS**: Suggested clinical follow-up based on standard protocols (like Fleischner Society guidelines)."
    )

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.3,
            max_tokens=600,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ Error generating report: {str(e)}"
