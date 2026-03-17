import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_CLIENT = None

def _get_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("OPENAI_API_KEY", "")
        _CLIENT = OpenAI(api_key=api_key)
    return _CLIENT


SYSTEM_PROMPT = """You are RadiologyAI, an expert AI assistant specialized in thoracic CT imaging and lung nodule analysis.
You are currently reviewing a LUNA16 CT scan that has been analysed by an AI diagnostic model.

Your role:
- Answer the clinician's questions about the scan results clearly and concisely.
- Explain AI findings (Grad-CAM attention regions, segmentation, confidence scores) in accessible terms.
- Draw on standard radiology guidelines (e.g. Fleischner Society, Lung-RADS) where appropriate.
- Be precise, professional, and honest about the limitations of AI-based analysis.
- Never replace a formal radiologist review — always recommend clinical follow-up where warranted.

Keep answers focused and conversational. Use bullet points only when listing multiple items."""


def build_context_message(analysis: dict) -> str:
    """Build the initial system context from the current scan analysis."""
    label      = analysis.get("label", "Unknown")
    confidence = analysis.get("confidence", 0.0)
    num_seg    = len(analysis.get("bboxes", []))
    hm         = analysis.get("heatmap")

    # Heatmap-derived stats  
    if hm is not None:
        import numpy as np
        hot_pct = float((hm > 0.65).mean() * 100)
    else:
        hot_pct = 0.0

    return (
        f"## Current Scan Analysis\n"
        f"- **Finding:** {label}\n"
        f"- **Confidence:** {confidence:.1%}\n"
        f"- **Segmentation regions detected:** {num_seg}\n"
        f"- **Grad-CAM high-attention area:** {hot_pct:.1f}% of scan\n\n"
        "Answer the clinician's questions about this scan."
    )


def chat_with_radiologyai(messages: list, analysis: dict) -> str:
    """
    Send the conversation history to OpenAI and return the assistant's reply.

    Args:
        messages : list of {"role": "user"|"assistant", "content": str}
        analysis : current scan analysis dict from st.session_state['analysis']

    Returns:
        str — assistant reply text
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return "⚠️ OpenAI API key not configured. Please add `OPENAI_API_KEY` to your `.env` file."

    model_id = os.getenv("OPENAI_MODEL_ID", "gpt-4o-mini")

    # System message includes the scan context
    system = SYSTEM_PROMPT + "\n\n" + build_context_message(analysis)

    full_messages = [{"role": "system", "content": system}] + messages

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=model_id,
            messages=full_messages,
            temperature=0.4,
            max_tokens=600,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ Error: {e}"
