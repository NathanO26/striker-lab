"""Optional: let Claude look at the key frames plus the measurements and explain the goal simply."""
from __future__ import annotations
import base64, json, os, re
from .categories import CATEGORIES, KEYS

MODEL = os.environ.get("STRIKER_LAB_MODEL", "claude-sonnet-5-5")


def _img(path):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.b64encode(open(path, "rb").read()).decode()}}


def review(ana, keyframes, me=None, striker_foot=None):
    """Returns a dict (summary, sections, practice, key_lesson) or None if no API key."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("  (no ANTHROPIC_API_KEY set: skipping AI review; the measured report is still created)")
        return None
    import anthropic
    client = anthropic.Anthropic()
    names = sorted(keyframes)
    content = []
    for k in names:
        content += [{"type": "text", "text": f"Image: {k.split('_', 1)[1].replace('_', ' ')}"}, _img(keyframes[k])]
    sections = "\n".join(f'  "{k}": "{t}: 1-3 simple sentences. {d}"' for _, k, t, d in CATEGORIES)
    prompt = f"""You are a football coach explaining a goal to a beginner attacker.
The images above are annotated key frames (yellow box = striker, red = defenders, orange = goalkeeper, blue line = striker run,
yellow line = ball path, white arrow = head direction, BH = striker body height).
Computer-vision measurements (estimates, may contain errors):
{json.dumps({"metrics": ana["metrics"], "timeline": ana["timeline"]}, indent=1)[:9000]}

About the person asking: {me or 'a beginner learning to play as an attacker'}. Their stronger foot: {striker_foot or 'unknown'}.

Rules: use very simple words and short sentences; explain any football term once. Only state what the images or the
measurements support. If something can't be judged, write "Can't tell from this clip" and say what footage would help.
Never invent player names. In "decision", say what the striker could see and what YOU would do differently or the same,
and say what the person asking should think about.
Return ONLY JSON:
{{"summary":"3 short sentences: how this goal happened","sections":{{
{sections}
}},"practice":["3 simple drills to copy this skill"],"key_lesson":"one sentence"}}"""
    content.append({"type": "text", "text": prompt})
    msg = client.messages.create(model=MODEL, max_tokens=4000, messages=[{"role": "user", "content": content}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    if not data:
        print("  (AI reply could not be parsed; skipping AI section)")
    return data
