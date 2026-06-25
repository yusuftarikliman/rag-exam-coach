"""High-level API: generate a question and evaluate an answer.

The prompts are Turkish on purpose so the assistant's output (questions, feedback)
is in Turkish, matching the target users.
"""
from .agents import question_agent, evaluator_agent, message_text

_QUESTION_PROMPT = (
    "'{topic}' konusunda ders notlarına dayalı, açık uçlu TEK bir sınav sorusu üret. "
    "Önce search_notes aracıyla bu konuyu mutlaka araştır, sonra soruyu yaz."
)

_EVAL_PROMPT = """Bir sınav cevabını değerlendiren ADİL bir öğretmensin.

SORU: {question}

ÖĞRENCİNİN CEVABI: {answer}

Önce search_notes aracıyla bu sorunun konusunu araştır ve doğru cevabın ne olması gerektiğini belirle.
Notları, cevabın DOĞRULUĞUNU kontrol etmek ve beklenen ANA NOKTALARI saptamak için referans al.

Puanlama kuralları:
- Doğru, açık ve soruyu kapsayan cevaba yüksek puan ver (eksiksiz doğru cevap 90-100 alır).
- Cevap notlarda birebir geçmese bile, bilgi DOĞRU ve konuyla ilgiliyse puanı DÜŞÜRME.
  Notların ötesine geçen doğru bilgi ARTIDIR, asla eksi değildir.
- Yalnızca şunlar için puan kır: (a) gerçek/bilimsel HATALAR, (b) sorunun istediği ANA noktaların eksikliği.
- Notlarda detayın az olması, doğru ve kapsamlı bir cevabı cezalandırmanın gerekçesi DEĞİLDİR.

Tam olarak şu formatta ve KISA yanıt ver. Her alan EN FAZLA 1-2 cümle olsun, uzatma:
PUAN: <0-100 arası bir sayı>
GEREKÇE: <en fazla 2 cümle>
EKSİKLER: <kısa; varsa eksik/yanlış ANA noktalar, yoksa "yok">
NOTLARA GÖRE DOĞRUSU: <en fazla 2 cümlelik kısa doğru özet>"""


def generate_question(topic: str) -> str:
    """Agent 1: produce a single open-ended exam question grounded in the notes."""
    result = question_agent().invoke(
        {"messages": [("user", _QUESTION_PROMPT.format(topic=topic))]}
    )
    return message_text(result["messages"][-1])


def evaluate_answer(question: str, answer: str) -> str:
    """Agent 2: grade the student's answer against the notes (score + reason + gaps)."""
    result = evaluator_agent().invoke(
        {"messages": [("user", _EVAL_PROMPT.format(question=question, answer=answer))]}
    )
    return message_text(result["messages"][-1])
