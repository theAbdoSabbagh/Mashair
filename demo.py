"""Serve the two local checkpoints with a small RTL form and JSON endpoint."""
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from infer import classify

app = FastAPI(title="Mashair")


class Review(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    aspect: str = Field(default="", max_length=100)


@app.post("/predict")
def predict(review: Review):
    try:
        return classify(review.text, review.aspect)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html lang="ar" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>مشاعر | Mashair</title>
<style>
body{font:1.15rem/1.8 system-ui;background:#faf6ed;color:#123c37;margin:8vh auto;
max-width:34rem;padding:1rem}
textarea,input,button{display:block;font:inherit;width:100%;box-sizing:border-box;
padding:.65rem;border:1px solid #80a39a;border-radius:.6rem;margin:.4rem 0 1rem}
button{background:#116454;color:white;cursor:pointer}output{font-size:1.4rem}
</style>
<h1>مشاعر</h1><p>تحليل آراء نزلاء الفنادق</p>
<form><label>نص المراجعة<textarea required maxlength="2000" rows="3"
id="review">الغرفة نظيفة لكن الخدمة سيئة</textarea></label>
<label>الجانب المطلوب (اتركه فارغًا لتحليل الجملة)
<input id="target" maxlength="100" value="الخدمة"></label>
<button>تحليل</button></form><output aria-live="polite"></output>
<script>
const out=document.querySelector('output');
document.querySelector('form').onsubmit=async e=>{
  e.preventDefault();
  out.textContent='جارٍ التحليل…';
  try {
    const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:document.querySelector('#review').value,
        aspect:document.querySelector('#target').value})});
    const data=await r.json();
    const names={positive:'إيجابي',negative:'سلبي',neutral:'محايد'};
    out.textContent=r.ok ? names[data.label]+' · '+data.score :
      'تأكد من النص ومن وجود الجانب المطلوب فيه';
  } catch {out.textContent='تعذر الاتصال بالخادم';}
};
</script></html>"""
