import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv


load_dotenv()

# Gemini APIキーを設定
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set.")

genai.configure(api_key=api_key)

app = FastAPI()

# CORSミドルウェアを追加
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.jsの開発サーバーのURL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# リクエストとレスポンスのモデルを定義
class SummarizeRequest(BaseModel):
    text: str

class SummarizeResponse(BaseModel):
    summary: str

@app.get("/")
def root():
    return {"message": "Hello, FastAPI + Gemini"}

@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(request: SummarizeRequest):
    """
    テキストを受け取り、Gemini APIを使って要約を生成する。
    """
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        prompt = f"""以下の文章を日本語で要約してください。
指定文字数以内で、重要な内容を落とさずに4行程度にまとめてください。

---
{request.text}
---
"""
        response = await model.generate_content_async(prompt)

        # レスポンスのテキスト部分を安全に取得する
        if not response.parts:
            raise HTTPException(status_code=500, detail="Gemini APIから空のレスポンスが返されました。")

        summary_text = ''.join(part.text for part in response.parts if hasattr(part, 'text'))

        if not summary_text.strip():
             raise HTTPException(status_code=500, detail="生成された要約が空です。")

        return SummarizeResponse(summary=summary_text)

    except Exception as e:
        # エラーログをサーバーコンソールに出力するとデバッグに役立つ
        print(f"An error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"要約の生成中にエラーが発生しました: {e}")
