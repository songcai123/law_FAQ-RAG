from fastapi import FastAPI
import uvicorn
from routes import router

app = FastAPI(title="法律咨询 RAG 系统")
app.include_router(router)

if __name__ == "__main__":
    # 法律项目使用 8002 端口，避免与 edu_rag(8000) 冲突
    uvicorn.run("app:app", host="0.0.0.0", port=8002, reload=False)
