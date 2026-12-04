
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.dataset import router as dataset_router
from app.routes.chat import router as chat_router
from app.routes.ml import router as ml_router


app = FastAPI(
    title="AI Data Science Copilot",
    description="An AI-powered platform for automated data science",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routes.
app.include_router(dataset_router)
app.include_router(chat_router)
app.include_router(ml_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to AI Data Science Copilot!",
        "status": "Backend is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
