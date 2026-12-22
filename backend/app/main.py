from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.database import Base, engine, ensure_audit_columns
from app.db import base
from app.api.analyze_api import router as analyze_router
from app.api.auth_api import router as auth_router
from app.middleware.security_headers import SecurityHeadersMiddleware
from app.api.upload_api import router as upload_router

Base.metadata.create_all(bind=engine)
ensure_audit_columns()

app = FastAPI(
    title="MedShield AI API",
    description="Medical MRI authenticity and tumor analysis API",
    version="1.0.0",
)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(upload_router)
app.include_router(analyze_router)


@app.get("/")
def root():
    return {
        "message": "MedShield AI API is running"
    }
