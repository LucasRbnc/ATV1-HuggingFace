from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

load_dotenv()

# ------------------------
# Config simples
# ------------------------
LOCAL_MODEL = "microsoft/DialoGPT-large"

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
dim = 384
index = faiss.IndexFlatIP(dim)
documents = []

print("Carregando modelo local...")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Modelo carregado com sucesso!")

# ------------------------
# FastAPI
# ------------------------
app = FastAPI()
class Ingest(BaseModel):
    text: str

class Ask(BaseModel):
    question: str

@app.post("/ingest")
def ingest(item: Ingest):
    vec = embedder.encode([item.text], convert_to_numpy=True, normalize_embeddings=True)
    index.add(vec)
    documents.append(item.text)
    return {"status": "added", "text": item.text}

@app.post("/ask")
def ask(item: Ask):
    q_vec = embedder.encode([item.question], convert_to_numpy=True, normalize_embeddings=True)
    D, I = index.search(q_vec, 1)
    context = documents[I[0][0]] if len(documents) > 0 else "Sem contexto disponível."
    
    if "sem contexto" in context.lower():
        return {
            "answer": "Não tenho informações suficientes para responder essa pergunta. Por favor, adicione mais contexto usando o endpoint /ingest.",
            "context": context,
            "model": "smart_template"
        }
    
    question_lower = item.question.lower().strip().replace("?", "")
    
    try:
        answer = ""
        
        question_words = set(question_lower.split())
        info_indicators = {
            "nome": ["nome", "chamo", "sou"],
            "idade": ["idade", "anos", "tenho"],
            "local": ["local", "cidade", "país", "endereço"],
            "profissão": ["profissão", "trabalho", "cargo", "função"],
            "hobby": ["gosto", "hobby", "interesse", "passatempo"]
        }
        
        for info_type, keywords in info_indicators.items():
            if any(keyword in question_lower for keyword in keywords):
                context_lower = context.lower()
                for keyword in keywords:
                    if keyword in context_lower:
                        sentences = context.split('.')
                        for sentence in sentences:
                            if keyword in sentence.lower():
                                answer = sentence.strip()
                                if not answer.endswith('.'):
                                    answer += '.'
                                break
                        if answer:
                            break
                if answer:
                    break
        
        if not answer:
            try:
                prompt = f"""Com base no contexto fornecido, responda de forma natural e direta à pergunta.

Contexto: {context}

Pergunta: {item.question}

Resposta:"""
                
                inputs = tokenizer.encode(prompt, return_tensors="pt", max_length=300, truncation=True)
                
                with torch.no_grad():
                    outputs = model.generate(
                        inputs,
                        max_new_tokens=30,
                        temperature=0.1,
                        do_sample=True,
                        top_p=0.9,
                        repetition_penalty=1.2,
                        pad_token_id=tokenizer.eos_token_id,
                        no_repeat_ngram_size=3
                    )
                
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                answer = response[len(prompt):].strip()
                
                if len(answer) > 100 or not answer:
                    answer = f"Com base no contexto: {context}"
                    
            except Exception as model_error:
                answer = f"Com base no contexto: {context}"
        
        if not answer or len(answer.strip()) < 5:
            answer = f"Com base no contexto: {context}"
        
        return {"answer": answer, "context": context, "model": "intelligent"}
        
    except Exception as e:
        return {"error": f"Erro interno: {str(e)}"}

@app.get("/")
def root():
    return {
        "status": "API funcionando", 
        "model": LOCAL_MODEL,
        "documents_loaded": len(documents)
    }
