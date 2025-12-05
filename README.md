# 📚 Sistema RAG com FastAPI e HuggingFace

## 🚀 Características

- **API REST** com FastAPI
- **Busca Vetorial** usando FAISS
- **Embeddings** com Sentence Transformers
- **Modelo de Linguagem** DialoGPT-large da Microsoft
- **RAG (Retrieval-Augmented Generation)** para respostas contextualizadas

## 🛠️ Tecnologias Utilizadas

- **FastAPI**: Framework web para criação da API
- **Sentence Transformers**: Geração de embeddings semânticos
- **FAISS**: Biblioteca de busca vetorial de alta performance
- **Transformers (HuggingFace)**: Modelo de linguagem DialoGPT
- **PyTorch**: Framework de deep learning

## 📦 Instalação

### Pré-requisitos
- Python 3.8+
- pip

### Passos

1. Clone o repositório
```bash
git clone <url-do-repositorio>
cd HuggingFace
```

2. Instale as dependências
```bash
pip install -r requirements.txt
```

3. (Opcional) Crie um arquivo `.env` para configurações adicionais

## 🎯 Como Usar

### Iniciar o servidor

```bash
uvicorn app:app --reload
```

O servidor estará disponível em `http://localhost:8000`

### Endpoints da API

#### 1. **GET /** - Status da API
Verifica se a API está funcionando e retorna informações sobre o modelo.

**Resposta:**
```json
{
  "status": "API funcionando",
  "model": "microsoft/DialoGPT-large",
  "documents_loaded": 0
}
```

#### 2. **POST /ingest** - Adicionar Documentos
Adiciona texto ao banco de conhecimento do sistema.

**Request Body:**
```json
{
  "text": "Meu nome é João e tenho 25 anos."
}
```

**Resposta:**
```json
{
  "status": "added",
  "text": "Meu nome é João e tenho 25 anos."
}
```

#### 3. **POST /ask** - Fazer Perguntas
Faz uma pergunta baseada nos documentos adicionados.

**Request Body:**
```json
{
  "question": "Qual é o meu nome?"
}
```

**Resposta:**
```json
{
  "answer": "Meu nome é João.",
  "context": "Meu nome é João e tenho 25 anos.",
  "model": "intelligent"
}
```

## 💡 Exemplos de Uso

### Exemplo com cURL

```bash
# Adicionar documento
curl -X POST "http://localhost:8000/ingest" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Meu nome é Maria e trabalho como engenheira de software.\"}"

# Fazer pergunta
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Qual é a profissão mencionada?\"}"
```

### Exemplo com Python

```python
import requests

# URL base da API
BASE_URL = "http://localhost:8000"

# Adicionar documento
response = requests.post(f"{BASE_URL}/ingest", json={
    "text": "Eu gosto de programar em Python e fazer projetos de IA."
})
print(response.json())

# Fazer pergunta
response = requests.post(f"{BASE_URL}/ask", json={
    "question": "Qual linguagem de programação é mencionada?"
})
print(response.json())
```

## 🔧 Arquitetura do Sistema

### Fluxo de Funcionamento

1. **Ingestão de Documentos** (`/ingest`):
   - Texto é convertido em embedding vetorial
   - Vetor é armazenado no índice FAISS
   - Texto original é guardado na lista de documentos

2. **Busca e Resposta** (`/ask`):
   - Pergunta é convertida em embedding
   - FAISS busca o documento mais similar
   - Sistema aplica estratégias inteligentes:
     - Extração direta por palavras-chave
     - Geração de resposta com modelo DialoGPT
     - Fallback para contexto quando necessário

### Componentes Principais

- **Embedder**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensões)
- **Índice FAISS**: IndexFlatIP (Inner Product)
- **Modelo de Linguagem**: `microsoft/DialoGPT-large`

## ⚙️ Configurações

### Modelos Utilizados

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
  - Leve e rápido
  - 384 dimensões
  
- **Language Model**: `microsoft/DialoGPT-large`
  - Conversação natural
  - Pré-treinado em diálogos

### Parâmetros de Geração

```python
max_new_tokens=30          # Máximo de tokens gerados
temperature=0.1            # Baixa para respostas diretas
top_p=0.9                  # Nucleus sampling
repetition_penalty=1.2     # Penaliza repetições
no_repeat_ngram_size=3     # Evita repetição de frases
```