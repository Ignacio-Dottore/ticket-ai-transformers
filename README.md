# 🎫 TicketAI – Transformer-Based Ticket Management Optimization   

---

## 🌍 Overview / Descripción general

**EN:**  
TicketAI automates the classification and resolution of support tickets using NLP and Transformer models (e.g. BERT, DistilBERT).  
The project aims to reduce resolution time, improve classification accuracy, and increase customer satisfaction in digital service companies.  
Originally developed as part of my Master’s Thesis at *Universidad Austral*, now adapted into a real-world AI Engineering project.

**ES:**  
TicketAI automatiza la clasificación y resolución de tickets de soporte utilizando modelos de Procesamiento de Lenguaje Natural (NLP) y Transformers (por ejemplo, BERT o DistilBERT).  
El objetivo del proyecto es reducir los tiempos de resolución, mejorar la precisión en la clasificación y aumentar la satisfacción del cliente en empresas de servicios digitales.  
Fue desarrollado originalmente como parte de mi *Tesis de Maestría en Ingeniería en Datos (Universidad Austral)*, y ahora adaptado a un proyecto aplicado de Ingeniería en IA.

---

## 🎯 Goals / Objetivos

**EN:**
- Automate ticket classification and escalation.
- Suggest relevant responses based on historical data.
- Reduce average resolution time by at least 30%.
- Improve support team efficiency and consistency.

**ES:**
- Automatizar la clasificación y el escalamiento de tickets.  
- Sugerir respuestas relevantes basadas en datos históricos.  
- Reducir el tiempo promedio de resolución en al menos un 30%.  
- Mejorar la eficiencia y consistencia del equipo de soporte.

---

## 🧠 Tech Stack / Tecnologías utilizadas

| Area / Área | Tools / Herramientas |
|--------------|----------------------|
| Programming / Programación | Python 3.10, Poetry / pip, Jupyter |
| ML / IA | PyTorch, Hugging Face Transformers, FAISS |
| Data | Pandas, NumPy, Scikit-learn |
| Visualization / Visualización | Matplotlib, Seaborn |
| Orchestration / Orquestación | Config-driven pipelines (`src/pipeline/*`, `scripts/run_*`) |
| Deployment / Despliegue | Streamlit, FastAPI (optional) |

---

## 🧱 Project Structure / Estructura del proyecto

```
TicketAI
├── config/                 # YAML configs (cleaning, dedup, embeddings)
├── data/                   # raw / processed CSVs (not committed)
├── notebooks/              # exploratory analysis + reporting
├── scripts/                # thin CLI entry points (run_* pipelines)
├── src/
│   ├── pipeline/           # reusable cleaning/dedup/embedding modules
│   └── utils/              # config + shared helpers
├── results/                # generated datasets, embeddings, metrics
├── requirements.txt        # Python dependencies
└── README.md
```

Each script simply loads a YAML config and calls the matching module, making the order and parameters explicit and reproducible.

---

## 🚀 Quick Start / Inicio rápido

**1. Environment / Entorno**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Run the pipeline / Ejecutar la canalización**

```
# 1) Clean raw tickets / Limpiar tickets crudos
python scripts/run_tickets_cleaning.py --config config/tickets_cleaning.yaml

# 2) Clean raw comments / Limpiar comentarios
python scripts/run_comments_cleaning.py --config config/comments_cleaning.yaml

# 3) Deduplicate tickets / Deduplicar tickets
python scripts/run_tickets_dedup.py --config config/dedup_tickets.yaml

# 4) Deduplicate comments / Deduplicar comentarios
python scripts/run_comments_dedup.py --config config/dedup_comments.yaml

# 5) Build ticket embeddings / Generar embeddings
python scripts/run_embed_tickets.py --config config/embed_tickets.yaml
```

Each command produces deterministic outputs under `data/processed` or `results/`. Edit the YAML files if you need to point at other datasets or tweak thresholds.

**3. Inspect results / Inspeccionar resultados**  
Open the notebooks (e.g., `notebooks/1_data_cleaning.ipynb`) after rerunning the pipeline to visualize the cleaned datasets, hybrid narratives, and downstream models.

---

## 📊 Results / Resultados

Key deliverables (updated as the project evolves):

- `data/processed/tickets_clean.csv` – fully cleaned ticket dataset with normalized metadata.
- `data/processed/comments_clean.csv` – cleaned comments with reliable timestamps.
- `results/deduped/…` – semantic deduplication outputs (clean + removed pairs).
- `results/ticket_embeddings.npy` + `results/ticket_metadata.json` – multilingual embeddings for RAG / retrieval tasks.

Experiments on internal benchmarks show double-digit reductions in duplicate tickets and a noticeable improvement in downstream classifier accuracy (detailed metrics coming soon).

---

## 📚 Credits

Developed by Ignacio Dottore.
Supervised by Prof. Dr. Hernán Merlino.
© 2024–2025 Ignacio Dottore. MIT License.
---
