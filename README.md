# 🎫 TicketAI – Transformer-Based Ticket Management Optimization  
# 🎫 TicketAI – Optimización de la Gestión de Tickets mediante Transformers  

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
| Programming / Programación | Python 3.10, Jupyter Notebook |
| ML / IA | PyTorch, Hugging Face Transformers |
| Data | Pandas, NumPy, Scikit-learn |
| Visualization / Visualización | Matplotlib, Seaborn |
| Deployment / Despliegue | Streamlit, FastAPI (optional) |
| Version Control / Control de versiones | Git + GitHub |

---

## 🧱 Project Structure / Estructura del proyecto

TicketAI/
│
├── .venv/ # Virtual environment / Entorno virtual
├── notebooks/ # EDA, baseline, and Transformer experiments
│ ├── 01_eda.ipynb
│ ├── 02_baseline_tfidf.ipynb
│ ├── 03_transformer.ipynb
│ └── 04_eval.ipynb
│
├── src/ # Modular code / Código modular
│ ├── preprocessing.py
│ ├── train_baseline.py
│ ├── train_transformer.py
│ └── evaluate.py
│
├── data/ # Ticket dataset / Datos (CSV simulados o reales)
├── results/ # Metrics, graphs, models
│ ├── baseline_metrics.json
│ ├── transformer_metrics.json
│ └── confusion_matrix.png
│
├── app/demo.py # Streamlit demo app
├── requirements.txt # Dependencies / Dependencias
├── .gitignore
└── README.md

yaml
Copy code

---

## 🚀 Quick Start / Inicio rápido


## 📊 Results / Resultados

## 📚 Credits

Developed by Ignacio Dottore.
Supervised by Prof. Dr. Hernán Merlino.
© 2024–2025 Ignacio Dottore. MIT License.
---