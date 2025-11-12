---
title: {{title}}
emoji: {{emoji}}
colorFrom: {{colorFrom}}
colorTo: {{colorTo}}
sdk: {{sdk}}
sdk_version: "{{sdkVersion}}"
app_file: app_v1.py
pinned: false
---

# 🤖 Smart Hiring Assistant
An **AI-powered recruitment solution** leveraging **NLP, NER, semantic similarity, and LLM-based analysis** to automate candidate evaluation, resume parsing, and shortlist generation.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App%20Framework-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Apache-yellow.svg)](https://www.apache.org/licenses/LICENSE-2.0.txt)

---

## 🚀 Overview
The **Smart Hiring Assistant** provides an **end-to-end AI-driven hiring pipeline**, empowering recruiters and hiring managers to efficiently shortlist candidates for job postings.

By combining **Named Entity Recognition (NER)**, **semantic similarity scoring**, and **LLM-based text summarization**, the tool enhances recruitment accuracy and reduces manual screening efforts.

### 🔍 Key Features
- Automated Job Requirement Extraction
- Resume Analysis and Skill Matching using NER
- Candidate Ranking using Semantic Similarity
- Interactive Hiring Dashboard for Shortlisting
- Automated Final Report Generation (`final_ranking_report.csv`)

---

## 🧠 Application Tabs
| Tab | Functionality |
|-----|----------------|
| **Tab 1** | Job Requirement Generator |
| **Tab 2** | Resume Analyzer & NER Trainer |
| **Tab 3** | Smart Hiring Manager Report Generator |
| **Tab 4** | Hiring Manager Shortlisting Dashboard |

---

## 🧩 Project Structure

```
Smart-Hiring-Assistant/
│
├── app.py                                # Main Streamlit application
├── requirements.txt                      # Required Python dependencies
├── README.md                             # Project documentation
├── .env                                  # Secret API Keys (optional)
├── Model/fine_tuned_xlm_roberta_ner_local/  # Local fine-tuned model
├── Job Requirements/                     # Input job JSON files
├── Resume/                               # Uploaded candidate resumes
├── Candidate Reports/                    # Generated ranking & report CSVs
└── .gitignore                            # Ignored files
```

---

## ⚙️ Installation and Setup

### 1️⃣ Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate       # (Linux/Mac)
venv\Scripts\activate        # (Windows)
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Streamlit App
```bash
streamlit run app.py
```

App launches at:  
👉 http://localhost:8501

---

## 🧾 Example Workflow
1. Upload Job Description → Generates structured job requirements.  
2. Upload Resumes → Extracts entities and computes similarity.  
3. Generate Smart Report → Produces candidate ranking file.  
4. Shortlist Candidates → Export final list as `final_ranking_report.csv`.

---

## 💡 Future Enhancements
- Integration with LinkedIn and Job APIs  
- Fine-tuned multilingual support  
- Voice-based HR query assistant  
- Integration with ATS systems

---

## 👨‍💻 Author
**Mohammed Golam Kaisar Hossain Bhuyan**  
🚀 AI | ML | NLP | Deep Learning Enthusiast  
🔗 [LinkedIn](https://www.linkedin.com/in/kaisarhossain) | [GitHub](https://github.com/kaisarhossain)

---

## 🪪 License
Licensed under the **Apache 2.0 License** — you are free to use and modify.


---
=======
---
title: Smart Hiring Manager App
emoji: 🐢
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: apache-2.0
short_description: Smart-Hiring-Assistant-App
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
>>>>>>> f3f984eb444ce50d2f26830c247442faab422fb5





