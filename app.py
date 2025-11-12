import os
import re
import uuid
import requests
import pandas as pd
import streamlit as st
import torch
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tqdm import tqdm
tqdm.pandas()

# transformers / hf
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForTokenClassification, DataCollatorForTokenClassification
from transformers import TrainingArguments, Trainer
from datasets import Dataset
import numpy as np
import evaluate

# sentence-transformers
from sentence_transformers import SentenceTransformer, util

# pdf reader & hf hub
import PyPDF2
from huggingface_hub import login, whoami

# load env
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

# Streamlit page config
st.set_page_config(page_title="Smart Hiring Manager", layout="wide")
st.title("👨‍💻 Smart Hiring Assistance")

# Base project folder (mounted Drive path)
BASE_DIR = "/content/drive/MyDrive/CSC-546-NLP/Mini Project-2-Personal/App"

# Define directories
JOB_DIR = os.path.join(BASE_DIR, "Job Requirements")
RESUME_DIR = os.path.join(BASE_DIR, "Resume")
CANDIDATE_DIR = os.path.join(BASE_DIR, "Candidate Reports")
MODEL_DIR_LOCAL = os.path.join(BASE_DIR, "Model/fine_tuned_xlm_roberta_ner_local")

# Create them if they don’t exist
os.makedirs(JOB_DIR, exist_ok=True)
os.makedirs(RESUME_DIR, exist_ok=True)
os.makedirs(CANDIDATE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_DIR_LOCAL), exist_ok=True)

# -------------------------
# Helper utilities
# -------------------------
def extract_job_text(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code != 200:
            return ""
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return " ".join(soup.stripped_strings)
    except Exception:
        return ""

def extract_skills_from_text(text, skill_list):
    return list({s for s in skill_list if re.search(rf"\b{re.escape(s)}\b", text, re.IGNORECASE)})

def load_pdf_text(path):
    text = ""
    try:
        reader = PyPDF2.PdfReader(path)
        for p in reader.pages:
            t = p.extract_text()
            if t:
                text += t + " "
    except Exception:
        pass
    return text.strip()

# -------------------------
# Cached heavy resources
# -------------------------
@st.cache_resource(show_spinner=True)
def get_summarizer_bart():
    model_name = "facebook/bart-large-cnn"
    return pipeline("summarization", model=model_name, tokenizer=model_name, device_map="auto", token=HF_TOKEN)

@st.cache_resource(show_spinner=True)
def get_summarizer_pegasus():
    model_name = "google/pegasus-cnn_dailymail"
    # AutoTokenizer + model
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    return pipeline("summarization", model=model, tokenizer=tok, device_map="auto")

@st.cache_resource(show_spinner=True)
def get_semantic_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer("all-MiniLM-L6-v2", device=device)

@st.cache_resource(show_spinner=True)
def get_generator_small():
    # fast generator for Tab3 default: FLAN-T5 small or similar (faster)
    model_name = "google/flan-t5-small"  # faster and cheap
    return pipeline("text2text-generation", model=model_name, device_map="auto", token=HF_TOKEN)

@st.cache_resource(show_spinner=True)
def get_generator_mistral():

    # model_name = "mistralai/Mistral-7B-Instruct-v0.3"
    # model_name = "facebook/opt-1.3b"
    model_name = "tiiuae/falcon-7b-instruct"
    return pipeline("text-generation", model=model_name, torch_dtype=torch.float16, device_map="auto", token=HF_TOKEN)

# Choose default generator (fast) but allow override in UI
generator_default = get_generator_small()
pegasus_summarizer = get_summarizer_pegasus()
bart_summarizer = get_summarizer_bart()
semantic_model = get_semantic_model()

# -------------------------
# Tab layout
# -------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Job Requirement Generator",
    "🧾 Resume Analyzer & Model Trainer",
    "🧠 Smart Hiring Report",
    "📈 Hiring Manager Short-listing Dashboard"
])

# -------------------------
# TAB 1: Job Requirement Generator
# -------------------------
with tab1:
    st.header("📋 Job Requirement Generator")
    st.markdown("Enter job URLs (one per line) or paste a job description, optionally provide skill keywords.")

    urls_text = st.text_area("Job URLs (one per line)")
    job_text_input = st.text_area("Or paste job description text")
    skills_input = st.text_area("Common skills (comma-separated)", value="Python, SQL, Pandas, NumPy, Power BI, Tableau, Machine Learning, Deep Learning, NLP, Cloud Deployment")
    use_bart = st.checkbox("Use BART summarizer (facebook/bart-large-cnn) — recommended", value=True)

    if st.button("Generate Job Requirement File"):
        skill_list = [s.strip() for s in skills_input.split(",") if s.strip()]
        job_entries = []

        url_lines = [u.strip() for u in urls_text.splitlines() if u.strip()]
        if url_lines:
            st.info(f"Processing {len(url_lines)} URLs...")
            for url in url_lines:
                text = extract_job_text(url)
                if not text:
                    st.warning(f"Couldn't fetch text from {url}")
                    continue
                summ = (bart_summarizer if use_bart else pegasus_summarizer)(text[:4000], max_length=300, min_length=80, do_sample=False)[0]["summary_text"]
                title_match = re.search(r"(Data\s*Scientist|Data\s*Analyst|Machine\s*Learning|Engineer|Developer|Manager|Architect|Specialist)", summ, re.IGNORECASE)
                title = title_match.group(0) if title_match else "Unknown Role"
                skills = extract_skills_from_text(text, skill_list)
                job_id = str(uuid.uuid4()).replace("-", "")[:8]
                job_entries.append({"job_id": job_id, "title": title, "description": summ, "required_skills": skills})
        elif job_text_input.strip():
            text = job_text_input.strip()
            summ = (bart_summarizer if use_bart else pegasus_summarizer)(text[:4000], max_length=300, min_length=80, do_sample=False)[0]["summary_text"]
            title_match = re.search(r"(Data\s*Scientist|Data\s*Analyst|Machine\s*Learning|Engineer|Developer|Manager|Architect|Specialist)", summ, re.IGNORECASE)
            title = title_match.group(0) if title_match else "Unknown Role"
            skills = extract_skills_from_text(text, skill_list)
            job_entries.append({"job_id": str(uuid.uuid4())[:8], "title": title, "description": summ, "required_skills": skills})
        else:
            st.warning("Please provide at least one URL or job description text.")
            st.stop()

        if job_entries:
            df_jobs = pd.DataFrame(job_entries)
            os.makedirs(JOB_DIR, exist_ok=True)
            out_path = os.path.join(JOB_DIR, "job_requirements.csv")
            df_jobs.to_csv(out_path, index=False)
            st.success(f"Saved {len(df_jobs)} job entries to {out_path}")
            st.dataframe(df_jobs)
            st.download_button("Download job_requirements.csv", df_jobs.to_csv(index=False).encode("utf-8"), file_name="job_requirements.csv")

# -------------------------
# TAB 2: Resume Analyzer & NER Trainer (with caching where appropriate)
# -------------------------
with tab2:
    st.header("🧾 Resume Analyzer & Model Trainer")
    st.markdown("""
    Upload PDF resumes. The app will:
    - Save PDFs to `./Resume/`
    - Auto-create multi-label NER dataset (SKILL, TITLE) using `job_requirements.csv`
    - Fine-tune `xlm-roberta-base` (one-time / optional)
    - Use fine-tuned model to run NER, compute semantic matching, summarize resumes and save outputs
    """)

    uploaded_files = st.file_uploader("Upload resume PDFs (multiple)", type=["pdf"], accept_multiple_files=True)
    start_analysis = st.button("Analyze Resumes (Create dataset, optional Train, Match & Summarize)")

    # Save any uploaded files immediately
    if uploaded_files:
        saved = 0
        for f in uploaded_files:
            dest = os.path.join(RESUME_DIR, f.name)
            with open(dest, "wb") as out:
                out.write(f.getbuffer())
            saved += 1
        st.success(f"Saved {saved} resumes to {RESUME_DIR}")

    if start_analysis:
        # Check HF token
        if not HF_TOKEN:
            st.error("HF_TOKEN missing in .env. Add it and restart the app.")
            st.stop()


        # Load job requirements file from the Job Requirements folder
        job_csv_path_candidates = [
            os.path.join(JOB_DIR, fn)
            for fn in ("job_requirements.csv",)  # ← add a comma to make it a tuple
            if os.path.exists(os.path.join(JOB_DIR, fn))
        ]

        if not job_csv_path_candidates:
            st.error("❌ No job_requirements.csv found in Job Requirements folder. Please generate it first in Tab 1.")
            st.stop()

        # Read the first available job requirements file
        df_jobs = pd.read_csv(job_csv_path_candidates[0])
        st.info(f"✅ Loaded {len(df_jobs)} job descriptions.")


        # Load resumes
        files = sorted([fn for fn in os.listdir(RESUME_DIR) if fn.lower().endswith(".pdf")])
        if not files:
            st.error("No resumes in ./Resume. Upload files and try again.")
            st.stop()

        resumes = []
        for idx, fn in enumerate(files):
            path = os.path.join(RESUME_DIR, fn)
            txt = load_pdf_text(path)
            resumes.append({"candidate_id": f"C{idx+1:03d}", "resume_text": txt, "file": fn})
        df_resumes = pd.DataFrame(resumes)
        st.success(f"Loaded {len(df_resumes)} resumes.")

        # 1) Auto-label NER dataset (simple matching using job skills & titles)
        st.info("Preparing auto-labeled NER dataset from resumes...")
        all_skills = set()
        for s in df_jobs["required_skills"].astype(str):
            try:
                skills_list = eval(s) if isinstance(s, str) else s
                for sk in skills_list:
                    all_skills.add(str(sk))
            except Exception:
                for tok in re.split(r"[,\|;]", str(s)):
                    tok = tok.strip()
                    if tok:
                        all_skills.add(tok)
        all_titles = set(df_jobs["title"].astype(str).tolist())
        all_skills = {s for s in all_skills if s}

        train_ner_data = []
        for text in df_resumes["resume_text"].tolist():
            tokens = re.findall(r"\w+|\S", text)
            ner_tags = []
            for token in tokens:
                if token in all_skills:
                    ner_tags.append(1)
                elif token in all_titles:
                    ner_tags.append(2)
                else:
                    ner_tags.append(0)
            train_ner_data.append({"tokens": tokens, "ner_tags": ner_tags})
        if len(train_ner_data) < 2:
            st.error("Not enough auto-labeled examples to train NER. Provide more resumes or job skills.")
            st.stop()

        ds = Dataset.from_list(train_ner_data)
        ds = ds.train_test_split(test_size=0.2)
        train_ds = ds["train"]
        test_ds = ds["test"]
        label_list = ["O", "SKILL", "TITLE"]
        st.success("NER dataset prepared.")

        # 2) Tokenize & align labels (no caching, but safe)
        st.info("Tokenizing + aligning labels...")
        tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base", use_fast=True)

        def tokenize_and_align_labels(examples, max_length=128):
            tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True, padding="max_length", max_length=max_length)
            labels = []
            for i, label in enumerate(examples["ner_tags"]):
                word_ids = tokenized_inputs.word_ids(batch_index=i)
                previous_word_idx = None
                label_ids = []
                for word_idx in word_ids:
                    if word_idx is None:
                        label_ids.append(-100)
                    elif word_idx != previous_word_idx:
                        lab = int(label[word_idx]) if word_idx < len(label) else 0
                        if lab < 0 or lab >= len(label_list):
                            lab = 0
                        label_ids.append(lab)
                    else:
                        label_ids.append(-100)
                    previous_word_idx = word_idx
                labels.append(label_ids)
            tokenized_inputs["labels"] = labels
            return tokenized_inputs

        tokenized_train = train_ds.map(lambda ex: tokenize_and_align_labels(ex, max_length=128), batched=True, remove_columns=train_ds.column_names)
        tokenized_eval = test_ds.map(lambda ex: tokenize_and_align_labels(ex, max_length=128), batched=True, remove_columns=test_ds.column_names)

        st.write("Sample unique labels in tokenized train:", list({int(x) for ex in tokenized_train.select(range(min(50, len(tokenized_train)))) for x in ex["labels"] if int(x) != -100}))

        # 3) Fine-tune NER model (optional)
        st.info("Preparing to fine-tune xlm-roberta-base for NER. This is optional and can be skipped.")
        run_training = st.checkbox("Run NER training now (only if you want to fine-tune). Recommended: skip for first runs", value=False)
        model_repo_name = None

        if run_training:
            st.info("Starting fine-tuning (smoke-run: 1 epoch, small batch).")
            model = AutoModelForTokenClassification.from_pretrained("xlm-roberta-base", num_labels=len(label_list), id2label={i:l for i,l in enumerate(label_list)}, label2id={l:i for i,l in enumerate(label_list)})

            args = TrainingArguments(
                output_dir="ner_model_xlm_roberta",
                per_device_train_batch_size=2,
                per_device_eval_batch_size=2,
                num_train_epochs=1,
                evaluation_strategy="no",
                save_strategy="epoch",
                learning_rate=2e-5,
                weight_decay=0.01,
                logging_dir="./logs",
                logging_steps=50
            )

            data_collator = DataCollatorForTokenClassification(tokenizer)
            metric = evaluate.load("seqeval")

            def compute_metrics(p):
                preds, labels = p
                preds = np.argmax(preds, axis=2)
                true_predictions = [
                    [label_list[p] for (p,l) in zip(pred, lab) if l!=-100]
                    for pred, lab in zip(preds, labels)
                ]
                true_labels = [
                    [label_list[l] for (p,l) in zip(pred, lab) if l!=-100]
                    for pred, lab in zip(preds, labels)
                ]
                if not true_predictions:
                    return {}
                results = metric.compute(predictions=true_predictions, references=true_labels)
                return {"precision": results.get("overall_precision", 0), "recall": results.get("overall_recall", 0), "f1": results.get("overall_f1", 0)}

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_eval,
                tokenizer=tokenizer,
                data_collator=data_collator,
                compute_metrics=compute_metrics
            )

            try:
                trainer.train()
                st.success("NER training completed (smoke-run).")
            except Exception as e:
                st.error(f"NER training failed: {e}")
                st.stop()

            # push to hub if possible
            try:
                login(token=HF_TOKEN)
                user = whoami()
                model_repo_name = f"{user['name']}/smart-hiring-ner-{uuid.uuid4().hex[:8]}"
                trainer.push_to_hub(model_repo_name, use_temp_dir=True)
                st.success(f"Pushed model to hub: https://huggingface.co/{model_repo_name}")
            except Exception as e:
                st.warning(f"Could not push to hub (saved locally). Error: {e}")
                trainer.save_model(MODEL_DIR_LOCAL)
                model_repo_name = MODEL_DIR_LOCAL

        else:
            # If not training, try to use local model if exists, else skip to inference using no-ner
            if os.path.exists(MODEL_DIR_LOCAL):
                model_repo_name = MODEL_DIR_LOCAL
            else:
                model_repo_name = None

        # 4) Use fine-tuned model (if available) to run NER inference; otherwise skip or run basic keyword extraction
        st.info("Running NER inference on resumes (if fine-tuned model exists) or fallback to keyword extraction.")
        if model_repo_name:
            tokenizer_inf = AutoTokenizer.from_pretrained(model_repo_name)
            model_inf = AutoModelForTokenClassification.from_pretrained(model_repo_name)
            device_id = 0 if torch.cuda.is_available() else -1
            ner_pipe = pipeline("ner", model=model_inf, tokenizer=tokenizer_inf, device=device_id, aggregation_strategy="simple")
            def ner_extract(text):
                try:
                    ents = ner_pipe(text[:4096])
                    skills = [e["word"] for e in ents if e.get("entity_group","").upper()=="SKILL"]
                    titles = [e["word"] for e in ents if e.get("entity_group","").upper()=="TITLE"]
                    return list(set(skills)), list(set(titles))
                except Exception:
                    return [], []
            df_resumes[["extracted_skills", "extracted_titles"]] = df_resumes["resume_text"].progress_apply(lambda t: pd.Series(ner_extract(t)))
        else:
            # fallback: simple keyword matching using all_skills/all_titles
            def fallback_extract(text):
                s = extract_skills_from_text(text, list(all_skills))
                t = list({tt for tt in all_titles if re.search(rf"\b{re.escape(tt)}\b", text, re.IGNORECASE)})
                return s, t
            df_resumes[["extracted_skills","extracted_titles"]] = df_resumes["resume_text"].progress_apply(lambda t: pd.Series(fallback_extract(t)))

        st.success("NER extraction complete (or fallback used).")

        # 5) Semantic matching (SentenceTransformer)
        st.info("Computing semantic similarity (resume ↔ job description)...")
        sem_model = semantic_model  # cached
        matches = []
        for _, job in df_jobs.iterrows():
            job_desc = str(job["description"])[:2000]
            for _, cand in df_resumes.iterrows():
                try:
                    a = sem_model.encode(cand["resume_text"][:2000], convert_to_tensor=True)
                    b = sem_model.encode(job_desc, convert_to_tensor=True)
                    sim = float(util.cos_sim(a,b).cpu().numpy())
                except Exception:
                    sim = 0.0
                matches.append({"job_id": job["job_id"], "title": job["title"], "candidate_id": cand["candidate_id"], "similarity": round(sim, 4)})
        df_ranked = pd.DataFrame(matches).sort_values(["job_id","similarity"], ascending=[True, False])
        st.success("Semantic matching completed.")

        # 6) Summarize resumes (Pegasus, cached)
        st.info("Summarizing resumes using Pegasus (safe truncation)...")
        pegasus = pegasus_summarizer  # cached
        def safe_pegasus(text, max_len=1024):
            txt = text[:max_len]
            try:
                return pegasus(txt, max_length=150, min_length=40, do_sample=False)[0]["summary_text"]
            except Exception as e:
                return f"[Error summarizing: {e}]"

        df_resumes["summary"] = df_resumes["resume_text"].progress_apply(lambda t: safe_pegasus(t))

        # Save reports
        os.makedirs(CANDIDATE_DIR, exist_ok=True)
        df_resumes[["candidate_id","resume_text","summary","extracted_skills","extracted_titles"]].to_csv(os.path.join(CANDIDATE_DIR,"candidate_report.csv"), index=False)
        df_ranked.to_csv(os.path.join(CANDIDATE_DIR,"candidate_ranking.csv"), index=False)
        st.success(f"Saved candidate_report.csv and candidate_ranking.csv to {CANDIDATE_DIR}")
        st.download_button("Download candidate_report.csv", df_resumes.to_csv(index=False).encode("utf-8"), file_name="candidate_report.csv")
        st.download_button("Download candidate_ranking.csv", df_ranked.to_csv(index=False).encode("utf-8"), file_name="candidate_ranking.csv")
        st.write(df_ranked.head(50))


# -------------------------
# TAB 3: Smart Hiring Manager Clean Report (Auto or Manual)
# -------------------------
with tab3:
    st.header("🧠 Summary Report Generator")

    st.write("You can either **auto-load files** from Drive or **manually upload** them below.")

    # Select file loading mode
    input_mode = st.radio(
        "Select Input Method:",
        ["📂 Auto-load from Drive Path", "📤 Manual Upload"],
        horizontal=True
    )

    # Initialize placeholders
    df_rank = None
    df_sum = None

    # ----------------- Option 1: Auto-load -----------------
    if input_mode == "📂 Auto-load from Drive Path":
        st.text(f"Looking for files in: `{CANDIDATE_DIR}`")

        rank_path = os.path.join(CANDIDATE_DIR, "candidate_ranking.csv")
        report_path = os.path.join(CANDIDATE_DIR, "candidate_report.csv")

        if st.button("🔄 Load Files Automatically"):
            if os.path.exists(rank_path) and os.path.exists(report_path):
                try:
                    df_rank = pd.read_csv(rank_path)
                    df_sum = pd.read_csv(report_path)
                    st.success(f"✅ Loaded both files from {CANDIDATE_DIR}")
                    st.write("**Candidate Ranking Preview:**")
                    st.dataframe(df_rank.head())
                    st.write("**Candidate Summary Preview:**")
                    st.dataframe(df_sum.head())
                except Exception as e:
                    st.error(f"Error loading files: {e}")
            else:
                st.error("❌ Required files not found in the directory. Please verify file names and paths.")

    # ----------------- Option 2: Manual Upload -----------------
    elif input_mode == "📤 Manual Upload":
        ranking_file = st.file_uploader("Upload candidate_ranking.csv", type=["csv"])
        summary_file = st.file_uploader("Upload candidate_report.csv", type=["csv"])

        if ranking_file is not None:
            df_rank = pd.read_csv(ranking_file)
            st.success(f"✅ Loaded {ranking_file.name}")

        if summary_file is not None:
            df_sum = pd.read_csv(summary_file)
            st.success(f"✅ Loaded {summary_file.name}")

    # ----------------- Model Selection -----------------
    use_mistral = st.checkbox(
        "Use Mistral-7B for generation (requires HF_TOKEN & GPU) — otherwise FLAN-T5-small is used",
        value=False
    )

    # ----------------- Generation Logic -----------------
    if df_rank is not None and df_sum is not None:
        df_merge = pd.merge(df_rank, df_sum, on="candidate_id", how="left")

        # choose generator
        if use_mistral and 'HF_TOKEN' in globals() and HF_TOKEN:
            generator = get_generator_mistral()
            st.info("Using Mistral-7B model")
        else:
            generator = generator_default
            st.info("Using FLAN-T5-small model")

        if st.button("🚀 Generate Summary Report"):
            st.info("Generating reports — please wait, this may take a while depending on number of candidates.")
            progress = st.progress(0)

            def gen_report_row(row):
                title = row.get("title", "")
                sim = row.get("similarity", "")
                summary = row.get("summary", "")

                prompt = f"""
You are a professional Hiring Manager evaluating a candidate for the role of {title}.
Candidate match score: {sim}
Candidate summary: {summary}

Write a concise, professional evaluation (~120-180 words) covering:
- Top technical strengths
- Relevant experience and fit for the role
- Areas for development
- Clear recommendation (Highly Suitable / Suitable / Needs Improvement)

Respond only with the final evaluation (no labels or extra commentary).
"""
                try:
                    out = generator(prompt, max_new_tokens=200, temperature=0.6, do_sample=True, top_p=0.9)
                    text = out[0]["generated_text"]
                    if prompt in text:
                        text = text.split(prompt)[-1].strip()
                    return text.strip()
                except Exception as e:
                    return f"[Generation error: {e}]"

            reports = []
            for i, (_, row) in enumerate(df_merge.iterrows()):
                rep = gen_report_row(row)
                reports.append(rep)
                progress.progress((i + 1) / len(df_merge))

            df_merge["report"] = reports

            # Save to Drive
            out_path = os.path.join(CANDIDATE_DIR, "smart_hiring_manager_clean_report.csv")
            df_merge.to_csv(out_path, index=False)
            st.success(f"✅ Clean report saved to {out_path}")

            st.dataframe(df_merge.head())

            st.download_button(
                "📥 Download Clean Report",
                df_merge.to_csv(index=False).encode("utf-8"),
                "smart_hiring_manager_clean_report.csv",
                "text/csv"
            )

    else:
        st.info("Please upload or auto-load both `candidate_ranking.csv` and `candidate_report.csv` to generate reports.")


# -----------------------------
# TAB 4: Hiring Manager – Review & Shortlist Candidates
# -----------------------------
with tab4:
    st.header("👩‍💼 Hiring Manager – Review & Shortlist Candidates")

    st.markdown("""
    This section allows the Hiring Manager to:
    - Load candidate-job match reports (`smart_hiring_manager_clean_report.csv`)
    - View and filter candidates by **similarity score**
    - Select the top candidates manually
    - Generate and download the final shortlist as `final_ranking_report.csv`
    """)

    # === Directories and filenames ===
    REPORT_FILE = os.path.join(CANDIDATE_DIR, "smart_hiring_manager_clean_report.csv")
    FINAL_FILE = os.path.join(CANDIDATE_DIR, "final_ranking_report.csv")
    os.makedirs(CANDIDATE_DIR, exist_ok=True)

    # === Step 1: Load report ===
    uploaded_report = st.file_uploader(
        "📄 Upload 'smart_hiring_manager_clean_report.csv' (optional)",
        type=["csv"],
        help="If not uploaded, the app will try to load from Candidate Reports folder automatically."
    )

    if uploaded_report is not None:
        df_report = pd.read_csv(uploaded_report)
        st.success(f"Loaded uploaded report with {len(df_report)} entries.")
    elif os.path.exists(REPORT_FILE):
        df_report = pd.read_csv(REPORT_FILE)
        st.success(f"Loaded local report from {REPORT_FILE} with {len(df_report)} entries.")
    else:
        st.warning("⚠️ No report found. Please upload 'smart_hiring_manager_clean_report.csv' or generate it in previous steps.")
        st.stop()

    # Basic data validation
    expected_cols = {"job_id", "title", "candidate_id", "summary", "report", "similarity"}
    if not expected_cols.issubset(df_report.columns):
        st.error(f"❌ The file must include these columns: {expected_cols}")
        st.stop()

    # === Step 2: Similarity Filter ===
    st.subheader("🎯 Filter Top Candidates by Similarity")
    max_sim = float(df_report["similarity"].max())
    min_sim = float(df_report["similarity"].min())

    # Slider for similarity threshold
    similarity_threshold = st.slider(
        "Select similarity threshold",
        min_value=min_sim,
        max_value=max_sim,
        value=(min_sim + max_sim) / 2,
        step=0.01
    )

    # Dropdown to pick top N candidates per job
    top_n = st.number_input(
        "Number of top candidates per job to display",
        min_value=1, max_value=50, value=5, step=1
    )

    # Filter candidates
    df_filtered = df_report[df_report["similarity"] >= similarity_threshold].copy()

    # Rank candidates per job
    df_filtered["rank"] = df_filtered.groupby("job_id")["similarity"].rank("dense", ascending=False)
    df_top = df_filtered[df_filtered["rank"] <= top_n].sort_values(["job_id", "rank"])

    if df_top.empty:
        st.warning("No candidates match the current filter. Try lowering the similarity threshold.")
        st.stop()

    st.success(f"Displaying {len(df_top)} shortlisted candidates based on filters.")

    # === Step 3: Interactive Selection ===
    st.subheader("✅ Select Candidates to Finalize")

    selected_candidates = []
    unique_jobs = df_top["job_id"].unique()

    for job in unique_jobs:
        st.markdown(f"### 🧩 Job ID: `{job}` – {df_top[df_top['job_id'] == job]['title'].iloc[0]}")
        subset = df_top[df_top["job_id"] == job]

        for _, row in subset.iterrows():
            checkbox_label = f"[{row['candidate_id']}] (Similarity: {row['similarity']:.2f})"
            if st.checkbox(checkbox_label, key=f"{job}_{row['candidate_id']}"):
                selected_candidates.append(row)

            # Expandable summary
            with st.expander(f"View Summary – {row['candidate_id']}"):
                st.write(f"**Summary:** {row['summary']}")
                st.markdown(f"**Report:** {row['report']}")

    # === Step 4: Finalize Selection ===
    if st.button("💾 Generate Final Ranking Report"):
        if not selected_candidates:
            st.warning("Please select at least one candidate to generate the final list.")
            st.stop()

        df_final = pd.DataFrame(selected_candidates)[["job_id", "title", "candidate_id", "summary", "report"]]
        df_final.to_csv(FINAL_FILE, index=False)
        st.success(f"✅ Final ranking report saved to {FINAL_FILE}")

        # Download button
        csv_bytes = df_final.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Final Ranking Report",
            data=csv_bytes,
            file_name="final_ranking_report.csv",
            mime="text/csv"
        )

        st.dataframe(df_final)

    else:
        st.info("Select candidates and click 'Generate Final Ranking Report' to create the shortlist.")

