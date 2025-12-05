"""
run_meditron_spans.py

Script pour :
- charger les données (phrases)
- appeler un modèle local (ex : epfl-llm/meditron-7b)
- produire un tableau avec les spans prédits

L'évaluation sera faite dans un autre script.
"""

import os
from dataclasses import dataclass, asdict
from typing import Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# 1. Config des hyperparamètres
# =========================

@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 50
    do_sample: bool = False
    repetition_penalty: float = 1.0


@dataclass
class ModelConfig:
    model_name: str = "epfl-llm/meditron-7b"  # à adapter
    device_map: str = "auto"
    dtype: str = "float16"  # "bfloat16" / "float16"
    # éventuellement : chemin local déjà téléchargé
    local_files_only: bool = False


# =========================
# 2. Chargement des données
# =========================

def load_dataset(path: str,
                 sep: str = "\t",
                 encoding: str = "utf-8") -> pd.DataFrame:
    """
    Charge un fichier de données tabulaire contenant au moins une colonne
    avec la phrase (par ex. 'Sentence_en').

    Exemple attendu (TSV):
        Report_id   Sentence_index  Sentence_en  span_ref (optionnel)

    :param path: chemin du fichier (csv/tsv)
    :param sep: séparateur, par défaut tabulation
    :param encoding: encodage
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_csv(path, sep=sep, encoding=encoding)
    return df


# =========================
# 3. Construction du prompt
# =========================

def build_prompt(sentence: str) -> str:
    """
    Reconstruit le prompt de détection de span à partir de la phrase.
    Ici je reprends ton template, en insérant seulement la phrase.
    Tu peux bien sûr le remplacer par ton PipelinePromptTemplate LangChain.
    """

    persona = (
        "You are an experimented clinician with an exhaustive knowledge "
        "of human phenotypes ontology."
    )

    instruction = (
        "Given a sentence, you must identify the spans related to possible "
        "phenotypes, either explicitly or implicitly.\n"
        "You should keep in the span all words related to the phenotype that "
        "should be informative (such as negation or adjective).\n"
        "You may reformulate the span if needed.\n"
        "If you don't detect any span or if you don't know, don't try to "
        "make up an answer, just write 'None'."
    )

    examples = """
SENTENCE: Shortly after birth, he developed tachypnea, irritability and spastic movements of the upper limbs, and he was found to have mild hypocalcemia and hypomagnesemia.
==========
Span: tachypnea, irritability, spastic movements of the upper limbs, mild hypocalcemia, hypomagnesemia

SENTENCE: MR spectroscopy showed a region of increased myoinositol in the left thalamus indicating gliosis with no lactate peak. His TSH has been persistently mildly elevated; however, he is not on thyroxine.
==========
Span: increased myoinositol in the left thalamus, gliosis, TSH has been persistently mildly elevated

SENTENCE: On examination, she has a nonexpressive face with subtle dysmorphism and mild positional deformity of the chest wall. His physical examination was significant for hypertelorism, long thin and hyperextensible fingers and hypotonia. Other examinations were within normal limits. Brain MRI showed diffuse white matter T2 hyperintensity.
==========
Span: nonexpressive face, subtle dysmorphism, mild positional deformity of the chest wall, hypertelorism, long fingers, thin fingers, hyperextensible fingers, hypotonia, diffuse white matter T2 hyperintensity

SENTENCE: He has developed its first seizures at the age of 9 month and continues to seize daily.
==========
Span: seizures, seize daily

SENTENCE: She can only regard faces and smile.
==========
Span: None

SENTENCE: She barely can feel pain, has no tears when she cries even though she has normal sweating.
==========
Span: barely can feel pain, no tears, normal sweating

SENTENCE: She has subtle dysmorphia characterized as hypotelorism and tapering of fingers.
==========
Span: subtle dysmorphia, hypotelorism, tapering of fingers

SENTENCE: Lysosomal enzymes in cultured skin fibroblasts such as beta-galactosidase or total beta-hexosaminidase were within normal limits.
==========
Span: None

SENTENCE: Skeletal survey showed 11 pairs of ribs.
==========
Span: 11 pairs of ribs

SENTENCE: It showed atrophied thalami and restricted water diffusion.
==========
Span: atrophied thalami, abnormal water regulation
"""

    start = f"SENTENCE: {sentence}\n==========\nSpan: "

    full_prompt = f"{persona}\n\n{instruction}\n\n{examples}\n{start}"
    return full_prompt


# =========================
# 4. Initialisation du modèle local
# =========================

def load_meditron_model(model_cfg: ModelConfig):
    """
    Charge le tokenizer et le modèle (type causal LM) en local.

    Adapter `model_cfg.model_name` au repo/chemin réel du modèle Meditron.
    """

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(model_cfg.dtype, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg.model_name,
        local_files_only=model_cfg.local_files_only,
        use_fast=True,
    )

    # Certains modèles type LLaMA-like n'ont pas de pad_token, on le mappe sur eos
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.model_name,
        device_map=model_cfg.device_map,
        torch_dtype=torch_dtype,
        local_files_only=model_cfg.local_files_only,
    )

    model.eval()
    return tokenizer, model


# =========================
# 5. Fonction d'appel au modèle
# =========================

def generate_span_for_sentence(
    sentence: str,
    tokenizer,
    model,
    gen_cfg: GenerationConfig,
) -> str:
    """
    Prend une phrase en entrée, construit le prompt,
    appelle le modèle et renvoie le texte après "Span:".
    """

    prompt = build_prompt(sentence)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    gen_kwargs = dict(
        max_new_tokens=gen_cfg.max_new_tokens,
        temperature=gen_cfg.temperature,
        top_p=gen_cfg.top_p,
        top_k=gen_cfg.top_k,
        do_sample=gen_cfg.do_sample,
        repetition_penalty=gen_cfg.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            **gen_kwargs,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Extraction naïve de la partie après "Span:"
    if "Span:" in full_text:
        span_text = full_text.split("Span:")[-1].strip()
    else:
        # fallback : tout le texte généré après le prompt
        generated_only = full_text[len(prompt):].strip()
        span_text = generated_only

    return span_text


# =========================
# 6. Exemple d'utilisation (sans évaluation)
# =========================

if __name__ == "__main__":
    # --- Configs ---
    model_cfg = ModelConfig(
        model_name="epfl-llm/meditron-7b",  # à modifier selon ton environnement
        device_map="auto",
        dtype="float16",
        local_files_only=False,  # True si tu as déjà tout en local sans internet
    )

    gen_cfg = GenerationConfig(
        max_new_tokens=64,
        temperature=0.0,
        top_p=1.0,
        top_k=50,
        do_sample=False,
        repetition_penalty=1.0,
    )

    # --- Chargement du modèle ---
    tokenizer, model = load_meditron_model(model_cfg)

    # --- Chargement du dataset ---
    data_path = "data/spans_dataset.tsv"  # <--- à adapter
    df = load_dataset(data_path, sep="\t")

    # On suppose que la colonne contenant la phrase est "Sentence_en"
    sentence_col = "Sentence_en"
    if sentence_col not in df.columns:
        raise ValueError(
            f"Colonne '{sentence_col}' introuvable dans le fichier. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    # --- Application du modèle sur chaque phrase ---
    preds = []
    for sent in df[sentence_col]:
        span_pred = generate_span_for_sentence(
            sentence=sent,
            tokenizer=tokenizer,
            model=model,
            gen_cfg=gen_cfg,
        )
        preds.append(span_pred)

    # On ajoute la colonne de prédiction (nommée selon le modèle)
    pred_col_name = "span_pred_meditron_7b"
    df[pred_col_name] = preds

    # Sauvegarde des résultats, à utiliser ensuite dans ton script d'évaluation
    out_path = "results/spans_meditron_7b.tsv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)

    print(f"Résultats sauvegardés dans : {out_path}")
    print(f"Hyperparamètres de génération : {asdict(gen_cfg)}")
