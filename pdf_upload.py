"""
Extraction du planning à partir d'un PDF scanné (photo/scan d'un tableau papier).

Le PDF uploadé n'a pas de texte numérique exploitable (c'est une image scannée),
donc une extraction classique par tableau (pdfplumber) ou OCR brut (tesseract)
est trop fragile face à un tableau manuscrit, avec ratures et annotations.

Approche retenue : convertir la page PDF en image, puis utiliser Claude (vision)
pour lire et structurer le contenu du tableau en JSON, en distinguant :
- les lignes reconnues comme correspondant aux catégories gérées par le solveur
  (astreintes ATL, gardes, coro, NCT) -> directement exploitables comme
  `existing_schedule` pour forcer/préserver ces créneaux,
- les autres lignes (consultations, échographies, congés, etc.) -> non gérées
  par le solveur actuellement, renvoyées telles quelles pour affichage/contrôle.

Important : la lecture d'un scan manuscrit n'est jamais fiable à 100%.
Chaque cellule ambiguë doit être signalée pour vérification humaine avant
d'être injectée dans le solveur.
"""

import base64
import json
import os
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
from fastapi import HTTPException
from pydantic import BaseModel, ValidationError
import anthropic

from llm_json import parse_llm_json
from solver import map_row_key_to_slot_activity

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
client = anthropic.Anthropic(timeout=180.0, max_retries=1)

MAX_PDF_BYTES = 12 * 1024 * 1024
# Une page aux dimensions démesurées remplirait la mémoire (512 Mo sur Render) une fois convertie.
MAX_IMAGE_SIDE_PX = 3000

# Les tableaux complets (toutes les lignes + cellules) dépassent souvent 4k tokens.
# Une troncature mid-JSON provoquait : "Expecting value: line N column M".
PDF_EXTRACTION_MAX_TOKENS = 16000

# Lignes que le solveur sait gérer (doivent correspondre exactement aux clés
# utilisées dans solver.map_row_key_to_slot_activity)
KNOWN_ROW_KEYS = [
    "Astreintes ATL Matin",
    "Astreintes ATL Midi",
    "Astreintes ATL Nuit",
    "Garde Matin",
    "Garde Midi",
    "Garde Nuit",
    "Matin - Coro",
    "Apm - Coro",
    "Hors site - NCT",
]

DAY_NAMES_FR = ["LUNDI", "MARDI", "MERCREDI", "JEUDI", "VENDREDI", "SAMEDI", "DIMANCHE"]


# ============================================================
# Modèles
# ============================================================

class ExtractedCell(BaseModel):
    day_name: str                  # "LUNDI".."DIMANCHE"
    doctors: List[str]             # codes extraits, ex: ["P", "M"] pour une cellule "P/M"
    raw_text: str                  # texte brut tel que lu sur le scan
    confidence: str                # "high" | "low"


class ExtractedRow(BaseModel):
    row_label: str                 # libellé de ligne tel que lu ("astreintes ATL Nuit", "ECHO1/2", ...)
    matched_row_key: Optional[str] = None   # clé connue du solveur si reconnue, sinon None
    cells: List[ExtractedCell]


class PdfExtractionResult(BaseModel):
    week_label: Optional[str] = None       # ex: "SEMAINE 29"
    dates_by_day: Dict[str, str] = {}      # {"LUNDI": "2026-07-13", ...} si lisibles
    rows: List[ExtractedRow]
    warnings: List[str] = []


class PdfUploadResponse(BaseModel):
    raw_extraction: PdfExtractionResult
    mapped_existing_schedule: Dict[str, List[str]]  # clé sérialisée "row_key||day_name" -> [doctors]
    warnings: List[str]


# ============================================================
# Étape 1 : PDF -> image
# ============================================================

def pdf_to_image_base64(file_bytes: bytes, dpi: int = 200) -> Tuple[str, int]:
    """Première page en PNG (base64) et nombre total de pages."""
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            page = doc[0]
            longest = max(page.rect.width, page.rect.height, 1)
            zoom = min(dpi / 72, MAX_IMAGE_SIDE_PX / longest)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            return base64.b64encode(pix.tobytes("png")).decode("utf-8"), doc.page_count
    except Exception as e:
        print(f"[pdf] lecture en échec: {type(e).__name__}: {e}", flush=True)
        raise HTTPException(status_code=422, detail="PDF illisible, protégé ou vide.")


# ============================================================
# Étape 2 : image -> extraction structurée via Claude Vision
# ============================================================

EXTRACTION_SYSTEM_PROMPT = f"""Tu lis un planning médical hebdomadaire scanné (tableau papier photographié).
Le tableau a des colonnes = jours de la semaine (LUNDI à DIMANCHE, avec leurs dates)
et des lignes = catégories d'activité (astreintes, gardes, consultations, échographies, congés, etc.).

Certaines lignes correspondent exactement à ces catégories connues (utilise ces libellés EXACTS
dans "matched_row_key" quand tu les reconnais, sinon laisse "matched_row_key": null) :
{json.dumps(KNOWN_ROW_KEYS, ensure_ascii=False)}

Réponds UNIQUEMENT avec un JSON valide, sans texte avant/après, sans balises markdown, au format :
{{
  "week_label": "SEMAINE XX ou null",
  "dates_by_day": {{"LUNDI": "YYYY-MM-DD", "MARDI": "YYYY-MM-DD", ...}},
  "rows": [
    {{
      "row_label": "libellé de ligne tel que lu sur le scan",
      "matched_row_key": "une des clés connues ci-dessus, ou null",
      "cells": [
        {{"day_name": "LUNDI", "doctors": ["W"], "raw_text": "W", "confidence": "high"}},
        {{"day_name": "MARDI", "doctors": ["P", "M"], "raw_text": "P/M", "confidence": "high"}}
      ]
    }}
  ],
  "warnings": ["liste de toute cellule illisible, rature, ou ambiguïté rencontrée, avec sa position (ligne, jour)"]
}}

Règles importantes :
- Une cellule peut contenir plusieurs médecins séparés par "/" ou entre parenthèses (ex: "N/P" -> ["N","P"], "N(z)" -> ["N","Z"]).
  Extrais chaque code médecin individuellement dans la liste "doctors".
- Si une cellule est vide, illisible, raturée, ou ambiguë, mets "confidence": "low" et
  ajoute une entrée dans "warnings" décrivant précisément le problème (ligne + jour concernés).
- N'invente jamais un code médecin que tu ne peux pas lire clairement : dans ce cas
  mets "doctors": [] et "confidence": "low", en expliquant pourquoi dans "warnings".
- Ne saute aucune ligne du tableau, même celles qui ne correspondent à aucune catégorie connue :
  inclus-les avec "matched_row_key": null.
- Les dates sont au format JJ/MM ou JJ/MM/AA sur le scan : déduis l'année complète à partir
  du contexte (numéro de semaine, dates visibles) et renvoie un format YYYY-MM-DD.
"""


def _call_claude_vision(image_b64: str, user_text: str, max_tokens: int = PDF_EXTRACTION_MAX_TOKENS):
    return client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=EXTRACTION_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": user_text,
                    },
                ],
            }
        ],
    )


def _repair_json_via_claude(broken_text: str) -> dict:
    """Dernier recours : demander à Claude de renvoyer UNIQUEMENT un JSON valide."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=PDF_EXTRACTION_MAX_TOKENS,
        system=(
            "Tu répares du JSON malformé. Réponds UNIQUEMENT avec un objet JSON valide, "
            "sans markdown, sans commentaire. Conserve autant que possible le contenu "
            "et la structure d'origine (week_label, dates_by_day, rows, warnings)."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    "Corrige ce JSON pour qu'il soit parseable. "
                    "Si le texte est tronqué, ferme proprement les structures ouvertes "
                    "et omets uniquement les cellules incomplètes en fin de réponse.\n\n"
                    f"{broken_text}"
                ),
            }
        ],
    )
    return parse_llm_json(response.content[0].text)


def extract_planning_from_pdf(file_bytes: bytes) -> PdfExtractionResult:
    image_b64, page_count = pdf_to_image_base64(file_bytes)
    raw_text = ""

    try:
        response = _call_claude_vision(
            image_b64,
            "Extrait ce planning selon le format JSON demandé. "
            "Réponds UNIQUEMENT avec le JSON complet, sans markdown.",
        )
        raw_text = (response.content[0].text or "").strip()
        stop_reason = getattr(response, "stop_reason", None)

        try:
            data = parse_llm_json(raw_text)
        except json.JSONDecodeError:
            # Si tronqué par max_tokens, retenter une fois avec consigne plus courte
            if stop_reason == "max_tokens":
                response = _call_claude_vision(
                    image_b64,
                    "Le JSON précédent a été tronqué. Réextrais le planning en JSON COMPLET "
                    "mais plus compact (raw_text courts, warnings condensés). "
                    "Réponds UNIQUEMENT avec le JSON.",
                )
                raw_text = (response.content[0].text or "").strip()
                try:
                    data = parse_llm_json(raw_text)
                except json.JSONDecodeError:
                    data = _repair_json_via_claude(raw_text)
            else:
                data = _repair_json_via_claude(raw_text)

        result = PdfExtractionResult(**data)
        if page_count > 1:
            result.warnings.insert(
                0, f"PDF de {page_count} pages : seule la première a été lue. Importez les autres séparément."
            )
        return result
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=422,
            detail=f"Réponse d'extraction invalide (JSON malformé) : {str(e)}"
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=422,
            detail=f"Réponse d'extraction invalide (schéma) : {str(e)}"
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"[pdf] extraction en échec: {type(e).__name__}: {e}", flush=True)
        raise HTTPException(
            status_code=502,
            detail="Le service de lecture du PDF est indisponible. Réessayez dans un instant."
        )


# ============================================================
# Étape 3 : filtrer/mapper vers existing_schedule (format solveur)
# ============================================================

def build_existing_schedule(extraction: PdfExtractionResult) -> Tuple[Dict[str, List[str]], List[str]]:
    """
    Ne conserve que les lignes reconnues (matched_row_key non nul) et les cellules
    de confiance "high", pour construire le existing_schedule injectable au solveur.
    Les clés sont sérialisées "row_key||day_name" (les tuples ne passent pas en JSON HTTP).
    """
    mapped: Dict[str, List[str]] = {}
    warnings: List[str] = list(extraction.warnings)

    for row in extraction.rows:
        if row.matched_row_key is None:
            continue
        if row.matched_row_key not in KNOWN_ROW_KEYS:
            warnings.append(
                f"Ligne '{row.row_label}' : matched_row_key '{row.matched_row_key}' "
                f"non reconnu, ignorée."
            )
            continue

        for cell in row.cells:
            if cell.day_name not in DAY_NAMES_FR:
                continue
            if cell.confidence == "low":
                warnings.append(
                    f"{row.matched_row_key} / {cell.day_name} : lecture incertaine "
                    f"('{cell.raw_text}') - à vérifier avant application."
                )
                continue
            if not cell.doctors:
                continue
            key = f"{row.matched_row_key}||{cell.day_name}"
            mapped[key] = cell.doctors

    return mapped, warnings


def handle_pdf_upload(file_bytes: bytes) -> PdfUploadResponse:
    extraction = extract_planning_from_pdf(file_bytes)
    mapped_schedule, warnings = build_existing_schedule(extraction)
    return PdfUploadResponse(
        raw_extraction=extraction,
        mapped_existing_schedule=mapped_schedule,
        warnings=warnings,
    )
