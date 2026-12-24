"""
API REST pour la generation des gardes/astreintes - Planning Cardiomaine
Point d'entree principal, a deployer (Render, Railway, Fly.io...)
"""
import hmac
import os
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from pdf_upload import MAX_PDF_BYTES, PdfUploadResponse, handle_pdf_upload
from solver import GenerateWeekRequest, GenerateWeekResponse, generate_week
from voice_command import VoiceCommandRequest, VoiceCommandResponse, handle_voice_command

app = FastAPI(
    title="API Generation Gardes - Cardiomaine",
    description="Genere les astreintes/gardes hebdomadaires en respectant l'equite et les contraintes",
    version="1.2.0",
)

# L'appli appelle toujours l'API depuis son serveur : aucun navigateur n'a a le faire.
# CORS reste donc ferme sauf si ALLOWED_ORIGIN (une ou plusieurs origines, separees par « , ») est defini.
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGIN", "").split(",") if o.strip()]
if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["POST", "GET"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

API_KEY = os.environ.get("GUARD_API_KEY", "")
# Render definit RENDER=true : en ligne, une cle absente FERME l'API au lieu de l'ouvrir a tous.
IS_HOSTED = bool(os.environ.get("RENDER"))
if API_KEY:
    print("[INFO] GUARD_API_KEY definie : authentification par cle API active.", flush=True)
elif IS_HOSTED:
    print("[ERROR] GUARD_API_KEY n'est pas definie : toutes les requetes seront refusees.", flush=True)
else:
    print("[WARN] GUARD_API_KEY n'est pas definie : API sans authentification (developpement local).", flush=True)

# Un seul calcul a la fois : le serveur n'a qu'une fraction de processeur, deux recherches
# simultanees se ralentissent jusqu'a manquer toutes les deux de temps.
_solver_lock = threading.Lock()
SOLVER_QUEUE_TIMEOUT = 60.0


def _check_api_key(x_api_key: Optional[str]):
    if not API_KEY:
        if IS_HOSTED:
            raise HTTPException(status_code=503, detail="API non configuree (GUARD_API_KEY manquante)")
        return
    if not hmac.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Cle API invalide ou manquante")


@contextmanager
def _solver_slot():
    if not _solver_lock.acquire(timeout=SOLVER_QUEUE_TIMEOUT):
        raise HTTPException(status_code=503, detail="Le solveur est deja occupe. Reessayez dans une minute.")
    try:
        yield
    finally:
        _solver_lock.release()


def _internal_error(where: str) -> HTTPException:
    """Detail complet dans les journaux Render, simple reference pour l'appelant."""
    ref = uuid.uuid4().hex[:8]
    print(f"[ERROR] {where} ref={ref}\n{traceback.format_exc()}", flush=True)
    return HTTPException(status_code=500, detail=f"Erreur interne du solveur (reference {ref}).")


@app.api_route("/", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok", "service": "guard-generation-api"}


@app.post("/generate-week", response_model=GenerateWeekResponse)
def generate_week_endpoint(
    req: GenerateWeekRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    _check_api_key(x_api_key)
    with _solver_slot():
        started = time.monotonic()
        try:
            res = generate_week(req)
        except HTTPException:
            raise
        except Exception:
            raise _internal_error(f"generate-week {req.week_start_date}")
    print(
        f"[solve] semaine={req.week_start_date} statut={res.solve_status} "
        f"recherche={res.solve_seconds}s total={time.monotonic() - started:.1f}s "
        f"relache={','.join(res.relaxed) or '-'} affectations={len(res.assignments)}",
        flush=True,
    )
    return res


@app.post("/voice-command", response_model=VoiceCommandResponse)
def voice_command_endpoint(
    req: VoiceCommandRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """
    Recoit un texte (transcrit cote navigateur via Web Speech API) et l'interprete via Claude.
    `interpret_only` : renvoie seulement les consignes comprises, sans recalculer la semaine.
    """
    _check_api_key(x_api_key)
    try:
        if req.interpret_only:
            return handle_voice_command(req)
        with _solver_slot():
            return handle_voice_command(req)
    except HTTPException:
        raise
    except Exception:
        raise _internal_error("voice-command")


@app.post("/upload-planning-pdf", response_model=PdfUploadResponse)
def upload_planning_pdf_endpoint(
    file: UploadFile = File(...),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    """
    Recoit un PDF scanne du planning, l'analyse via Claude Vision, et renvoie :
    - l'extraction brute complete (toutes les lignes, pour controle humain)
    - le sous-ensemble mappe vers existing_schedule (pret a etre injecte dans /generate-week)
    - les avertissements sur les cellules illisibles/ambigues

    Fonction synchrone (executee dans un fil separe) : l'analyse dure 1 a 3 minutes et
    bloquait sinon toutes les autres requetes, controle de sante compris.
    """
    _check_api_key(x_api_key)
    file_bytes = file.file.read(MAX_PDF_BYTES + 1)
    if len(file_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF trop volumineux (12 Mo maximum).")
    # Contenu reel plutot que type annonce (certains navigateurs envoient application/octet-stream)
    if b"%PDF-" not in file_bytes[:1024]:
        raise HTTPException(status_code=422, detail="Le fichier doit etre un PDF.")
    try:
        return handle_pdf_upload(file_bytes)
    except HTTPException:
        raise
    except Exception:
        raise _internal_error("upload-planning-pdf")
