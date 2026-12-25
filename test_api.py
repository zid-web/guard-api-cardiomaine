"""Sécurité et robustesse de l'API, replis et explication du solveur, consignes vocales."""
import json
import os

os.environ.setdefault("ANTHROPIC_API_KEY", "test")

import pytest
from fastapi.testclient import TestClient

import main
import pdf_upload
import solver
import voice_command
from solver import GenerateWeekRequest, Medecin, Vacation, generate_week

client = TestClient(main.app, raise_server_exceptions=False)
KEY = "cle-de-test"
MEDS = [{"id": i, "statut": "permanent"} for i in "ABGZHSUPKRTV"] + \
       [{"id": i, "statut": "astreinte_coro"} for i in "MOW"] + \
       [{"id": "FV", "statut": "fv"}, {"id": "D", "statut": "d"}, {"id": "DAAS", "statut": "daas"}, {"id": "CH", "statut": "ch"}]


def _body(**kw):
    return {"week_start_date": "2026-10-26", "week_type": 2, "medecins": MEDS, **kw}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", KEY)


def test_cle_obligatoire(monkeypatch):
    for headers in ({}, {"X-API-Key": "faux"}, {"X-API-Key": "é".encode()}):
        assert client.post("/generate-week", json=_body(), headers=headers).status_code == 401
    assert client.post(f"/generate-week?x_api_key={KEY}", json=_body()).status_code == 401
    # Hébergée sans clé configurée : fermée, pas ouverte à tous
    monkeypatch.setattr(main, "API_KEY", "")
    monkeypatch.setattr(main, "IS_HOSTED", True)
    assert client.post("/generate-week", json=_body()).status_code == 503


def test_erreur_interne_non_divulguee(monkeypatch):
    def boom(_req):
        raise RuntimeError("secret interne")
    monkeypatch.setattr(main, "generate_week", boom)
    r = client.post("/generate-week", json=_body(), headers={"X-API-Key": KEY})
    assert r.status_code == 500 and "secret" not in r.text and "reference" in r.text
    assert not main._solver_lock.locked()


def _pdf(pages=1):
    doc = pdf_upload.fitz.open()
    for _ in range(pages):
        doc.new_page()
    return doc.tobytes()


def test_import_pdf(monkeypatch):
    payload = {"rows": [{"row_label": "Garde Nuit", "matched_row_key": "Garde Nuit", "cells": [
        {"day_name": "LUNDI", "doctors": ["A"], "raw_text": "A", "confidence": "high"}]}]}

    class Msg:
        content = [type("T", (), {"text": json.dumps(payload)})()]
        stop_reason = "end_turn"
    monkeypatch.setattr(pdf_upload, "_call_claude_vision", lambda *a, **k: Msg())
    post = lambda data: client.post("/upload-planning-pdf", files={"file": ("p.pdf", data, "application/octet-stream")},
                                    headers={"X-API-Key": KEY})
    r = post(_pdf())
    assert r.status_code == 200, r.text
    assert r.json()["mapped_existing_schedule"] == {"Garde Nuit||LUNDI": ["A"]}
    assert "3 pages" in post(_pdf(3)).json()["warnings"][0]
    assert post(b"pas un pdf").status_code == 422
    monkeypatch.setattr(main, "MAX_PDF_BYTES", 10)
    assert post(_pdf()).status_code == 413


def test_vocal_interprete_toutes_les_consignes(monkeypatch):
    cmds = {"commands": [
        {"command_type": "removal", "date": "2026-10-27", "slot": "nuit", "activity": "GARDE", "doctor_out": "S", "doctor_in": None, "confidence": "high"},
        {"command_type": "assignment", "date": "2026-10-28", "slot": "nuit", "activity": "GARDE", "doctor_in": "A", "confidence": "high"}]}

    class Fake:
        class messages:
            @staticmethod
            def create(**_k):
                return type("M", (), {"content": [type("T", (), {"text": json.dumps(cmds)})()]})()
    monkeypatch.setattr(voice_command, "client", Fake)
    monkeypatch.setattr(voice_command, "generate_week", lambda _r: pytest.fail("solveur relancé"))
    body = {"text": "retire S mardi et mets A mercredi", "reference_date": "2026-10-26", "known_doctors": ["A", "S"], "interpret_only": True}
    r = client.post("/voice-command", json=body, headers={"X-API-Key": KEY})
    assert r.status_code == 200, r.text
    assert [c["command_type"] for c in r.json()["parsed_commands"]] == ["removal", "assignment"]
    assert r.json()["message"].startswith("Compris")
    cmds["commands"][1]["date"] = "2026-02-31"
    assert client.post("/voice-command", json=body, headers={"X-API-Key": KEY}).status_code == 422
    assert client.post("/voice-command", json={**body, "text": "a" * 5000}, headers={"X-API-Key": KEY}).status_code == 422


def test_saisie_contraire_a_une_regle_fixe_ne_bloque_plus_la_semaine():
    for existing in ({"Apm - Coro||MERCREDI": []}, {"Matin - Coro||VENDREDI": []}):
        r = generate_week(GenerateWeekRequest(**_body(existing_schedule=existing)))
        assert r.solve_status in ("OPTIMAL", "FEASIBLE"), r.warnings
        key = next(iter(existing))
        day, slot = key.split("||")[1], "matin" if key.startswith("Matin") else "am"
        assert not any(a.activity == "CORO" and a.day_name == day and a.slot == slot for a in r.assignments)
    r = generate_week(GenerateWeekRequest(**_body(existing_schedule={"Garde Nuit||MARDI": ["Z"]})))
    assert [a.doctor for a in r.assignments if a.activity == "GARDE" and a.slot == "nuit" and a.day_name == "MARDI"] == ["Z"]


def _fake_solver(monkeypatch, status_of):
    calls = []

    def fake(req, time_limit, first_solution_only=False):
        calls.append(req)
        status = status_of(req)
        w = {"INFEASIBLE": [solver.NO_SOLUTION_WARNING], "UNKNOWN": [solver.TIMEOUT_WARNING]}.get(status, [])
        return solver.GenerateWeekResponse(week_start_date=req.week_start_date, assignments=[], warnings=w, solve_status=status)
    monkeypatch.setattr(solver, "_solve_week", fake)
    return calls


def test_replis_et_explication(monkeypatch):
    req = GenerateWeekRequest(**_body(
        app_rules={"version": 1}, historical_patterns={"x": {}},
        vacations=[{"doctor_id": "O", "start_date": "2026-10-26", "end_date": "2026-10-30"},
                   {"doctor_id": "W", "start_date": "2026-10-28", "end_date": "2026-10-28"},
                   {"doctor_id": "A", "start_date": "2026-12-01", "end_date": "2026-12-02"}]))
    # Cause unique : le congé de W
    calls = _fake_solver(monkeypatch, lambda r: "INFEASIBLE" if any(v.doctor_id == "W" for v in r.vacations) else "OPTIMAL")
    r = generate_week(req)
    assert any("Aucune solution trouvée" in w for w in r.warnings)
    assert [w for w in r.warnings if "Blocage" in w] == ["Blocage possible : sans le congé de W, une solution existe."]
    assert len(calls) == 5  # 1 essai, 2 replis, congés O et W (A est hors semaine)
    # Consignes de l'appli en cause : régénéré sans elles
    _fake_solver(monkeypatch, lambda r: "INFEASIBLE" if r.app_rules else "OPTIMAL")
    r = generate_week(req)
    assert r.solve_status == "OPTIMAL" and r.relaxed == ["app_rules"]


def test_manque_de_temps_n_est_pas_une_impossibilite(monkeypatch):
    _fake_solver(monkeypatch, lambda r: "UNKNOWN")
    r = generate_week(GenerateWeekRequest(**_body(app_rules={"version": 1})))
    assert r.solve_status == "UNKNOWN"
    assert not any("Aucune solution" in w or "Blocage" in w for w in r.warnings)
    assert any("manqué de temps" in w for w in r.warnings)


def test_vocal_activite_jamais_supposee():
    """24/12/2026 : « retire S de LFB » était compris « garde de nuit »."""
    assert '"LFB"' in voice_command.SYSTEM_PROMPT and "N'INVENTE JAMAIS l'activité" in voice_command.SYSTEM_PROMPT
    cmd = voice_command._parse_command_items(
        {"command_type": "removal", "date": "2027-02-18", "slot": None, "activity": None, "doctor_out": "S"}, ["S"])[0]
    assert (cmd.activity, cmd.confidence, cmd.doctor_out) == ("", "low", "S")
    for slot, activity, row in [("matin", "LFB", "Hors site - LFB"), ("am", "CS PSS", "Apm - Cs PSS"),
                                ("matin", "VISITE", "Matin - Visite"), ("nuit", "GARDE", "Garde Nuit")]:
        assert voice_command.resolve_row_key(slot, activity) == row
    assert voice_command.resolve_row_key("matin", "") is None


def test_case_hors_site_videe_reste_vide():
    """LFB / PSSL vidées par l'admin : non remplies, et le médecin redevient disponible."""
    cleared = [{"row": "Hors site - LFB", "day": "JEUDI"}, {"row": "Hors site - PSSL", "day": "JEUDI"}]
    kw = dict(week_start_date="2027-02-15", lfb_doctor="S", pssl_doctor="B")
    sites = lambda r: sorted((a.activity, a.doctor) for a in r.assignments if a.activity in ("LFB", "PSSL"))
    assert sites(generate_week(GenerateWeekRequest(**_body(**kw)))) == [("LFB", "S"), ("PSSL", "B")]
    for rules in ({"cleared_cells": cleared}, {"closed_slots": cleared}):
        r = generate_week(GenerateWeekRequest(**_body(**kw, app_rules=rules)))
        assert r.solve_status == "OPTIMAL" and not r.relaxed and sites(r) == []
    # Seul le médecin retiré est écarté : un autre du groupe est proposé
    removed = [{"row": "Hors site - LFB", "day": "JEUDI", "doctors": ["S"]}, {"row": "Hors site - PSSL", "day": "JEUDI", "doctors": ["B"]}]
    r = generate_week(GenerateWeekRequest(**_body(**kw, app_rules={"removed_doctors": removed})))
    got = dict(sites(r))
    assert r.solve_status == "OPTIMAL" and got["LFB"] in ("H", "G") and got["PSSL"] == "Z"


def test_a_jamais_stress_et_congres_absent():
    """A jamais proposé au Stress ; un médecin en congrès n'est affecté à aucune tâche."""
    hist = {r: {d: {"doctors": ["A"], "frequency": {"A": 9}, "total_weeks": 9} for d in ("LUNDI", "MARDI", "JEUDI")}
            for r in ("Matin - Stress", "Apm - Stress")}
    congres = [{"doctor_id": "H", "start_date": "2027-02-15", "end_date": "2027-02-21", "type": "congrès"}]
    r = generate_week(GenerateWeekRequest(**_body(week_start_date="2027-02-15", historical_patterns=hist, congres=congres)))
    assert r.solve_status in ("OPTIMAL", "FEASIBLE")
    assert not [a for a in r.assignments if a.doctor == "A" and "Stress" in a.activity]
    # (la ½ journée libre habituelle reste listée, ce n'est pas une tâche)
    assert {a.activity for a in r.assignments if a.doctor == "H"} <= {"CONGRES", "DEMI_JOURNEE_LIBRE"}
