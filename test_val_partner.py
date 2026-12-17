"""Val peut faire binôme avec tous les médecins : plus de Z systématique."""
from solver import GenerateWeekRequest, generate_week

VAL_CELLS = [("Apm - EE1", "LUNDI"), ("Apm - EE1", "MARDI"), ("Matin - Stress", "MERCREDI"),
             ("Apm - EE1", "JEUDI"), ("Apm - EE1", "VENDREDI")]


def _req():
    meds = [{"id": i, "statut": "permanent"} for i in "ABGZHSUPKRT"] + \
           [{"id": i, "statut": "astreinte_coro"} for i in "MOW"] + \
           [{"id": "D", "statut": "d"}, {"id": "V", "statut": "permanent"}, {"id": "CH", "statut": "ch"}]
    existing = {f"{r}||{d}": ["Val"] for r, d in VAL_CELLS}
    hist = {}
    for r, d in VAL_CELLS:
        hist.setdefault(r, {})[d] = {"eligible_doctors": ["Z", "B", "H"], "frequency": {"Z": 40, "B": 1, "H": 1}}
    return GenerateWeekRequest(week_start_date="2027-01-25", week_type=2, medecins=meds,
                               existing_schedule=existing, historical_patterns=hist)


def test_val_partenaires_varies():
    r = generate_week(_req())
    partners = {}
    for a in r.assignments:
        for row, day in VAL_CELLS:
            slot = "matin" if row.startswith("Matin") else "am"
            if a.day_name == day and a.activity == row.split(" - ")[1] and a.slot == slot:
                partners[(row, day)] = a.doctor
    assert len(partners) >= 4, partners
    docs = list(partners.values())
    assert docs.count("Z") <= 1, partners
    assert len(set(docs)) >= len(docs) - 1, partners
    assert not set(docs) & {"Val", "Véro", "Laura", "CH", "FV", "I"}, partners


def test_vero_laura_partenaires_varies():
    req = _req()
    cells = [("Matin - Stress", "LUNDI"), ("Matin - Stress", "MARDI"), ("Matin - Stress", "JEUDI"), ("Matin - Stress", "VENDREDI")]
    req.existing_schedule = {f"{r}||{d}": ["Véro"] for r, d in cells[:3]}
    req.existing_schedule["Matin - Stress||VENDREDI"] = ["Laura"]
    req.historical_patterns = {"Matin - Stress": {d: {"eligible_doctors": ["Z"], "frequency": {"Z": 40}} for _, d in cells}}
    r = generate_week(req)
    partners = {}
    for a in r.assignments:
        for row, day in cells:
            if a.day_name == day and a.activity == "Stress" and a.slot == "matin":
                partners[day] = a.doctor
    vero = [partners.get(d) for _, d in cells[:3] if partners.get(d)]
    assert len(vero) >= 2, partners
    assert vero.count("Z") <= 1, partners
    assert len(set(vero)) == len(vero), partners
    # Hors pool Stress historique (Z,B,D,H,G,S,K) : possible désormais
    assert "VENDREDI" in partners, partners
