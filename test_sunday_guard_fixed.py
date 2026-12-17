"""Garde de nuit du dimanche précédent + créneau fixe du lundi (P, Cs PM lundi apm) : la
semaine reste faisable, le repos du lundi prime (S5 2027 : « Aucune solution trouvée »)."""
from solver import GenerateWeekRequest, generate_week

MEDS = [{"id": i, "statut": "permanent"} for i in ["A", "B", "G", "H", "K", "P", "R", "S", "T", "U", "V", "Z"]] + \
       [{"id": i, "statut": "astreinte_coro"} for i in "MOW"] + \
       [{"id": "CH", "statut": "ch"}, {"id": "D", "statut": "d"}, {"id": "FV", "statut": "fv"}, {"id": "DAAS", "statut": "daas"}]


def test_p_garde_dimanche_cs_pm_lundi():
    r = generate_week(GenerateWeekRequest(week_start_date="2027-02-01", week_type=1, astreinte_week_type=2,
                                          medecins=MEDS, previous_sunday_guard_doctor="P", last_nct_doctor="W"))
    assert not any("Aucune solution" in w for w in r.warnings), r.warnings
    lundi_apm_p = [a for a in r.assignments if a.doctor == "P" and a.day_name == "LUNDI" and a.slot == "am" and a.activity != "DEMI_JOURNEE_LIBRE"]
    assert not lundi_apm_p, lundi_apm_p
    assert any("de garde dimanche dernier" in w for w in r.warnings)


if __name__ == "__main__":
    test_p_garde_dimanche_cs_pm_lundi()
    print("ok")
