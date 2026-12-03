from striker_lab.years import guess_year


def g(*a):
    return guess_year(*a)


def test_title_year_and_season():
    assert g("Cristiano Ronaldo 2008 Best Goals")["label"] == "2008"
    assert g("Haaland goals 2023/24 season")["label"] == "2023/24"
    assert g("Henry 1999-00 goals")["label"] == "1999/00"
    assert g("Henry goals")["source"] == "unknown"


def test_ignores_non_years_and_uses_fallbacks():
    assert g("Goal in 1080p 4K")["source"] == "unknown"
    assert g("Best goals", "Recorded in 2012 at the final")["source"] == "description"
    r = g("Best goals", None, "20190304")
    assert r["label"] == "2019 (uploaded)" and r["source"] == "uploaded"
    assert g("Messi 2011 and 2012 goals")["label"] == "2011, 2012"
