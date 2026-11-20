"""Namen benannter Personen nach einer Neuerkennung der Gesichter in Immich zurückordnen (auf dem Immich-Server, als root).

Grundlage ist die Sicherung `namen-gesichter.tsv` (alte Person, Name, Gesicht mit Foto und Rahmen; erzeugt vor dem
Neuaufbau, siehe README). Jedes alte benannte Gesicht wird über die Rahmenüberlappung (IoU >= 0,5, gleiches Foto) einem
neuen Gesicht zugeordnet. Je Name bekommt die neue Person mit den meisten Treffern Name, Geburtstag, Favorit, Farbe und
Versteckt-Status, sofern sie frei ist, kaum andere Namen enthält (<= 5 %) und ihre Gesichter zu mindestens 30 % alte
Gesichter dieses Namens sind; sonst wird der nächste Kandidat geprüft. Weitere neue Personen werden in sie
zusammengeführt, wenn sie mindestens 3 Treffer haben, ihre zugeordneten Gesichter fast nur (>= 90 %) zu diesem Namen
gehören und mindestens die Hälfte all ihrer Gesichter alte Gesichter dieses Namens sind. Personen, die schon anders
benannt sind, werden nie umbenannt oder zusammengeführt. Alles Übersprungene wird gemeldet.

Mit --streng (Entscheidung Besitzer 20.11.): Hauptperson nur ohne jedes fremde Gesicht (keine Abweichung), keine
Zusammenführungen – nur eindeutige Treffer bekommen ihren Namen, alles andere bleibt unbenannt (von Hand nachziehbar).

Aufruf: python3 namen-zurueck.py <namen-gesichter.tsv> [--streng]              (Probelauf, ändert nichts)
        python3 namen-zurueck.py <namen-gesichter.tsv> [--streng] --ausfuehren  (API-Schlüssel des Besitzers auf stdin)
"""
import json
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict

API = "http://127.0.0.1:2283/api"
IOU_MIN = 0.5
FREMD_MAX = 0.05      # höchstens dieser Anteil anderer Namen unter den zugeordneten Gesichtern der Hauptperson
ABDECKUNG_HAUPT = 0.3  # Mindestanteil alter Gesichter dieses Namens an allen Gesichtern der Hauptperson
REIN_MIN = 0.9         # weitere Person: Mindestanteil dieses Namens unter ihren zugeordneten Gesichtern
ABDECKUNG_DAZU = 0.5   # weitere Person: Mindestanteil alter Gesichter dieses Namens an all ihren Gesichtern
TREFFER_MIN = 3        # weitere Person: Mindesttreffer

tsv, ausfuehren, streng = sys.argv[1], "--ausfuehren" in sys.argv[2:], "--streng" in sys.argv[2:]
if streng:
    FREMD_MAX = 0.0
print("Modus:", "streng (nur eindeutige Treffer, keine Zusammenführung)" if streng else "normal")
zeilen = [z for z in open(tsv, encoding="utf-8") if z.strip() and not z.startswith("(")]
kopf = zeilen[0].rstrip("\n").split("\t")
alt = []
for z in zeilen[1:]:
    werte = z.rstrip("\n").split("\t")
    alt.append(dict(zip(kopf, werte)))   # doppeltes ownerId: das zweite (Gesicht) gewinnt, beide = Besitzer
besitzer = {z["ownerId"] for z in alt}
if len(besitzer) != 1:
    sys.exit(f"Namen gehören mehreren Benutzern {besitzer} – das Skript ordnet nur für einen Besitzer zu")
besitzer = besitzer.pop()
if len({z["personGroupId"] for z in alt}) != len({z["name"] for z in alt}):
    sys.exit("Mehrere alte Personen tragen denselben Namen – bitte von Hand klären")
person_alt = {}
for z in alt:
    person_alt.setdefault(z["name"], {k: z[k] for k in ("birthDate", "isHidden", "isFavorite", "color")})
print(f"Sicherung: {len(alt)} Gesichter, {len(person_alt)} Namen, Quellen {dict(Counter(z['sourceType'] for z in alt))}")

SQL = f"""select f.id, f."assetId", f."personGroupId", f."boundingBoxX1", f."boundingBoxY1", f."boundingBoxX2",
 f."boundingBoxY2", f."imageWidth", f."imageHeight", coalesce(p.name, '') from asset_face f
 left join person p on p."personGroupId" = f."personGroupId" and p."ownerId" = f."ownerId"
 where f."deletedAt" is null and f."ownerId" = '{besitzer}'"""
neu = defaultdict(list)     # assetId -> [(face_id, personGroupId|None, rahmen, breite, höhe)]
alle = Counter()            # neue Person -> Anzahl all ihrer Gesichter
name_neu = {}               # neue Person -> aktueller Name ('' = unbenannt)
for z in subprocess.run(["sudo", "-u", "postgres", "psql", "-d", "immich", "-AtF", "\t", "-c", SQL],
                        capture_output=True, text=True, check=True).stdout.splitlines():
    fid, a, pg, x1, y1, x2, y2, w, h, name = z.split("\t")
    neu[a].append((fid, pg or None, (int(x1), int(y1), int(x2), int(y2)), int(w), int(h)))
    if pg:
        alle[pg] += 1
        name_neu[pg] = name


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


# Paare (altes Gesicht, neues Gesicht) mit IoU >= IOU_MIN, dann eins zu eins nach absteigender Überlappung
paare = []
for k, z in enumerate(alt):
    w, h = int(z["imageWidth"]), int(z["imageHeight"])
    r = tuple(int(z[c]) for c in ("boundingBoxX1", "boundingBoxY1", "boundingBoxX2", "boundingBoxY2"))
    for fid, pg, rn, wn, hn in neu.get(z["assetId"], []):
        sx, sy = (wn / w if w else 1.0), (hn / h if h else 1.0)
        i = iou((r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy), rn)
        if i >= IOU_MIN:
            paare.append((i, k, fid, pg))
je_name = defaultdict(Counter)        # Name -> neue Person -> Treffer
je_person = defaultdict(Counter)      # neue Person -> Name -> Treffer
ohne_person = Counter()
alt_frei, neu_frei = set(range(len(alt))), set()
for i, k, fid, pg in sorted(paare, reverse=True):
    if k not in alt_frei or fid in neu_frei:
        continue
    alt_frei.discard(k)
    neu_frei.add(fid)
    name = alt[k]["name"]
    if pg is None:
        ohne_person[name] += 1
    else:
        je_name[name][pg] += 1
        je_person[pg][name] += 1
ohne_treffer = Counter(alt[k]["name"] for k in alt_frei)

konflikte, plan, vergeben = [], [], {}
for name in sorted(person_alt, key=lambda n: -sum(je_name[n].values())):
    treffer = je_name[name]
    if not treffer:
        konflikte.append(f"{name}: kein altes Gesicht wiedergefunden (ohne Treffer {ohne_treffer[name]}, "
                         f"ohne Person {ohne_person[name]})")
        continue
    haupt = None
    for pg, n in treffer.most_common():
        fremd = {k: v for k, v in je_person[pg].items() if k != name}
        if pg in vergeben:
            konflikte.append(f"{name}: Kandidat {pg} ({n} Treffer) schon an {vergeben[pg]} vergeben")
        elif name_neu.get(pg) and name_neu[pg] != name:
            konflikte.append(f"{name}: Kandidat {pg} ({n} Treffer) heißt schon „{name_neu[pg]}“")
        elif sum(fremd.values()) > FREMD_MAX * sum(je_person[pg].values()):
            konflikte.append(f"{name}: Kandidat {pg} ({n} Treffer) gemischt mit {fremd} – übersprungen")
        elif n < ABDECKUNG_HAUPT * alle[pg]:
            konflikte.append(f"{name}: Kandidat {pg} ({n} Treffer) hat {alle[pg]} Gesichter, zu wenig bekannte – übersprungen")
        else:
            haupt = pg
            break
    if haupt is None:
        continue
    vergeben[haupt] = name
    dazu, gemeldet = [], []
    for pg, n in treffer.items():
        if streng or pg in vergeben or n < TREFFER_MIN:
            continue
        rein = n / sum(je_person[pg].values())
        if (name_neu.get(pg) and name_neu[pg] != name) or rein < REIN_MIN or n < ABDECKUNG_DAZU * alle[pg]:
            gemeldet.append(f"{pg}: {n} Treffer von {alle[pg]} Gesichtern, rein {rein:.0%}, Name „{name_neu.get(pg, '')}“")
            continue
        dazu.append(pg)
        vergeben[pg] = name
    n_haupt, n_dazu = treffer[haupt], sum(treffer[pg] for pg in dazu)
    fremd_dazu = sum(v for pg in dazu for k, v in je_person[pg].items() if k != name)
    plan.append((name, haupt, dazu))
    print(f"{name:28} {sum(treffer.values()):5} wiedergefunden: Hauptperson {n_haupt}/{alle[haupt]} Gesichter "
          f"(fremd {sum(v for k, v in je_person[haupt].items() if k != name)}), + {len(dazu)} Personen "
          f"({n_dazu} Treffer, {sum(alle[pg] for pg in dazu)} Gesichter, fremd {fremd_dazu}); Rest "
          f"{sum(treffer.values()) - n_haupt - n_dazu}; nicht wiedergefunden {ohne_treffer[name]}, "
          f"ohne Person {ohne_person[name]}")
    for g in gemeldet:
        print(f"    nicht zusammengeführt {g}")
for k in konflikte:
    print("HINWEIS", k)

if not ausfuehren:
    print("\nProbelauf – nichts geändert. Mit --ausfuehren (Schlüssel auf stdin) anwenden.")
    sys.exit(0)

schluessel = sys.stdin.readline().strip()


def api(methode, pfad, daten=None):
    r = urllib.request.Request(API + pfad, method=methode, data=None if daten is None else json.dumps(daten).encode(),
                               headers={"x-api-key": schluessel, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as antwort:
        text = antwort.read()
        return json.loads(text) if text else None


if api("GET", "/users/me")["id"] != besitzer:
    sys.exit("API-Schlüssel gehört nicht dem Besitzer der Namen")
jobs = api("GET", "/jobs")
offen = {q: jobs[q]["jobCounts"]["active"] + jobs[q]["jobCounts"]["waiting"] for q in ("faceDetection", "facialRecognition")}
if any(offen.values()):
    sys.exit(f"Gesichtererkennung läuft noch: {offen}")

fehler = []
for name, haupt, dazu in plan:
    if dazu:
        antwort = api("POST", "/people/merge", {"ids": [haupt, *dazu]})
        eintraege = antwort if isinstance(antwort, list) else (antwort or {}).get("results", [])
        schlecht = [e for e in eintraege if isinstance(e, dict) and not e.get("success")]
        fehler += [f"{name}: merge {e}" for e in schlecht]
        print(f"merge {name}: {len(dazu)} Personen, {len(schlecht)} Fehler")
    a = person_alt[name]
    daten = {"name": name, "isHidden": a["isHidden"] == "t", "isFavorite": a["isFavorite"] == "t"}
    if a["birthDate"]:
        daten["birthDate"] = a["birthDate"]
    if a["color"]:
        daten["color"] = a["color"]
    antwort = api("PUT", f"/people/{haupt}", daten)
    if not antwort or antwort.get("name") != name:
        fehler.append(f"{name}: Umbenennen von {haupt} – Antwort {str(antwort)[:200]}")
    print(f"name  {name}: {haupt}")
for f in fehler:
    print("FEHLER", f)
sys.exit(1 if fehler else 0)
