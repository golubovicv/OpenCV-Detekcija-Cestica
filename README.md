# Detekcija feromagnetnih čestica

Program obrađuje šest originalnih mikroskopskih slika. Za svaku sliku pravi CSV sa po jednim redom za svaku detektovanu česticu. Ulaz za detekciju je isključivo folder sa slikama.

## Pokretanje na Windowsu

Raspakovati ZIP, otvoriti PowerShell u folderu u kojem je main.py i pokrenuti sljedeće komande. Testirano sa Python 3.12. Za prvu instalaciju biblioteka potreban je internet.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --images images --out predictions --viz visualizations
```

## Linux i macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --images images --out predictions --viz visualizations
```

Bez opcije --viz program pravi samo CSV fajlove. Ponovno pokretanje zamjenjuje istoimene izlaze. Za provjeru u posebnom folderu navesti --out provjera. U images treba staviti samo originalne snimke u punoj rezoluciji. Slike sa već nacrtanim okvirima nijesu ulaz.

## Provjera

Za nezavisnu provjeru kopirati folder gt iz izvorne arhive opencv_domaci.zip pored main.py. Referentne anotacije nijesu dio ovog paketa. Priložena skripta grade.py je originalna. Na Windowsu se pokreće ovako

```powershell
.\.venv\Scripts\python.exe grade.py gt predictions --json ocjena.json
```

Na Linuxu i macOS-u koristiti `.venv/bin/python grade.py gt predictions --json ocjena.json`.

| Slika | Detekcije | Referentne čestice | F1 |
|---|---:|---:|---:|
| V1 | 720 | 737 | 0,8297 |
| V2 | 934 | 913 | 0,8226 |
| V3 | 466 | 463 | 0,6322 |
| V4 | 794 | 858 | 0,7224 |
| V5 | 416 | 399 | 0,5367 |
| V6 | 566 | 558 | 0,8287 |

**Prosjek je 0,7287.** Izvještaj po pragovima nalazi se u ocjena.json. Parametri su odabrani poređenjem rezultata na ovih šest slika. Rezultat na novim snimcima nije mjeren.

## Postupak

1. Funkcija izdvoji_cestice filtrira crveni kanal Gausovim filtrom i izračunava Otsu prag zasebno za svaku sliku. Za mjerenje površina popunjava tamne komponente manje od 35 piksela. Za razdvajanje pravi pomoćnu masku u kojoj popunjava rupe manje od 75 piksela, odnosno 200 kad je kontrast slab. Kontrast je razlika srednjih vrijednosti filtriranog crvenog kanala objekata i pozadine. Ispod 130 smatra se slabim.
2. Transformacija rastojanja daje udaljenost do najbliže pozadine. Za izbor markera, lokalni sjaj u odnosu na prosjek čestica mijenja visinu mape rastojanja za najviše 10% kod rjeđih snimaka ili 15% kod gustih. Snimak se smatra gustim ako pomoćna maska pokriva više od 35% slike. Prvi watershed počinje iz lokalnih maksimuma zaglađene mape rastojanja. Analizom prelaza između susjednih oblasti odbacuju se plitki vrhovi. Potreban pad za vrh visine h iznosi min(26, 1 + k·h), gdje je k = 0,40 za visine ispod 16 (12 na gustim snimcima) i 0,30 za ostale.
3. Drugi watershed koristi zadržane markere. U reljef se uz rastojanje uključuje i zaglađeni crveni kanal sa koeficijentom 0,08 (0,17 za slab kontrast), kako bi se granice usmjerile prema tamnim pukotinama.
4. Funkcija spoji provjerava susjedne oblasti sa najmanje 500 piksela po oblasti. Širinu zajedničke granice procjenjuje geometrijskom sredinom broja graničnih piksela i dijagonale okvira granice. Ako je širina veća od 0,8 puta kvadratni korijen površine manje oblasti, oznake se spajaju. Time se ublažava pretjerano razdvajanje.
5. Oblasti manje od 100 piksela se odbacuju. Površina je broj piksela regije. OpenCV minAreaRect daje centar i stranice najmanjeg rotiranog pravougaonika. Ugao se odnosi na dužu stranicu.

OpenCV obavlja filtriranje, binarizaciju, izdvajanje komponenti, transformaciju rastojanja i mjerenje. SciPy izdvaja isječke, a scikit-image izvršava klasični watershed. Nema modela mašinskog učenja. Isti parametri koriste se za sve slike. Na V3 i V5 su česte spojene čestice i nejasni prelazi, pa neke granice ostaju pogrešno određene.
