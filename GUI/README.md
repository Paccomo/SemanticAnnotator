# Semantinio anotavimo demonstracinė posistemė

Vietinė „Django“ demonstracija naudoja projekto „PyTorch“ modelį. Paleiskite iš projekto šakninio katalogo naudodami „PowerShell“ ir esamą projekto aplinką su „torch“ ir „regex“.

```powershell
.\.venv\Scripts\python.exe -m pip install -r GUI\requirements.txt
.\.venv\Scripts\python.exe GUI\manage.py runserver 127.0.0.1:8011
```

Atverkite http://127.0.0.1:8011/ naršyklėje su įjungtu „JavaScript“. „PyCharm“ paleidimo konfigūracijoje pasirinkite GUI/manage.py ir parametrus `runserver 127.0.0.1:8011`. Šis serveris skirtas vietinei demonstracijai.

## Modelio keitimas

1. Sustabdykite serverį.
2. Rankiniu būdu pakeiskite `GUI/model/best.pt` patikimu projekto kontroliniu tašku tuo pačiu vardu. Failas vietinis ir neįtraukiamas į „Git“.
3. Iš naujo paleiskite serverį. Per pirmą anotavimo užklausą įkeliami svoriai, žetonų žodynas ir modelio nustatymai. Nauji mokymo rezultatai automatiškai neįkeliami.

Kai pasiekiama CUDA, naudojama vaizdo plokštė. Jei norite naudoti procesorių, prieš paleisdami nustatykite `$env:ANNOTATOR_DEVICE = "cpu"`.

## Peržiūra

Žodžių skaičius ir failo dydis neribojami. Ilgų tekstų apdorojimo trukmė ir atminties poreikis priklauso nuo teksto apimties. Norėdami išlaikyti originalias eilučių pabaigas įkelkite .txt failą. Teksto laukelyje naršyklė naudoja LF.

Spustelėkite vaidmenį, kad paryškintumėte jo atkarpas. Spustelėjus paryškintą vietą pateikiamos visos tą vietą apimančios anotacijos. Intervalo pradžia įskaitoma, pabaiga neįskaitoma. Indeksai skaičiuojami nuo nulio pagal „Unicode“ kodo taškus. JSON faile pateikiamos visos modelio prognozės, įskaitant paslėptas filtru. Prognozes reikia patikrinti.

## Patikra

```powershell
.\.venv\Scripts\python.exe GUI\manage.py test GUI
```

Sąsajos testuose modelis pakeičiamas imitacija. Tikrinta su „Python“ 3.14.7, „Django“ 5.2.20, „torch“ 2.15.0+cu134 ir „regex“ 2026.7.19.
