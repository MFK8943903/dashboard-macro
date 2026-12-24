# Manuale Tecnico: Dashboard Macro, Mercati & News AI (Costo Zero)

Questo documento descrive l'architettura e il funzionamento della dashboard e spiega come installarla e mantenerla. Contiene anche il codice sorgente completo di tutti i file. La dashboard è una pagina web personale e pubblica a costo zero (0 €), aggiornata in automatico da Python, Google Gemini API (Free Tier), GitHub Actions e GitHub Pages.

> Il codice riportato nella sezione 3 corrisponde alla versione del repository al 23 dicembre 2026. In caso di differenze fa fede il codice nel repository.

## 1. Architettura del Progetto

Il sistema separa la raccolta ed elaborazione dei dati (backend serverless schedulato) dalla visualizzazione (frontend statico):

* **Raccolta Dati (Gratuita):**
  * **Meteo:** Open-Meteo API, senza API key. Viene salvato anche l'orario della rilevazione.
  * **Tassi e inflazione:** FRED (Federal Reserve Bank of St. Louis), con CSV pubblici scaricati senza API key. Da qui si calcola il **tasso di interesse reale stimato** ($r \approx i - \pi$).
  * **Rendimenti BTP e Bund 10 anni giornalieri:** servizio quotazioni pubblico di CNBC. Su FRED questi rendimenti sono solo mensili. Se CNBC non risponde, lo script usa il dato mensile FRED (vedi 3.5).
  * **Spread BTP-Bund:** calcolato dai rendimenti giornalieri. Se mancano, dal dato mensile FRED dell'ultimo mese disponibile per entrambi i titoli.
  * **Indici azionari, volatilità (VIX) e watchlist:** libreria `yfinance`. Per ogni prezzo si salvano l'orario esatto della quotazione e lo stato del mercato (aperto o chiuso), oltre allo storico a 30 giorni per i grafici.
  * **Notizie:** feed RSS delle testate e ricerche Google News RSS. Le notizie vengono filtrate per data (vedi 3.5).
* **Intelligenza Artificiale (Gratuita):** Google Gemini API su Google AI Studio Free Tier, con una catena di modelli (`GEMINI_MODELS`: `gemini-3.8-flash`, poi `gemini-3.5-flash`, poi `gemini-3.5-flash-lite`). L'analisi della Home usa *Structured Outputs* (Pydantic) per:
  * filtrare e riassumere le notizie, privilegiando quelle recenti;
  * estrarre i prossimi appuntamenti macroeconomici;
  * isolare le **Operazioni Aziendali** (M&A, OPA, trimestrali rilevanti);
  * sintetizzare le **Previsioni e Aspettative di mercato** su indici, tassi e valute;
  * generare un **Box Concetto Economico del Giorno** collegato all'attualità;
  * nel weekend, scrivere un **bilancio della settimana**.

  Le sezioni tematiche (AI, Scienza, Agricoltura, Energia, Normative, Bandi Veneto) hanno ciascuna una propria analisi con sintesi e notizie selezionate.
* **Automazione & Hosting (Gratuiti):**
  * **GitHub Actions:** esegue lo script (di norma in modalità `auto`, vedi tabella sotto) e salva i file JSON nel repository.
  * **GitHub Pages:** pubblica `index.html`, che legge i file JSON.

| Modalità | Quando | Cosa aggiorna | Chiamate AI |
|---|---|---|---|
| `auto` | ogni run schedulato (cron `17,47 * * * *`) | dati di mercato sempre; analisi AI solo per le sezioni con analisi scaduta o fallita | 0–7 |
| `fast` | solo a mano | meteo, tassi, indici, watchlist (`data.json`) | 0 |
| `daily` | solo a mano | come `fast` + analisi AI della Home + sezioni AI, Scienza, Agricoltura, Energia | 5 |
| `weekly` | solo a mano | sezioni Normative e Bandi Veneto | 2 |
| `all` | solo a mano | tutto | 7 |

**Perché `auto`.** GitHub non rispetta gli orari dei cron: nel dicembre 2026 il cron "ogni 30 minuti" partiva circa 5 volte al giorno, e quello delle 06:30 è partito anche alle 14:15. In modalità `auto` lo script non guarda l'orario del cron, ma l'ultima analisi AI riuscita di ogni sezione:
* le sezioni giornaliere (Home, AI, Scienza, Agricoltura, Energia) vengono rifatte se l'ultima analisi riuscita è precedente alle 06:00 di oggi, ora di Roma (`AUTO_ORA_AI`);
* Normative e Bandi vengono rifatte se l'ultima analisi riuscita è precedente al lunedì alle 06:00.

Il primo run utile dopo la soglia fa quindi l'analisi. Se fallisce, ci riprova il run successivo.

**Modelli e limiti.** Il piano gratuito consente 5 richieste al minuto per modello (`GEMINI_RPM_LIMIT`) e una quota giornaliera.
* Se un modello risponde 503 (sovraccarico), 429 (quota) o non risponde entro `GEMINI_TIMEOUT_SEC`, si passa al successivo della catena.
* Quel modello viene saltato per il resto del run.
* La fase AI si chiude entro `AI_BUDGET_SEC` secondi; il job ha un limite di 15 minuti.

**Se l'AI non risponde:**
* i dati di mercato vengono salvati comunque;
* la sintesi resta quella dell'ultima analisi riuscita;
* l'elenco notizie viene rinnovato con le notizie RSS recenti, senza riassunti AI (`solo_rss: true`).

## 2. Struttura del Repository

```text
dashboard-macro/
├── .github/
│   └── workflows/
│       └── update.yml         # Automazione: modalità fast, daily, weekly
├── build_dashboard.py         # Raccolta dati + analisi AI
├── index.html                 # Frontend web (HTML + Tailwind CSS + Chart.js + JS)
├── requirements.txt           # Dipendenze Python
├── data.json                  # Home: meteo, tassi, indici, watchlist, analisi AI (generato)
├── data_ai.json               # Sezione Intelligenza Artificiale (generato)
├── data_scienza.json          # Sezione Scienza & Ricerca (generato)
├── data_agricoltura.json      # Sezione Agricoltura & Viticoltura (generato)
├── data_energia.json          # Sezione Energia, Fotovoltaico & Agrivoltaico (generato)
├── data_normative.json        # Sezione Normative & Fisco (generato)
├── data_bandi.json            # Sezione Bandi & Incentivi Veneto (generato)
└── .env                       # Solo in locale, ignorato da git: GEMINI_API_KEY=...
```

## 3. Codice Sorgente dei File

### 3.1 `requirements.txt`

````text
requests
feedparser
yfinance
pydantic
google-genai
````

### 3.2 `build_dashboard.py`

````python
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import os
import re
import threading
import time
from typing import Literal
from zoneinfo import ZoneInfo

import html

import feedparser
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field
import requests
import yfinance as yf

# ==============================================================================
# 1. CONFIGURAZIONE INIZIALE
# ==============================================================================


def _carica_env_locale(percorso=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Carica le variabili da un file .env locale (ignorato da git).
    Le variabili già presenti nell'ambiente hanno la precedenza."""
    if not os.path.exists(percorso):
        return
    with open(percorso, encoding="utf-8") as f:
        for riga in f:
            riga = riga.strip()
            if not riga or riga.startswith("#") or "=" not in riga:
                continue
            chiave, valore = riga.split("=", 1)
            chiave = chiave.strip()
            valore = valore.strip().strip('"').strip("'")
            if chiave and valore and chiave not in os.environ:
                os.environ[chiave] = valore


_carica_env_locale()

ALONTE_LAT = 45.367
ALONTE_LON = 11.454
TIMEZONE = "Europe/Rome"

# Soglia percentuale per evidenziare variazioni marcate nella watchlist
ALERT_THRESHOLD_PCT = 2.0

# Indici azionari di riferimento e volatilità (VIX)
MARKET_INDICES = {
    "FTSEMIB.MI": {"nome": "FTSE MIB", "area": "Italia"},
    "^STOXX50E": {"nome": "Euro Stoxx 50", "area": "Eurozona"},
    "^GSPC": {"nome": "S&P 500", "area": "USA"},
    "^NDX": {"nome": "Nasdaq 100", "area": "USA"},
    "^VIX": {"nome": "Indice VIX (Volatilità)", "area": "USA"},
}

# Watchlist personale (azioni, valute, materie prime)
WATCHLIST_TICKERS = {
    "AAPL": {"nome": "Apple", "categoria": "Azioni"},
    "NVDA": {"nome": "Nvidia", "categoria": "Azioni"},
    "AMZN": {"nome": "Amazon", "categoria": "Azioni"},
    "ISP.MI": {"nome": "Intesa Sanpaolo", "categoria": "Azioni"},
    "EURUSD=X": {"nome": "Euro / Dollaro USA", "categoria": "Valute"},
    "EURJPY=X": {"nome": "Euro / Yen Giapponese", "categoria": "Valute"},
    "USDJPY=X": {"nome": "Dollaro USA / Yen", "categoria": "Valute"},
    "GC=F": {"nome": "Oro (Futures)", "categoria": "Materie Prime"},
    "SI=F": {"nome": "Argento (Futures)", "categoria": "Materie Prime"},
}

# Serie pubbliche FRED (CSV diretti senza API key) per tassi e rendimenti chiave
FRED_RATES_SERIES = [
    {
        "id": "ECBDFR",
        "frequenza": "giornaliera",
        "nome": "Tasso Depositi BCE",
        "area": "Eurozona",
        "nota": "Tasso di riferimento principale BCE",
    },
    {
        "id": "DFF",
        "frequenza": "giornaliera",
        "nome": "Fed Funds Rate",
        "area": "USA",
        "nota": "Tasso effettivo Federal Reserve",
    },
    {
        "id": "IRLTLT01ITM156N",
        "frequenza": "mensile",
        "nome": "BTP 10 Anni (Rendimento)",
        "area": "Italia",
        "nota": "Titolo di Stato decennale italiano",
    },
    {
        "id": "IRLTLT01DEM156N",
        "frequenza": "mensile",
        "nome": "Bund 10 Anni (Rendimento)",
        "area": "Germania",
        "nota": "Benchmark decennale area Euro",
    },
    {
        "id": "DGS10",
        "frequenza": "giornaliera",
        "nome": "US Treasury 10 Anni",
        "area": "USA",
        "nota": "Rendimento decennale governativo USA",
    },
]

# Serie FRED per calcolo inflazione annua (YoY) e tasso reale stimato
FRED_INFLATION_SERIES = {
    "Eurozona": "CP0000EZ19M086NEST",  # HICP Eurozona (indice)
    "USA": "CPIAUCSL",                # CPI USA (indice)
}

RSS_FEEDS = [
    "https://www.ilsole24ore.com/rss/economia.xml",
    "https://www.ilsole24ore.com/rss/finanza.xml",
    "https://news.google.com/rss/search?q=economia+tassi+BCE+Fed+inflazione&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(acquisizione+OR+fusione+OR+OPA+OR+trimestrale+OR+dividendo)+borsa+aziende&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(governo+OR+parlamento+OR+UE+OR+dazi+OR+manovra)+economia+fisco&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(riunione+BCE+OR+riunione+Fed+OR+dati+inflazione+OR+PIL+Eurozona+OR+calendario+economico)+settimana&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(previsioni+OR+outlook+OR+attese+OR+taglio+tassi+OR+target)+borse+BCE+Fed+euro+dollaro&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(bilancio+settimanale+OR+settimana+borse+OR+settimana+mercati)+finanza&hl=it&gl=IT&ceid=IT:it",
]

# Modelli Gemini in ordine di preferenza. Se un modello è sovraccarico (503), lento (timeout) o senza quota,
# si passa al successivo; un modello che fallisce così viene saltato per il resto del run.
# (dic 2026: gemini-3.8-flash risponde spesso 503 "high demand" o impiega >100 s; i 2.5 non esistono più)
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
GEMINI_MODEL = GEMINI_MODELS[0]
MAX_RAW_ITEMS = 45
MAX_OUTPUT_NEWS = 18

# Recenza delle notizie della Home (Macro), in giorni:
# - entro GIORNI_RECENTI: notizia normale
# - tra GIORNI_RECENTI e GIORNI_MAX: solo se l'AI la marca come molto importante
# - oltre GIORNI_MAX: scartata già in fase di raccolta RSS
HOME_GIORNI_RECENTI = 2
HOME_GIORNI_MAX = 7

# Tempi e parallelismo.
# Il job di GitHub Actions ha un limite di 8 minuti (incluse installazione e commit):
# la fase AI deve chiudersi entro AI_BUDGET_SEC dall'avvio dello script.
HTTP_TIMEOUT_SEC = 15          # meteo, FRED
RSS_TIMEOUT_SEC = 12           # singolo feed RSS
GEMINI_TIMEOUT_SEC = 75        # singola chiamata Gemini (oltre: si passa al modello successivo)
AI_BUDGET_SEC = 540            # tempo massimo complessivo per tutte le chiamate AI (job: 15 minuti)
MAX_PARALLEL_DOWNLOAD = 8      # download HTTP contemporanei
MAX_PARALLEL_YAHOO = 6         # richieste Yahoo Finance contemporanee (evita blocchi per rate limit)
MAX_PARALLEL_AI = 2            # chiamate Gemini contemporanee
GEMINI_RPM_LIMIT = 5           # richieste al minuto consentite dal piano Gemini (free tier: 5)
AUTO_ORA_AI = 6                # modalità auto: dalle 06:00 (Roma) l'analisi AI del giorno prima è scaduta


def _in_parallelo(funzione, elementi, max_workers: int = MAX_PARALLEL_DOWNLOAD) -> list:
    """Esegue funzione(elemento) in parallelo e restituisce i risultati nello stesso ordine.
    Se una chiamata solleva un'eccezione, al suo posto viene restituita l'eccezione stessa."""
    elementi = list(elementi)
    if not elementi:
        return []

    def sicura(x):
        try:
            return funzione(x)
        except Exception as exc:
            return exc

    with ThreadPoolExecutor(max_workers=min(max_workers, len(elementi))) as ex:
        return list(ex.map(sicura, elementi))


def _scrivi_json(path: str, data: dict) -> None:
    """Scrittura atomica: un'interruzione a metà non lascia mai un file JSON troncato."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ==============================================================================
# 2. SCHEMA DI OUTPUT STRUTTURATO PER GEMINI
# ==============================================================================


class PuntoQuadroGiornata(BaseModel):
    ambito: str = Field(description="Breve etichetta (es. 'Mercati & Borse', 'Macro & Tassi', 'Focus Riapertura')")
    testo: str = Field(description="Analisi chiara di 2 frasi con fatti concreti e implicazioni")


class RiepilogoSettimanaleWeekend(BaseModel):
    titolo: str = Field(description="Titolo sintetico della settimana appena trascorsa")
    punti_chiave: list[str] = Field(
        description="4 o 5 punti elenco dettagliati con i principali avvenimenti economici, finanziari e geopolitici della settimana precedente"
    )
    bilancio_mercati: str = Field(
        description="Sintesi di 2-3 frasi su come si sono mossi indici, tassi, valute e materie prime nell'intera settimana"
    )


class NotiziaFiltrata(BaseModel):
    id_fonte: int = Field(description="Numero 'id' della notizia in ingresso da cui deriva questa voce")
    importante: bool = Field(
        description="true SOLO se la notizia è più vecchia della finestra di recenza ma resta molto rilevante oggi"
    )
    titolo: str = Field(description="Titolo chiaro e conciso in italiano")
    riassunto: str = Field(description="Sintesi in 1-2 frasi del fatto e dell'impatto economico")
    categoria: Literal[
        "Economia",
        "Tassi & Politica Monetaria",
        "Operazioni Aziendali",
        "Politica Essenziale",
    ]
    area: Literal["Italia", "Europa / Mondo"]
    sentiment: Literal["Positivo", "Neutro", "Negativo"]
    fonte: str = Field(description="Nome della testata o fonte")
    link: str = Field(description="URL originale della notizia")


class OperazioneAziendale(BaseModel):
    id_fonte: int = Field(description="Numero 'id' della notizia in ingresso da cui deriva questa operazione")
    societa: str = Field(description="Azienda o aziende coinvolte")
    tipo: Literal["M&A / Fusione", "OPA / Offerta", "Trimestrale / Bilancio", "Strategia / Governance"]
    titolo: str = Field(description="Titolo sintetico dell'operazione")
    dettagli: str = Field(description="Sintesi in 1-2 frasi su controvalore, razionale e impatto sul mercato")
    impatto_atteso: Literal["Positivo", "Neutro", "Negativo"]
    link: str = Field(description="URL originale della notizia")


class AppuntamentoMacro(BaseModel):
    periodo: str = Field(
        description="Data o finestra temporale indicativa (es. 'Questa settimana', 'Giovedì', 'Prossimi giorni')"
    )
    area: Literal["Italia", "Eurozona", "USA", "Mondo"]
    evento: str = Field(description="Nome dell'evento macro (es. Decisione tassi BCE, Dato inflazione CPI USA)")
    importanza: Literal["Alta", "Media"]
    perche_conta: str = Field(description="Spiegazione sintetica in 1 frase dell'impatto su tassi o mercati")


class AspettativeMercato(BaseModel):
    indici_azioni: str = Field(description="Sintesi in 2 frasi su attese, driver e rischi per gli indici azionari")
    tassi_banche_centrali: str = Field(description="Sintesi in 2 frasi sulle aspettative di mercato su prossime mosse BCE e Fed")
    valute_materie_prime: str = Field(description="Sintesi in 2 frasi su scenario atteso per EUR/USD, Yen, Oro e materie prime")


class ConcettoEconomico(BaseModel):
    termine: str = Field(description="Nome del concetto economico o finanziario collegato all'attualità del giorno")
    spiegazione: str = Field(
        description="Spiegazione chiara e rigorosa in 3-4 righe adatta a studenti universitari di economia"
    )
    collegamento_oggi: str = Field(description="1 frase che collega il concetto a una notizia o dato reale di oggi")


class RisultatoAnalisiAI(BaseModel):
    quadro_punti: list[PuntoQuadroGiornata] = Field(
        description="Esattamente 3 punti chiave approfonditi sul quadro della giornata/mercati"
    )
    riepilogo_settimana: RiepilogoSettimanaleWeekend | None = Field(
        default=None,
        description="Compilare SOLO se è sabato o domenica; altrimenti null",
    )
    notizie: list[NotiziaFiltrata]
    operazioni_evidenza: list[OperazioneAziendale] = Field(
        description="Fino a 4 operazioni aziendali straordinarie o trimestrali chiave in evidenza"
    )
    appuntamenti_macro: list[AppuntamentoMacro] = Field(
        description="Fino a 6 prossimi appuntamenti macroeconomici o riunioni banche centrali"
    )
    aspettative_mercato: AspettativeMercato
    concetto_del_giorno: ConcettoEconomico


# ==============================================================================
# 3. RACCOLTA METEO (OPEN-METEO)
# ==============================================================================


def fetch_meteo(lat: float, lon: float, tz: str) -> dict:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": tz,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,weather_code,wind_speed_10m"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,precipitation_probability_max"
        ),
        "forecast_days": 5,
    }
    try:
        resp = requests.get(url, params=params, timeout=HTTP_TIMEOUT_SEC)
        resp.raise_for_status()
        payload = resp.json()

        current = payload.get("current", {})
        daily = payload.get("daily", {})
        giorni = []

        dates = daily.get("time", [])
        for i, d in enumerate(dates):
            giorni.append({
                "data": d,
                "temp_min": daily.get("temperature_2m_min", [None])[i],
                "temp_max": daily.get("temperature_2m_max", [None])[i],
                "precipitazioni_mm": daily.get("precipitation_sum", [None])[i],
                "prob_pioggia_pct": daily.get("precipitation_probability_max", [None])[i],
                "weather_code": daily.get("weather_code", [None])[i],
            })

        # current.time è l'orario locale (fuso 'tz') a cui si riferisce la rilevazione
        rilevato_alle = None
        if current.get("time"):
            try:
                rilevato_alle = datetime.fromisoformat(current["time"]).replace(tzinfo=ZoneInfo(tz)).isoformat()
            except ValueError:
                pass

        return {
            "localita": "Alonte (VI)",
            "coordinate": {"lat": lat, "lon": lon},
            "rilevato_alle": rilevato_alle,
            "attuale": {
                "temperatura_c": current.get("temperature_2m"),
                "percepita_c": current.get("apparent_temperature"),
                "umidita_pct": current.get("relative_humidity_2m"),
                "pioggia_mm": current.get("precipitation"),
                "vento_kmh": current.get("wind_speed_10m"),
                "weather_code": current.get("weather_code"),
            },
            "previsioni_5_giorni": giorni,
        }
    except Exception as exc:
        return {
            "localita": "Alonte (VI)",
            "errore": f"Errore recupero meteo: {exc}",
            "attuale": None,
            "previsioni_5_giorni": [],
        }


# ==============================================================================
# 4. RACCOLTA TASSI, SERIE PER MINIGRAFICI E TASSO REALE (FRED CSV PUBBLICI)
# ==============================================================================


def fetch_fred_rows(series_id: str) -> list[tuple[str, float]]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    # Nota: FRED blocca gli User-Agent "da browser": va lasciato quello predefinito di requests
    resp = requests.get(url, timeout=HTTP_TIMEOUT_SEC)
    resp.raise_for_status()

    reader = csv.reader(io.StringIO(resp.text))
    next(reader, None)
    valid_rows = []
    for row in reader:
        if len(row) >= 2 and row[1] not in ("", "."):
            try:
                valid_rows.append((row[0], float(row[1])))
            except ValueError:
                continue
    return valid_rows


# Rendimenti decennali giornalieri (FRED li pubblica solo mensili per Italia e Germania).
# Fonte: servizio quotazioni di CNBC, pubblico ma non documentato: se non risponde si usa il dato mensile FRED.
CNBC_QUOTE_URL = "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
RENDIMENTI_GIORNALIERI = {
    "IRLTLT01ITM156N": "IT10Y-IT",  # BTP 10 anni
    "IRLTLT01DEM156N": "DE10Y-DE",  # Bund 10 anni
}


def fetch_rendimenti_giornalieri(simboli: dict) -> dict:
    """Ritorna {id_serie_fred: {valore_pct, variazione_pt, rilevato_alle}} per i simboli che CNBC restituisce."""
    resp = requests.get(
        CNBC_QUOTE_URL,
        params={
            "symbols": "|".join(simboli.values()),
            "requestMethod": "itv",
            "noform": 1,
            "partnerId": 2,
            "fund": 1,
            "exthrs": 1,
            "output": "json",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=HTTP_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    quote = resp.json()["FormattedQuoteResult"]["FormattedQuote"]
    if isinstance(quote, dict):
        quote = [quote]
    per_simbolo = {q.get("symbol"): q for q in quote}

    risultato = {}
    for serie_id, simbolo in simboli.items():
        q = per_simbolo.get(simbolo)
        if not q:
            continue
        try:
            valore = float(str(q["last"]).rstrip("%"))
            variazione = float(str(q.get("change") or "0").rstrip("%"))
            rilevato = datetime.strptime(q["last_time"], "%Y-%m-%dT%H:%M:%S.%f%z")
        except (KeyError, TypeError, ValueError):
            continue
        risultato[serie_id] = {
            "valore_pct": round(valore, 3),
            "variazione_pt": round(variazione, 3),
            "rilevato_alle": rilevato.isoformat(),
        }
    return risultato


def fetch_tassi_e_reali(series_list: list[dict], inflation_map: dict) -> dict:
    tassi = []
    by_id = {}

    # Scarica in parallelo tutte le serie (tassi + inflazione) in un colpo solo
    tutti_id = [s["id"] for s in series_list] + list(inflation_map.values())
    righe_per_id = dict(zip(tutti_id, _in_parallelo(fetch_fred_rows, tutti_id)))

    def _righe(series_id: str) -> list[tuple[str, float]]:
        risultato = righe_per_id.get(series_id)
        if isinstance(risultato, Exception):
            raise risultato
        return risultato or []

    for s in series_list:
        record = {
            "id": s["id"],
            "nome": s["nome"],
            "area": s["area"],
            "nota": s["nota"],
            "frequenza": s.get("frequenza"),
            "fonte": "FRED",
            "valore_pct": None,
            "variazione_pt": None,
            "data_rilevazione": None,
            "storico_breve": [],
            "errore": None,
        }
        try:
            rows = _righe(s["id"])
            if rows:
                last_date, last_val = rows[-1]
                prev_val = rows[-2][1] if len(rows) >= 2 else None
                delta = round(last_val - prev_val, 3) if prev_val is not None else None
                record["valore_pct"] = round(last_val, 3)
                record["data_rilevazione"] = last_date
                record["variazione_pt"] = delta
                record["storico_breve"] = [round(v, 3) for _, v in rows[-24:]]
                by_id[s["id"]] = round(last_val, 3)
        except Exception as exc:
            record["errore"] = str(exc)

        tassi.append(record)

    # Spread di riserva dal dato mensile FRED, calcolato sull'ultima data disponibile per ENTRAMBE
    # le serie (FRED le pubblica in momenti diversi: l'ultimo valore di ciascuna mescolerebbe mesi diversi)
    spread_bps = None
    spread_data = None
    spread_frequenza = None
    try:
        btp = dict(_righe("IRLTLT01ITM156N"))
        bund = dict(_righe("IRLTLT01DEM156N"))
        comuni = sorted(set(btp) & set(bund))
        if comuni:
            spread_data = comuni[-1]
            spread_bps = round((btp[spread_data] - bund[spread_data]) * 100)
            spread_frequenza = "mensile"
    except Exception:
        pass

    # Se disponibili, i rendimenti giornalieri sostituiscono quelli mensili (card e spread)
    try:
        giornalieri = fetch_rendimenti_giornalieri(RENDIMENTI_GIORNALIERI)
    except Exception as exc:
        print(f"[Tassi] Rendimenti giornalieri non disponibili, uso il dato mensile FRED: {exc}", flush=True)
        giornalieri = {}
    for record in tassi:
        g = giornalieri.get(record["id"])
        if g:
            record.update({
                "valore_pct": g["valore_pct"],
                "variazione_pt": g["variazione_pt"],
                "data_rilevazione": g["rilevato_alle"],
                "frequenza": "giornaliera",
                "fonte": "CNBC",
            })
    if len(giornalieri) == len(RENDIMENTI_GIORNALIERI):
        btp_g = giornalieri["IRLTLT01ITM156N"]
        bund_g = giornalieri["IRLTLT01DEM156N"]
        spread_bps = round((btp_g["valore_pct"] - bund_g["valore_pct"]) * 100)
        spread_data = max(btp_g["rilevato_alle"], bund_g["rilevato_alle"])
        spread_frequenza = "giornaliera"

    tassi_reali = []
    area_rate_map = {
        "Eurozona": ("Tasso BCE", by_id.get("ECBDFR")),
        "USA": ("Fed Funds", by_id.get("DFF")),
    }

    for area, cpi_id in inflation_map.items():
        rate_label, nominal_rate = area_rate_map.get(area, (None, None))
        infl_yoy = None
        infl_date = None
        real_rate = None
        try:
            rows = _righe(cpi_id)
            if len(rows) >= 13:
                last_dt, last_idx = rows[-1]
                _, prev_year_idx = rows[-13]
                if prev_year_idx != 0:
                    infl_yoy = round(((last_idx / prev_year_idx) - 1.0) * 100.0, 2)
                    infl_date = last_dt
                    if nominal_rate is not None:
                        real_rate = round(nominal_rate - infl_yoy, 2)
        except Exception:
            pass

        tassi_reali.append({
            "area": area,
            "tasso_nominale_nome": rate_label,
            "tasso_nominale_pct": nominal_rate,
            "inflazione_yoy_pct": infl_yoy,
            "data_inflazione": infl_date,
            "tasso_reale_pct": real_rate,
        })

    return {
        "elenco": tassi,
        "spread_btp_bund_bps": spread_bps,
        "spread_data": spread_data,
        "spread_frequenza": spread_frequenza,
        "tassi_reali": tassi_reali,
    }


# ==============================================================================
# 5. RACCOLTA INDICI (CON MINIGRAFICO), VIX E WATCHLIST (CAP + VOLUMI)
# ==============================================================================


def _info_quotazione(tk, closes) -> dict:
    """
    Momento a cui si riferisce il prezzo, da chiamare dopo tk.history().
    - quotazione_alle: orario (ISO, UTC) dell'ultimo prezzo secondo Yahoo
    - mercato_aperto: True se in questo momento è in corso la seduta regolare
    Se i metadati mancano, ripiega sulla data dell'ultima barra giornaliera.
    """
    info = {"quotazione_alle": None, "mercato_aperto": None}
    try:
        meta = tk.history_metadata or {}
        ts = meta.get("regularMarketTime")
        if ts is not None:
            if isinstance(ts, (int, float)):
                ts = datetime.fromtimestamp(ts, tz=timezone.utc)
            info["quotazione_alle"] = ts.astimezone(timezone.utc).isoformat()

        regolare = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
        inizio, fine = regolare.get("start"), regolare.get("end")
        if inizio is not None and fine is not None:
            adesso = datetime.now(timezone.utc)
            info["mercato_aperto"] = bool(inizio <= adesso < fine)
    except Exception:
        pass

    if info["quotazione_alle"] is None and closes is not None and len(closes) >= 1:
        info["quotazione_alle"] = closes.index[-1].strftime("%Y-%m-%d")
    return info


def fetch_market_indices(indices_map: dict) -> list[dict]:
    return _in_parallelo(lambda kv: _fetch_indice(*kv), indices_map.items(), MAX_PARALLEL_YAHOO)


def _fetch_indice(symbol: str, meta: dict) -> dict:
    item = {
        "ticker": symbol,
        "nome": meta["nome"],
        "area": meta["area"],
        "prezzo": None,
        "variazione_pct": None,
        "regime_vix": None,
        "storico_breve": [],
        "quotazione_alle": None,
        "mercato_aperto": None,
    }
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period="1mo")
        if hist is not None and not hist.empty and "Close" in hist.columns:
            closes = hist["Close"].dropna()
            if len(closes) >= 1:
                ultimo = float(closes.iloc[-1])
                item["prezzo"] = round(ultimo, 2)
                item["storico_breve"] = [round(float(v), 2) for v in closes.tail(15)]
                item.update(_info_quotazione(tk, closes))
                if len(closes) >= 2 and float(closes.iloc[-2]) != 0:
                    prev = float(closes.iloc[-2])
                    item["variazione_pct"] = round(((ultimo - prev) / prev) * 100.0, 2)

                if symbol == "^VIX":
                    if ultimo < 15:
                        item["regime_vix"] = "Bassa volatilità"
                    elif ultimo < 25:
                        item["regime_vix"] = "Volatilità normale"
                    else:
                        item["regime_vix"] = "Alta tensione"
    except Exception:
        pass
    return item


def fetch_watchlist(tickers_map: dict) -> list[dict]:
    return _in_parallelo(lambda kv: _fetch_ticker_watchlist(*kv), tickers_map.items(), MAX_PARALLEL_YAHOO)


def _fetch_ticker_watchlist(symbol: str, meta: dict) -> dict:
    item = {
        "ticker": symbol,
        "nome": meta["nome"],
        "categoria": meta["categoria"],
        "prezzo": None,
        "variazione_pct": None,
        "variazione_assoluta": None,
        "valuta": None,
        "capitalizzazione": None,
        "volume": None,
        "min_52w": None,
        "max_52w": None,
        # Dati dell'ultima seduta e performance (per il riquadro sotto il grafico)
        "apertura": None,
        "min_giorno": None,
        "max_giorno": None,
        "chiusura_prec": None,
        "volume_medio_30g": None,
        "var_1m_pct": None,
        "var_ytd_pct": None,
        "var_1y_pct": None,
        # Fondamentali (solo azioni): rapporto prezzo/utili ed EPS degli ultimi 12 mesi
        "pe_ttm": None,
        "eps_ttm": None,
        "eps_valuta": None,
        "alert_soglia": False,
        "storico_30d": [],
        "quotazione_alle": None,
        "mercato_aperto": None,
        "errore": None,
    }
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period="1y")

        if hist is not None and not hist.empty and "Close" in hist.columns:
            closes = hist["Close"].dropna()
            if len(closes) >= 1:
                ultimo = float(closes.iloc[-1])
                item["prezzo"] = round(ultimo, 4)

                if len(closes) >= 2:
                    precedente = float(closes.iloc[-2])
                    if precedente != 0:
                        diff = ultimo - precedente
                        pct = (diff / precedente) * 100.0
                        item["variazione_assoluta"] = round(diff, 4)
                        item["variazione_pct"] = round(pct, 2)
                        if abs(pct) >= ALERT_THRESHOLD_PCT:
                            item["alert_soglia"] = True

                item.update(_info_quotazione(tk, closes))
                item["min_52w"] = round(float(closes.min()), 4)
                item["max_52w"] = round(float(closes.max()), 4)

                ultima = hist.loc[closes.index[-1]]
                for campo, col in (("apertura", "Open"), ("min_giorno", "Low"), ("max_giorno", "High")):
                    v = ultima.get(col) if col in hist.columns else None
                    if v is not None and v == v and float(v) > 0:
                        item[campo] = round(float(v), 4)
                if len(closes) >= 2:
                    item["chiusura_prec"] = round(float(closes.iloc[-2]), 4)

                def _perf(base):
                    return round((ultimo / base - 1) * 100.0, 2) if base else None

                if len(closes) >= 22:
                    item["var_1m_pct"] = _perf(float(closes.iloc[-22]))
                if len(closes) >= 2:
                    item["var_1y_pct"] = _perf(float(closes.iloc[0]))
                anno = closes.index[-1].year
                prec_anno = closes[closes.index.year < anno]
                if len(prec_anno) >= 1:
                    item["var_ytd_pct"] = _perf(float(prec_anno.iloc[-1]))

                recent = closes.tail(30)
                item["storico_30d"] = [
                    {"data": idx.strftime("%Y-%m-%d"), "chiusura": round(float(val), 4)}
                    for idx, val in recent.items()
                ]

            if "Volume" in hist.columns:
                vols = hist["Volume"].dropna()
                if len(vols) >= 1 and float(vols.iloc[-1]) > 0:
                    item["volume"] = int(vols.iloc[-1])
                vols_pos = vols[vols > 0].tail(30)
                if len(vols_pos) >= 5:
                    item["volume_medio_30g"] = int(vols_pos.mean())

        fast = getattr(tk, "fast_info", None)
        if fast:
            valuta = getattr(fast, "currency", None)
            if valuta:
                item["valuta"] = valuta
            if item["prezzo"] is None:
                lp = getattr(fast, "last_price", None)
                if lp is not None:
                    item["prezzo"] = round(float(lp), 4)

            mcap = getattr(fast, "market_cap", None)
            if mcap is not None and float(mcap) > 0:
                item["capitalizzazione"] = float(mcap)

            if item["volume"] is None:
                lvol = getattr(fast, "last_volume", None)
                if lvol is not None and float(lvol) > 0:
                    item["volume"] = int(lvol)

        if meta.get("categoria") == "Azioni":
            item.update(_fondamentali(tk))

    except Exception as exc:
        item["errore"] = str(exc)
    return item


def _fondamentali(tk) -> dict:
    """P/E ed EPS (ttm) da tk.info. È una chiamata in più a Yahoo: se fallisce restano vuoti."""
    out = {}
    try:
        info = tk.info or {}
        pe, eps = info.get("trailingPE"), info.get("trailingEps")
        if isinstance(pe, (int, float)) and pe > 0:
            out["pe_ttm"] = round(float(pe), 2)
        if isinstance(eps, (int, float)):
            out["eps_ttm"] = round(float(eps), 4)
            out["eps_valuta"] = info.get("financialCurrency") or info.get("currency")
    except Exception:
        pass
    return out


# ==============================================================================
# 6. RACCOLTA FEED RSS
# ==============================================================================


def _scarica_feed(url: str):
    # feedparser.parse(url) non ha timeout: scarichiamo con requests e passiamo solo il contenuto
    resp = requests.get(url, timeout=RSS_TIMEOUT_SEC, headers={"User-Agent": feedparser.USER_AGENT})
    resp.raise_for_status()
    return feedparser.parse(resp.content)


def _con_finestra_google(url: str, giorni: int) -> str:
    """Aggiunge l'operatore 'when:Nd' alle ricerche Google News, che così restituiscono solo articoli recenti."""
    if "news.google.com/rss/search" not in url or "when%3A" in url or "when:" in url:
        return url
    return re.sub(r"([?&]q=[^&]*)", lambda m: f"{m.group(1)}+when:{giorni}d", url, count=1)


def _testo_pulito(testo: str | None, titolo: str = "") -> str:
    """
    Estratto RSS in testo semplice. Google News mette nel summary solo l'HTML del link con titolo e fonte:
    in quel caso (testo uguale o contenuto nel titolo) restituisce stringa vuota.
    """
    t = html.unescape(re.sub(r"<[^>]+>", " ", testo or ""))
    t = re.sub(r"\s+", " ", t).strip()

    def norm(x: str) -> str:
        return re.sub(r"\W+", "", x.lower())

    # Google News: titolo "Notizia - Fonte", summary "Notizia Fonte"
    titolo_base = norm(titolo.rsplit(" - ", 1)[0]) if titolo else ""
    if not t or (titolo_base and norm(t).startswith(titolo_base) and len(t) <= len(titolo) + 60):
        return ""
    return t


def _data_pubblicazione(entry) -> datetime | None:
    """Data di pubblicazione (UTC) di una voce RSS, se il feed la fornisce."""
    for campo in ("published_parsed", "updated_parsed"):
        t = entry.get(campo)
        if t:
            try:
                return datetime(*t[:6], tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
    return None


def fetch_rss_news(
    feed_urls: list[str],
    max_items: int = MAX_RAW_ITEMS,
    giorni_max: int = HOME_GIORNI_MAX,
    now_utc: datetime | None = None,
) -> list[dict]:
    """
    Raccoglie le notizie dai feed, scarta quelle più vecchie di 'giorni_max' e quelle senza data
    (non si può sapere se sono attuali) e le ordina dalla più recente.
    Ogni notizia riceve un 'id' progressivo (1..n) usato dall'AI per citarla.
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    limite = now_utc - timedelta(days=giorni_max)
    urls = [_con_finestra_google(u, giorni_max) for u in feed_urls]
    viste = set()
    raccolte = []
    scartate_vecchie = 0
    scartate_senza_data = 0

    feed_scaricati = _in_parallelo(_scarica_feed, urls)

    for url, parsed in zip(urls, feed_scaricati):
        if isinstance(parsed, Exception):
            print(f"[RSS] Feed non disponibile ({url[:80]}...): {parsed}", flush=True)
            continue
        try:
            feed_title = parsed.feed.get("title", "RSS")
            for entry in parsed.entries:
                titolo = (entry.get("title") or "").strip()
                link = (entry.get("link") or "").strip()
                chiave = titolo.lower() or link
                if not chiave or chiave in viste:
                    continue
                viste.add(chiave)

                pubblicato = _data_pubblicazione(entry)
                if pubblicato is None:
                    scartate_senza_data += 1
                    continue
                if pubblicato < limite:
                    scartate_vecchie += 1
                    continue

                raccolte.append({
                    "titolo": titolo,
                    "link": link,
                    "fonte": entry.get("source", {}).get("title")
                    if isinstance(entry.get("source"), dict)
                    else feed_title,
                    "pubblicato_iso": pubblicato.isoformat() if pubblicato else None,
                    "estratto": _testo_pulito(entry.get("summary"), titolo)[:300],
                })
        except Exception:
            continue

    if scartate_vecchie:
        print(f"[RSS] Scartate {scartate_vecchie} notizie più vecchie di {giorni_max} giorni", flush=True)
    if scartate_senza_data:
        print(f"[RSS] Scartate {scartate_senza_data} notizie senza data di pubblicazione", flush=True)

    raccolte.sort(key=lambda n: n["pubblicato_iso"], reverse=True)
    raccolte = raccolte[:max_items]
    for i, n in enumerate(raccolte, start=1):
        n["id"] = i
    return raccolte


def _eta_giorni(pubblicato_iso: str | None, now_utc: datetime) -> float | None:
    if not pubblicato_iso:
        return None
    try:
        return (now_utc - datetime.fromisoformat(pubblicato_iso)).total_seconds() / 86400.0
    except ValueError:
        return None


def _descrivi_eta(pubblicato_iso: str | None, now_utc: datetime) -> str:
    """Etichetta leggibile dall'AI, es. '2026-12-20 (2 giorni fa)'."""
    eta = _eta_giorni(pubblicato_iso, now_utc)
    if eta is None:
        return "data sconosciuta"
    giorni = int(eta)
    quando = "oggi" if giorni == 0 else ("ieri" if giorni == 1 else f"{giorni} giorni fa")
    return f"{pubblicato_iso[:10]} ({quando})"


def _per_prompt(raw_news: list[dict], now_utc: datetime) -> list[dict]:
    """Versione compatta delle notizie grezze da passare all'AI, con id e data leggibile."""
    return [
        {
            "id": n["id"],
            "data": _descrivi_eta(n.get("pubblicato_iso"), now_utc),
            "titolo": n["titolo"],
            "fonte": n["fonte"],
            "link": n["link"],
            "estratto": n["estratto"],
        }
        for n in raw_news
    ]


def _applica_date_e_filtra(
    voci: list[dict],
    raw_news: list[dict],
    giorni_recenti: int,
    now_utc: datetime,
    campo_link: str = "link",
) -> list[dict]:
    """
    Collega ogni voce prodotta dall'AI alla notizia grezza di origine (con 'id_fonte' o, in mancanza,
    con il link) e ne copia la data di pubblicazione: la data non viene mai presa dall'AI.
    Scarta le voci più vecchie di 'giorni_recenti', a meno che l'AI non le abbia marcate 'importante'.
    Ordina dalla più recente.
    """
    per_id = {n["id"]: n for n in raw_news}
    per_link = {n["link"]: n for n in raw_news if n.get("link")}
    tenute = []
    for v in voci:
        if not isinstance(v, dict):
            continue
        fonte = per_id.get(v.get("id_fonte")) or per_link.get(v.get(campo_link) or "")
        if fonte is not None:
            v["pubblicato_iso"] = fonte.get("pubblicato_iso")
            # Il link viene sempre dalla notizia originale: l'AI a volte lo accorcia o lo altera
            v[campo_link] = fonte.get("link") or v.get(campo_link)
        else:
            v.setdefault("pubblicato_iso", None)
        v["importante"] = bool(v.get("importante"))

        eta = _eta_giorni(v["pubblicato_iso"], now_utc)
        if eta is None:
            # L'AI ha citato una notizia che non è tra quelle in ingresso: senza data non si può verificare
            continue
        if eta > giorni_recenti and not v["importante"]:
            continue
        tenute.append(v)

    tenute.sort(key=lambda v: v.get("pubblicato_iso") or "", reverse=True)
    return tenute


# ==============================================================================
# 7. ANALISI COMPLETA CON GEMINI API
# ==============================================================================


def build_market_context_summary(indici: list[dict], tassi: dict, watchlist: list[dict]) -> str:
    idx_parts = [
        f"{i['nome']}: {i['prezzo']} ({i['variazione_pct']}%)"
        for i in indici
        if i.get("prezzo") is not None
    ]
    rate_parts = [
        f"{r['nome']}: {r['valore_pct']}%"
        for r in tassi.get("elenco", [])
        if r.get("valore_pct") is not None
    ]
    wl_parts = [
        f"{w['nome']}: {w['prezzo']} ({w['variazione_pct']}%)"
        for w in watchlist
        if w.get("prezzo") is not None
    ]
    return (
        f"Indici: {', '.join(idx_parts)} | "
        f"Tassi/Rendimenti: {', '.join(rate_parts)} (Spread BTP-Bund: {tassi.get('spread_btp_bund_bps')} pb) | "
        f"Watchlist: {', '.join(wl_parts)}"
    )


def analizza_con_gemini(
    raw_news: list[dict],
    oggi_str: str,
    giorno_settimana_it: str,
    is_weekend: bool,
    market_context: str,
    scadenza: float,
    now_utc: datetime,
    giorni_recenti: int = HOME_GIORNI_RECENTI,
) -> dict:
    fallback_punti = [
        {
            "ambito": "Mercati & Borse",
            "testo": "Dati di mercato aggiornati in tabella; analisi AI non disponibile in questo ciclo.",
        },
        {
            "ambito": "Macro & Tassi",
            "testo": "Monitorare l'andamento dei rendimenti governativi e lo spread BTP-Bund.",
        },
        {
            "ambito": "Focus Operativo",
            "testo": "Verificare i prossimi appuntamenti macroeconomici in calendario.",
        },
    ]
    fallback_aspettative = {
        "indici_azioni": "Dati di consenso non disponibili in questo ciclo.",
        "tassi_banche_centrali": "Dati di consenso non disponibili in questo ciclo.",
        "valute_materie_prime": "Dati di consenso non disponibili in questo ciclo.",
    }
    fallback_concetto = {
        "termine": "Tasso di Interesse Reale",
        "spiegazione": (
            "Il tasso di interesse reale misura il rendimento effettivo di un investimento o il costo reale del denaro "
            "al netto dell'inflazione. Secondo l'equazione di Fisher, è approssimato dalla differenza tra il tasso "
            "nominale e il tasso di inflazione attesa o corrente."
        ),
        "collegamento_oggi": "Permette di valutare se la politica monetaria di BCE e Fed è effettivamente restrittiva.",
    }

    def _fallback(stato: str) -> dict:
        punti = [dict(p) for p in fallback_punti]
        punti[0]["testo"] = f"{stato}: dati di mercato aggiornati in tabella, analisi AI non disponibile in questo ciclo."
        return {
            "ai_ok": False,
            "stato_ai": stato,
            "solo_rss": True,
            "quadro_punti": punti,
            "riepilogo_settimana": None,
            "notizie": _applica_date_e_filtra(
                [
                    {
                        "id_fonte": n["id"],
                        "importante": False,
                        "titolo": n["titolo"],
                        "riassunto": n["estratto"],
                        # Senza AI non c'è classificazione: categoria, area e sentiment restano vuoti
                        "categoria": None,
                        "area": None,
                        "sentiment": None,
                        "fonte": n["fonte"],
                        "link": n["link"],
                    }
                    for n in raw_news
                ],
                raw_news,
                giorni_recenti,
                now_utc,
            )[:MAX_OUTPUT_NEWS],
            "operazioni_evidenza": [],
            "appuntamenti_macro": [],
            "aspettative_mercato": fallback_aspettative,
            "concetto_del_giorno": fallback_concetto,
        }

    if not raw_news:
        return _fallback("Nessuna notizia RSS raccolta")

    weekend_instruction = (
        "OGGI È WEEKEND (sabato o domenica, mercati chiusi): DEVI compilare anche il campo "
        "'riepilogo_settimana' con un bilancio completo e ben strutturato dei principali avvenimenti "
        "economici, finanziari, societari e politici della settimana appena trascorsa."
        if is_weekend
        else "OGGI È UN GIORNO FERIALE: imposta 'riepilogo_settimana' a null."
    )

    prompt = f"""
Data odierna: {oggi_str} ({giorno_settimana_it}).
Contesto numerico dei mercati in questo momento:
{market_context}

Sei un analista economico e finanziario che prepara una dashboard per un imprenditore
e per due studenti universitari di economia.

Analizza le notizie RSS e il contesto di mercato e produci:
1. "quadro_punti": ESATTAMENTE 3 punti chiave ben argomentati (ciascuno con 'ambito' e 'testo' di 2 frasi):
   - Punto 1: cosa ha guidato borse, indici e asset nella seduta (o nell'ultima chiusura se weekend) usando anche i dati numerici forniti sopra.
   - Punto 2: quadro macroeconomico, tassi BCE/Fed, rendimenti e politica economica.
   - Punto 3: temi chiave e driver da monitorare nelle prossime sedute (o alla riapertura dei mercati).
2. "riepilogo_settimana": {weekend_instruction}
3. "notizie": rimuovi duplicati e cronaca minore; seleziona fino a {MAX_OUTPUT_NEWS} notizie rilevanti negli ambiti:
   - Economia
   - Tassi & Politica Monetaria
   - Operazioni Aziendali
   - Politica Essenziale
   Per ciascuna scrivi un riassunto chiaro in 1-2 frasi in italiano, mantenendo esattamente il "link" originale
   e indicando in "id_fonte" l'id della notizia in ingresso.
   RECENZA: ogni notizia in ingresso ha una "data". Privilegia le notizie degli ultimi {giorni_recenti} giorni.
   Includi una notizia più vecchia SOLO se è ancora molto rilevante oggi (es. una decisione di politica monetaria,
   una manovra, un'operazione societaria in corso) e in quel caso imposta "importante": true; altrimenti false.
   Le notizie più vecchie di {giorni_recenti} giorni con "importante": false verranno scartate.
4. "operazioni_evidenza": estrai fino a 4 operazioni aziendali straordinarie di grande rilevanza
   (M&A, fusioni, acquisizioni, OPA, IPO, trimestrali fuori dalle attese o cambi ai vertici),
   preferendo le più recenti e indicando in "id_fonte" l'id della notizia in ingresso.
5. "appuntamenti_macro": estrai fino a 6 prossimi appuntamenti macroeconomici o riunioni di banche centrali
   che risultano imminenti dalle notizie. Non inventare date se non presenti nel testo.
6. "aspettative_mercato": sintetizza le attese e il consenso degli operatori su indici/azioni, tassi BCE/Fed e valute/materie prime.
7. "concetto_del_giorno": scegli un concetto tecnico di economia o finanza collegato alle notizie di oggi,
   spiegalo in modo chiaro e universitario in 3-4 righe e collegalo a un fatto del giorno.
Per quadro, aspettative e concetto basati sulle notizie usa quelle più recenti: non presentare come
attuali fatti di giorni fa.

Notizie in ingresso:
{json.dumps(_per_prompt(raw_news, now_utc), ensure_ascii=False)}
"""

    resp, stato, modello = _chiama_gemini(
        prompt,
        {
            "response_mime_type": "application/json",
            "response_schema": RisultatoAnalisiAI,
            "temperature": 0.25,
        },
        etichetta="Macro/Home",
        scadenza=scadenza,
    )
    if resp is None:
        return _fallback(stato)

    try:
        data = RisultatoAnalisiAI.model_validate_json(resp.text or "").model_dump()
    except Exception as exc:
        print(f"[Macro/Home] Risposta AI non valida: {exc}", flush=True)
        return _fallback("Risposta AI non valida")

    if not is_weekend:
        data["riepilogo_settimana"] = None
    data["notizie"] = _applica_date_e_filtra(data.get("notizie") or [], raw_news, giorni_recenti, now_utc)
    # Le operazioni non hanno 'importante': restano tutte (sono già entro il limite massimo), con la loro data
    data["operazioni_evidenza"] = _applica_date_e_filtra(
        [dict(o, importante=True) for o in data.get("operazioni_evidenza") or []],
        raw_news,
        giorni_recenti,
        now_utc,
    )
    for o in data["operazioni_evidenza"]:
        o.pop("importante", None)
    data["ai_ok"] = True
    data["stato_ai"] = "ok"
    data["modello_ai"] = modello
    return data

RSS_AI = [
    "https://news.google.com/rss/search?q=(intelligenza+artificiale+OR+OpenAI+OR+Google+Gemini+OR+Anthropic+OR+Claude+OR+LLM)+novit%C3%A0&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(artificial+intelligence+OR+AI+model+OR+NVIDIA+AI)+breakthrough+OR+release&hl=en-US&gl=US&ceid=US:en",
    "https://techcrunch.com/category/artificial-intelligence/feed/",
]

RSS_SCIENZA = [
    "https://news.google.com/rss/search?q=(ricerca+scientifica+OR+scoperta+OR+spazio+OR+ESA+OR+NASA+OR+fisica+OR+energia)+scienza&hl=it&gl=IT&ceid=IT:it",
    "https://www.ansa.it/canale_scienza_tecnica/notizie/scienzaetecnica_rss.xml",
    "https://www.sciencedaily.com/rss/top/science.xml",
]

RSS_AGRICOLTURA = [
    "https://news.google.com/rss/search?q=(viticoltura+OR+vigneto+OR+Colli+Berici+OR+Prosecco+OR+vino+Veneto)&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(agritech+OR+agricoltura+di+precisione+OR+fitosanitario+Veneto)&hl=it&gl=IT&ceid=IT:it",
]

RSS_ENERGIA = [
    "https://news.google.com/rss/search?q=(PUN+OR+PSV+OR+prezzo+elettricit%C3%A0+OR+prezzo+gas)+Italia&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(fotovoltaico+OR+agrivoltaico+OR+comunit%C3%A0+energetica+OR+Transizione+5.0)+Veneto+OR+Italia&hl=it&gl=IT&ceid=IT:it",
]

RSS_NORMATIVE = [
    "https://news.google.com/rss/search?q=(Agenzia+delle+Entrate+OR+regime+forfettario+OR+Legge+di+Bilancio+OR+IVA+agricola)&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(PAC+OR+IAP+OR+Coltivatore+Diretto+OR+riforma+fiscale)+agricoltura&hl=it&gl=IT&ceid=IT:it",
]

RSS_BANDI_VENETO = [
    "https://news.google.com/rss/search?q=(CSR+Veneto+OR+AVEPA+OR+bandi+agricoltura+Veneto+OR+SRD03+OR+SRD01)&hl=it&gl=IT&ceid=IT:it",
    "https://news.google.com/rss/search?q=(enoturismo+OR+agriturismo+OR+oleoturismo+OR+OCM+Vino)+bando+Veneto&hl=it&gl=IT&ceid=IT:it",
]

# ==============================================================================
# ANALISI SEZIONI TEMATICHE
# ==============================================================================

def _classifica_429(err: errors.APIError) -> tuple[str, float | None]:
    """
    Ritorna (tipo, retry_seconds):
      - "daily": quota giornaliera esaurita (nessun retry nello stesso run)
      - "transient": rate limit / burst temporaneo (retry con backoff/retryDelay)
    """
    msg = str(err)
    msg_low = msg.lower()

    # Cerca retryDelay in secondi (es. "retryDelay': '1484s'" o "retry in 24m...")
    retry_sec: float | None = None
    m_sec = re.search(r"retrydelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", msg_low)
    if m_sec:
        retry_sec = float(m_sec.group(1))
    else:
        m_min = re.search(r"retry in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg_low)
        if m_min:
            h = float(m_min.group(1) or 0)
            m = float(m_min.group(2) or 0)
            s = float(m_min.group(3) or 0)
            retry_sec = h * 3600 + m * 60 + s

    # Segnali espliciti di limite giornaliero
    explicit_daily = (
        "per day" in msg_low
        or "daily" in msg_low
        or "rpd" in msg_low
        or "requestsperday" in msg_low.replace(" ", "")
    )

    # Se il retry richiesto è > 2 ore (7200s), non ha senso riprovare in un workflow da 8-15 min
    if explicit_daily or (retry_sec is not None and retry_sec > 7200):
        return "daily", retry_sec

    return "transient", retry_sec


class _LimitatoreRichieste:
    """Distanzia l'avvio delle richieste (anche tra thread) per restare sotto il limite al minuto."""

    def __init__(self, richieste_al_minuto: int):
        self.intervallo = 60.0 / max(1, richieste_al_minuto) + 0.5
        self.prossimo = 0.0
        self.lock = threading.Lock()

    def attendi_turno(self, entro: float) -> bool:
        """Prenota il prossimo turno libero e attende; False se il turno cade oltre 'entro'."""
        with self.lock:
            turno = max(time.monotonic(), self.prossimo)
            if turno > entro:
                return False
            self.prossimo = turno + self.intervallo
        attesa = turno - time.monotonic()
        if attesa > 0:
            time.sleep(attesa)
        return True


# Un limitatore per modello: sul piano gratuito il limite di richieste al minuto è per modello
_limitatori_gemini = {m: _LimitatoreRichieste(GEMINI_RPM_LIMIT) for m in GEMINI_MODELS}

# Modelli che in questo run hanno dato 503, timeout o quota esaurita: le chiamate successive li saltano
_modelli_esclusi: dict[str, str] = {}
_modelli_lock = threading.Lock()


def _escludi_modello(modello: str, motivo: str) -> None:
    with _modelli_lock:
        if modello not in _modelli_esclusi:
            _modelli_esclusi[modello] = motivo
            print(f"[AI] {modello} escluso per il resto del run: {motivo}", flush=True)


def _chiama_gemini(prompt: str, config: dict, etichetta: str, scadenza: float):
    """
    Chiama Gemini provando i modelli di GEMINI_MODELS in ordine, senza mai sollevare eccezioni.
    - 503 / timeout / quota esaurita: il modello viene escluso per il resto del run e si passa al successivo
    - 429 temporaneo con attesa breve: un nuovo tentativo sullo stesso modello
    - altri errori API (richiesta rifiutata, modello inesistente...): si passa al modello successivo
    Rispetta la scadenza complessiva della fase AI (time.monotonic()).
    Ritorna (risposta, stato, modello): risposta è None se nessun modello ha risposto.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(f"[{etichetta}] GEMINI_API_KEY mancante: salto l'analisi AI.", flush=True)
        return None, "Chiave GEMINI_API_KEY mancante", None

    margine_sec = 15.0  # sotto questo tempo residuo non ha senso iniziare una chiamata
    esiti = []          # motivo del fallimento di ogni modello, per lo stato finale

    for modello in GEMINI_MODELS:
        if modello in _modelli_esclusi:
            esiti.append(f"{modello}: {_modelli_esclusi[modello]}")
            continue

        for tentativo in range(2):
            if scadenza - time.monotonic() < margine_sec:
                print(f"[{etichetta}] Tempo massimo per la fase AI esaurito, salto.", flush=True)
                return None, "Tempo massimo AI esaurito", None
            if not _limitatori_gemini[modello].attendi_turno(scadenza - margine_sec):
                print(f"[{etichetta}] Tempo massimo per la fase AI esaurito in attesa del turno, salto.", flush=True)
                return None, "Tempo massimo AI esaurito", None

            timeout_sec = min(GEMINI_TIMEOUT_SEC, scadenza - time.monotonic())
            t0 = time.monotonic()
            try:
                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)),
                )
                resp = client.models.generate_content(
                    model=modello,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config),
                )
                print(f"[{etichetta}] OK con {modello} in {time.monotonic() - t0:.1f}s", flush=True)
                return resp, "ok", modello

            except errors.APIError as e:
                durata = time.monotonic() - t0
                codice = getattr(e, "code", None)
                msg = str(e)
                print(f"[{etichetta}] {modello}: errore {codice} dopo {durata:.1f}s: {msg[:200]}", flush=True)

                if codice == 429:
                    tipo_429, retry_sec = _classifica_429(e)
                    if tipo_429 == "transient" and retry_sec is not None and retry_sec <= 30 and tentativo == 0:
                        time.sleep(max(2.0, retry_sec + 1.0))
                        continue
                    motivo = "quota giornaliera esaurita" if tipo_429 == "daily" else "limite di richieste (429)"
                    _escludi_modello(modello, motivo)
                elif codice in (500, 502, 503, 504) or "UNAVAILABLE" in msg:
                    motivo = f"sovraccarico ({codice})"
                    _escludi_modello(modello, motivo)
                else:
                    motivo = f"errore API {codice}"
                esiti.append(f"{modello}: {motivo}")
                break

            except Exception as exc:
                # Timeout di rete o connessione interrotta: il modello è troppo lento in questo momento
                durata = time.monotonic() - t0
                motivo = f"nessuna risposta in {durata:.0f}s" if durata >= timeout_sec - 1 else f"errore di rete ({type(exc).__name__})"
                print(f"[{etichetta}] {modello}: {motivo}: {str(exc)[:200]}", flush=True)
                _escludi_modello(modello, motivo)
                esiti.append(f"{modello}: {motivo}")
                break

    stato = "Nessun modello AI disponibile (" + "; ".join(esiti) + ")" if esiti else "Servizio AI non disponibile"
    print(f"[{etichetta}] Chiamata AI non riuscita: {stato}", flush=True)
    return None, stato, None


def _notizie_solo_rss(raw_news, giorni_recenti, now_utc, quante: int = 12) -> list[dict]:
    """Notizie RSS recenti senza elaborazione AI (titolo, fonte, data): si usano quando l'AI non risponde."""
    voci = [
        {
            "id_fonte": n["id"],
            "importante": False,
            "titolo": n["titolo"],
            "sintesi": n["estratto"],
            "categoria": None,
            "fonte": n["fonte"],
            "url": n["link"],
        }
        for n in raw_news
    ]
    return _applica_date_e_filtra(voci, raw_news, giorni_recenti, now_utc, campo_link="url")[:quante]


def analizza_sezione_tematica(raw_news, tema, categorie_ammesse, oggi_str, scadenza, now_utc, giorni_recenti):
    if not raw_news:
        return {
            "ai_ok": False,
            "stato_ai": "Nessuna notizia RSS raccolta",
            "quadro_giornata": f"Nessuna notizia rilevante raccolta oggi per {tema}.",
            "notizie": [],
        }

    elenco = "\n".join(
        f"- [{n['id']}] {n.get('titolo', '')} | Data: {_descrivi_eta(n.get('pubblicato_iso'), now_utc)} | Fonte: {n.get('fonte', '')} | URL: {n.get('link', '')}"
        for n in raw_news
    )
    cats_str = ", ".join(categorie_ammesse)

    prompt = f"""Oggi è {oggi_str}.
Sei un analista esperto in "{tema}". Analizza queste notizie grezze e restituisci SOLO un JSON valido (senza markdown o testo extra) con questa struttura esatta:
{{
  "quadro_giornata": "Sintesi chiara in 3 punti chiave (1. ... 2. ... 3. ...) basata solo sulle notizie fornite.",
  "notizie": [
    {{
      "id_fonte": "Numero tra parentesi quadre della notizia grezza di origine (intero)",
      "importante": "true SOLO se la notizia è più vecchia di {giorni_recenti} giorni ma ancora molto rilevante oggi, altrimenti false",
      "titolo": "Titolo in italiano chiaro e conciso",
      "sintesi": "Breve sintesi operativa di 1-2 frasi",
      "categoria": "Una sola tra: {cats_str}",
      "fonte": "Nome fonte",
      "url": "URL originale della notizia"
    }}
  ]
}}

Regole:
- Seleziona al massimo 12 notizie più rilevanti, evitando duplicati.
- RECENZA: privilegia le notizie degli ultimi {giorni_recenti} giorni (vedi "Data"). Includi una notizia più vecchia
  solo se ancora molto rilevante oggi (es. un bando ancora aperto, una norma in vigore, una scadenza imminente) e
  marcala "importante": true. Le notizie più vecchie con "importante": false verranno scartate.
- Il quadro_giornata deve basarsi sulle notizie più recenti: non presentare come attuali fatti di giorni fa.
- Usa solo gli URL originali presenti nell'elenco.
- Per bandi o normative, cita sempre codici intervento (es. SRD01, SRD03) o scadenze se presenti nel titolo.

Notizie grezze:
{elenco}
"""

    resp, stato, modello = _chiama_gemini(
        prompt,
        {"response_mime_type": "application/json"},
        etichetta=tema,
        scadenza=scadenza,
    )

    def _fallito(stato_ai: str, quadro: str) -> dict:
        return {
            "ai_ok": False,
            "stato_ai": stato_ai,
            "solo_rss": True,
            "quadro_giornata": quadro,
            "notizie": _notizie_solo_rss(raw_news, giorni_recenti, now_utc),
        }

    if resp is None:
        return _fallito(stato, f"{stato} per {tema}.")

    testo = (resp.text or "").strip()
    if testo.startswith("```"):
        testo = re.sub(r"^```(?:json)?\s*|\s*```$", "", testo, flags=re.DOTALL).strip()

    try:
        data = json.loads(testo)
    except Exception:
        return _fallito("Errore parsing AI", "Errore di parsing della risposta AI.")

    if not isinstance(data, dict):
        return _fallito("Risposta AI non valida", "Risposta AI non in formato oggetto.")
    if "notizie" not in data or not isinstance(data["notizie"], list):
        data["notizie"] = []
    for n in data["notizie"]:
        if isinstance(n, dict):
            try:
                n["id_fonte"] = int(n.get("id_fonte"))
            except (TypeError, ValueError):
                n["id_fonte"] = None
            imp = n.get("importante")
            n["importante"] = imp is True or (isinstance(imp, str) and imp.strip().lower() == "true")
    data["notizie"] = _applica_date_e_filtra(data["notizie"], raw_news, giorni_recenti, now_utc, campo_link="url")
    data["ai_ok"] = True
    data["stato_ai"] = "ok"
    data["modello_ai"] = modello
    return data


def carica_json_esistente(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# ==============================================================================
# 8. ESECUZIONE E SALVATAGGIO
# ==============================================================================

# (file, tema, feed RSS, categorie, giorni_recenti, giorni_max): vedi HOME_GIORNI_RECENTI per il significato
DAILY_JOBS = [
    ("data_ai.json", "Intelligenza Artificiale", RSS_AI, ["Modelli & Release", "Strumenti & App", "Hardware & Chip", "AI Act & Business"], 4, 14),
    ("data_scienza.json", "Scienza & Ricerca", RSS_SCIENZA, ["Spazio & Astronomia", "Energia & Clima", "Medicina & Biotech", "Fisica & Tecnologie"], 4, 14),
    ("data_agricoltura.json", "Agricoltura & Viticoltura", RSS_AGRICOLTURA, ["Viticoltura & Vino", "Fitofarmaci & Difesa", "Mercati Agricoli", "Agritech"], 4, 14),
    ("data_energia.json", "Energia, Fotovoltaico & Agrivoltaico", RSS_ENERGIA, ["Prezzi PUN/PSV", "Fotovoltaico", "Agrivoltaico", "Incentivi & CER"], 4, 14),
]

# Le sezioni settimanali hanno finestre più ampie: un bando o una norma restano utili per settimane
WEEKLY_JOBS = [
    ("data_normative.json", "Normative & Fisco", RSS_NORMATIVE, ["Regime Forfettario", "IVA & Fisco Agricolo", "PAC & IAP", "Circolari AdE"], 21, 60),
    ("data_bandi.json", "Bandi & Incentivi Veneto", RSS_BANDI_VENETO, ["CSR Veneto", "Agriturismo & Enoturismo", "AVEPA & SRD", "OCM Vino"], 21, 60),
]

NEWS_AI_VUOTO = {
    "quadro_punti": [],
    "riepilogo_settimana": None,
    "notizie": [],
    "operazioni_evidenza": [],
    "appuntamenti_macro": [],
    "aspettative_mercato": {},
    "concetto_del_giorno": {},
}


def _gruppo_aggiornato(nome, nuovi, precedenti, prev_info, now_utc, validi, totali, riferito_a, **extra):
    """
    Decide quali dati salvare per un gruppo (meteo, tassi, indici, watchlist) e con quale orario.
    Ritorna (dati, info) dove info = {scaricato_alle, riferito_a, stato, ...}.
    stato: "ok" (tutto scaricato), "parziale" (alcuni elementi mancanti), "errore" (nulla scaricato).
    """
    if validi == 0 and precedenti and prev_info:
        print(f"[{nome}] Download non riuscito: mantengo i dati del {prev_info.get('scaricato_alle')}", flush=True)
        return precedenti, {**prev_info, "stato": "errore"}

    info = {
        "scaricato_alle": now_utc.isoformat() if validi else None,
        "riferito_a": riferito_a,
        "stato": "ok" if validi >= totali else ("parziale" if validi else "errore"),
        **extra,
    }
    return nuovi, info


def _risultato(future, default, etichetta: str):
    """Legge il risultato di un download; in caso di errore restituisce il valore di riserva."""
    try:
        return future.result()
    except Exception as exc:
        print(f"[Download] {etichetta} non riuscito: {exc}", flush=True)
        return default


def _ultimo_successo_ai_tema(dati: dict | None) -> str | None:
    """Ultima analisi AI riuscita di un file tematico (i file creati prima di 'ai_aggiornato_alle' usano aggiornato_alle)."""
    if not dati:
        return None
    if "ai_aggiornato_alle" in dati:
        return dati["ai_aggiornato_alle"]
    return dati.get("aggiornato_alle") if dati.get("ai_ok") else None


def _prima_di(iso: str | None, soglia: datetime) -> bool:
    """True se l'istante 'iso' manca o è precedente alla soglia."""
    if not iso:
        return True
    try:
        return datetime.fromisoformat(iso) < soglia
    except ValueError:
        return True


def _soglie_auto(now_rome: datetime) -> tuple[datetime, datetime]:
    """
    Soglie della modalità 'auto' (ora di Roma):
    - giornaliera: le 06:00 di oggi (o di ieri, prima delle 06:00)
    - settimanale: le 06:00 dell'ultimo lunedì
    Un'analisi AI precedente alla soglia è "scaduta" e va rifatta.
    """
    oggi_6 = now_rome.replace(hour=AUTO_ORA_AI, minute=0, second=0, microsecond=0)
    giornaliera = oggi_6 if now_rome >= oggi_6 else oggi_6 - timedelta(days=1)
    lunedi_6 = oggi_6 - timedelta(days=now_rome.weekday())
    settimanale = lunedi_6 if now_rome >= lunedi_6 else lunedi_6 - timedelta(days=7)
    return giornaliera, settimanale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["auto", "fast", "daily", "weekly", "all"], default="all",
        help="auto: dati di mercato sempre, analisi AI solo per le sezioni con analisi scaduta o fallita",
    )
    args = parser.parse_args()
    mode = args.mode

    inizio = time.monotonic()
    scadenza_ai = inizio + AI_BUDGET_SEC

    now_utc = datetime.now(timezone.utc)
    now_rome = now_utc.astimezone(ZoneInfo(TIMEZONE))
    oggi_str = now_rome.strftime("%Y-%m-%d")
    aggiornato_roma_str = now_rome.strftime("%d/%m/%Y %H:%M")

    giorni_it = ["Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì", "Sabato", "Domenica"]
    weekday_idx = now_rome.weekday()
    giorno_settimana_it = giorni_it[weekday_idx]
    is_weekend = weekday_idx in (5, 6)

    esegui_home = mode in ("auto", "fast", "daily", "all")
    usa_ai_home = mode in ("daily", "all")
    jobs_tematici = []
    if mode in ("daily", "all"):
        jobs_tematici += DAILY_JOBS
    if mode in ("weekly", "all"):
        jobs_tematici += WEEKLY_JOBS

    if mode == "auto":
        # Gli orari dei cron di GitHub non sono affidabili (ritardi di ore, run saltati):
        # si decide guardando quando è riuscita l'ultima analisi AI di ogni sezione.
        soglia_g, soglia_s = _soglie_auto(now_rome)
        usa_ai_home = _prima_di((carica_json_esistente("data.json") or {}).get("news_ai_aggiornato_alle"), soglia_g)
        for job in DAILY_JOBS:
            if _prima_di(_ultimo_successo_ai_tema(carica_json_esistente(job[0])), soglia_g):
                jobs_tematici.append(job)
        for job in WEEKLY_JOBS:
            if _prima_di(_ultimo_successo_ai_tema(carica_json_esistente(job[0])), soglia_s):
                jobs_tematici.append(job)
        print(
            f"[auto] AI home: {'sì' if usa_ai_home else 'no'} | sezioni da aggiornare: "
            f"{', '.join(j[0] for j in jobs_tematici) or 'nessuna'}",
            flush=True,
        )

    print(f"Avvio build_dashboard.py | mode={mode} | modelli={', '.join(GEMINI_MODELS)}", flush=True)

    # --------------------------------------------------------------------------
    # FASE 1: download di tutti i dati in parallelo (nessuna dipendenza dall'AI)
    # --------------------------------------------------------------------------
    with ThreadPoolExecutor(max_workers=8) as ex:
        fut_meteo = fut_tassi = fut_indici = fut_watchlist = fut_rss_home = None
        if esegui_home:
            fut_meteo = ex.submit(fetch_meteo, ALONTE_LAT, ALONTE_LON, TIMEZONE)
            fut_tassi = ex.submit(fetch_tassi_e_reali, FRED_RATES_SERIES, FRED_INFLATION_SERIES)
            fut_indici = ex.submit(fetch_market_indices, MARKET_INDICES)
            fut_watchlist = ex.submit(fetch_watchlist, WATCHLIST_TICKERS)
        if usa_ai_home:
            fut_rss_home = ex.submit(fetch_rss_news, RSS_FEEDS, MAX_RAW_ITEMS, HOME_GIORNI_MAX, now_utc)
        fut_rss_temi = {
            filename: ex.submit(fetch_rss_news, feeds, 35, g_max, now_utc)
            for filename, _, feeds, _, _, g_max in jobs_tematici
        }

        if esegui_home:
            meteo = _risultato(fut_meteo, {"localita": "Alonte (VI)", "errore": "Errore recupero meteo", "attuale": None, "previsioni_5_giorni": []}, "Meteo")
            tassi = _risultato(fut_tassi, {"elenco": [], "spread_btp_bund_bps": None, "tassi_reali": []}, "Tassi FRED")
            indici = _risultato(fut_indici, [], "Indici")
            watchlist = _risultato(fut_watchlist, [], "Watchlist")
        raw_news_home = _risultato(fut_rss_home, [], "RSS home") if fut_rss_home else []
        raw_temi = {filename: _risultato(f, [], f"RSS {filename}") for filename, f in fut_rss_temi.items()}

    print(f"Download completati in {time.monotonic() - inizio:.1f}s", flush=True)

    # --------------------------------------------------------------------------
    # FASE 2: salvataggio immediato di data.json (con il news_ai precedente)
    # così mercati, tassi e meteo sono salvati qualunque cosa succeda all'AI
    # --------------------------------------------------------------------------
    if esegui_home:
        prev_data = carica_json_esistente("data.json") or {}
        prev_agg = prev_data.get("aggiornamenti") or {}
        aggiornamenti = {}

        # Per ogni gruppo: se il download è fallito del tutto, si tengono i dati e l'orario
        # del run precedente, con stato "errore", così la pagina non mostra dati vecchi come freschi.
        meteo, aggiornamenti["meteo"] = _gruppo_aggiornato(
            "meteo", meteo, prev_data.get("meteo"), prev_agg.get("meteo"), now_utc,
            validi=1 if (meteo.get("attuale") or {}).get("temperatura_c") is not None else 0, totali=1,
            riferito_a=meteo.get("rilevato_alle"),
        )
        tassi, aggiornamenti["tassi"] = _gruppo_aggiornato(
            "tassi", tassi, prev_data.get("tassi"), prev_agg.get("tassi"), now_utc,
            validi=sum(1 for r in tassi.get("elenco", []) if r.get("valore_pct") is not None),
            totali=len(FRED_RATES_SERIES),
            riferito_a=max((r["data_rilevazione"] for r in tassi.get("elenco", []) if r.get("data_rilevazione")), default=None),
        )
        indici, aggiornamenti["indici"] = _gruppo_aggiornato(
            "indici", indici, prev_data.get("indici"), prev_agg.get("indici"), now_utc,
            validi=sum(1 for i in indici if i.get("prezzo") is not None),
            totali=len(MARKET_INDICES),
            riferito_a=max((i["quotazione_alle"] for i in indici if i.get("quotazione_alle")), default=None),
            mercato_aperto=any(i.get("mercato_aperto") for i in indici),
        )
        watchlist, aggiornamenti["watchlist"] = _gruppo_aggiornato(
            "watchlist", watchlist, prev_data.get("watchlist"), prev_agg.get("watchlist"), now_utc,
            validi=sum(1 for w in watchlist if w.get("prezzo") is not None),
            totali=len(WATCHLIST_TICKERS),
            riferito_a=max((w["quotazione_alle"] for w in watchlist if w.get("quotazione_alle")), default=None),
        )

        output = {
            "aggiornato_alle": now_utc.isoformat(),
            "aggiornato_roma": aggiornato_roma_str,
            "aggiornamenti": aggiornamenti,
            # news_ai_aggiornato_*: ultima analisi AI riuscita; news_ai_ultimo_*: ultimo tentativo, anche fallito
            "news_ai_aggiornato_alle": prev_data.get("news_ai_aggiornato_alle"),
            "news_ai_aggiornato_roma": prev_data.get("news_ai_aggiornato_roma"),
            "news_ai_ultimo_tentativo_alle": prev_data.get("news_ai_ultimo_tentativo_alle"),
            "news_ai_ultimo_esito": prev_data.get("news_ai_ultimo_esito"),
            "news_ai_modello": prev_data.get("news_ai_modello"),
            "giorno_settimana": giorno_settimana_it,
            "is_weekend": is_weekend,
            "soglia_alert_pct": ALERT_THRESHOLD_PCT,
            "meteo": meteo,
            "tassi": tassi,
            "indici": indici,
            "watchlist": watchlist,
            "news_ai": prev_data.get("news_ai") or NEWS_AI_VUOTO,
        }
        _scrivi_json("data.json", output)
        print(f"Aggiornato data.json con mercati, tassi e meteo (mode={mode})", flush=True)

    # --------------------------------------------------------------------------
    # FASE 3: analisi AI (in parallelo, con tempo massimo complessivo).
    # Qualsiasi errore qui non tocca i dati già salvati.
    # --------------------------------------------------------------------------
    if not usa_ai_home and not jobs_tematici:
        print(f"Completato in {time.monotonic() - inizio:.1f}s (nessuna chiamata AI in mode={mode})", flush=True)
        return

    def job_home():
        market_context = build_market_context_summary(indici, tassi, watchlist)
        return analizza_con_gemini(
            raw_news=raw_news_home,
            oggi_str=oggi_str,
            giorno_settimana_it=giorno_settimana_it,
            is_weekend=is_weekend,
            market_context=market_context,
            scadenza=scadenza_ai,
            now_utc=now_utc,
        )

    def job_tema(filename, tema, cats, g_recenti):
        print(f"[AI][{tema}] Analisi Gemini ({len(raw_temi[filename])} notizie)...", flush=True)
        return analizza_sezione_tematica(
            raw_temi[filename], tema=tema, categorie_ammesse=cats, oggi_str=oggi_str,
            scadenza=scadenza_ai, now_utc=now_utc, giorni_recenti=g_recenti,
        )

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_AI) as ex:
        fut_home = ex.submit(job_home) if usa_ai_home else None
        fut_temi = [
            (filename, tema, ex.submit(job_tema, filename, tema, cats, g_recenti))
            for filename, tema, _, cats, g_recenti, _ in jobs_tematici
        ]

        # Home: aggiorna news_ai solo se la nuova analisi è valida (o se non c'era nulla prima)
        if fut_home is not None:
            nuovo_ai = _risultato(fut_home, {"ai_ok": False, "stato_ai": "Errore interno analisi AI"}, "Analisi AI home")
            output["news_ai_ultimo_tentativo_alle"] = now_utc.isoformat()
            output["news_ai_ultimo_esito"] = nuovo_ai.get("stato_ai", "n/d")
            if nuovo_ai.get("ai_ok"):
                output["news_ai"] = {**nuovo_ai, "notizie_aggiornate_alle": now_utc.isoformat()}
                output["news_ai_aggiornato_alle"] = now_utc.isoformat()
                output["news_ai_aggiornato_roma"] = aggiornato_roma_str
                output["news_ai_modello"] = nuovo_ai.get("modello_ai")
                print(f"Aggiornato news_ai di data.json (modello: {nuovo_ai.get('modello_ai')})", flush=True)
            else:
                # Sintesi, aspettative e concetto restano quelli dell'ultima analisi riuscita,
                # ma l'elenco notizie viene rinnovato con le notizie RSS recenti (senza riassunto AI)
                base = prev_data["news_ai"] if (prev_data.get("news_ai") or {}).get("quadro_punti") else nuovo_ai
                news_ai = dict(base or NEWS_AI_VUOTO)
                if nuovo_ai.get("notizie"):
                    news_ai["notizie"] = nuovo_ai["notizie"]
                    news_ai["solo_rss"] = True
                    news_ai["notizie_aggiornate_alle"] = now_utc.isoformat()
                output["news_ai"] = news_ai
                print(
                    f"Analisi AI home non riuscita ({nuovo_ai.get('stato_ai', 'n/d')}): sintesi del "
                    f"{output['news_ai_aggiornato_roma'] or 'n/d'}, {len(nuovo_ai.get('notizie') or [])} notizie RSS recenti",
                    flush=True,
                )
            _scrivi_json("data.json", output)

        # Sezioni tematiche: ognuna indipendente dalle altre
        for filename, tema, fut in fut_temi:
            dati = _risultato(fut, {"ai_ok": False, "stato_ai": "Errore interno analisi AI", "quadro_giornata": "", "notizie": []}, f"Analisi AI {tema}")
            prev = carica_json_esistente(filename)
            # aggiornato_alle: ultimo rinnovo delle notizie; ai_aggiornato_alle: ultima analisi AI riuscita;
            # ai_ultimo_tentativo_alle + stato_ai: esito dell'ultimo tentativo
            stato_run = {"ai_ultimo_tentativo_alle": now_utc.isoformat(), "stato_ai": dati.get("stato_ai"), "ai_ok": bool(dati.get("ai_ok"))}
            if dati.get("ai_ok") or prev is None:
                payload = {
                    "aggiornato_alle": now_utc.isoformat(),
                    "aggiornato_roma": aggiornato_roma_str,
                    "tema": tema,
                    "solo_rss": False,
                    **dati,
                    "ai_aggiornato_alle": now_utc.isoformat() if dati.get("ai_ok") else None,
                    **stato_run,
                }
                print(f"Aggiornato {filename} (stato AI: {dati.get('stato_ai')})", flush=True)
            else:
                payload = {**prev, "ai_aggiornato_alle": _ultimo_successo_ai_tema(prev), **stato_run}
                if dati.get("notizie"):
                    payload.update(
                        notizie=dati["notizie"], solo_rss=True,
                        aggiornato_alle=now_utc.isoformat(), aggiornato_roma=aggiornato_roma_str,
                    )
                print(
                    f"{filename}: analisi AI non riuscita ({dati.get('stato_ai', 'n/d')}), quadro del "
                    f"{prev.get('aggiornato_roma', 'n/d')}, {len(dati.get('notizie') or [])} notizie RSS recenti",
                    flush=True,
                )
            _scrivi_json(filename, payload)

    print(f"Completato in {time.monotonic() - inizio:.1f}s", flush=True)


if __name__ == "__main__":
    main()
````

### 3.3 `index.html`

````html
<!DOCTYPE html>
<html lang="it" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Macro, Tassi &amp; Mercati — Dashboard</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            slatebg: '#0b1120',
            cardbg: '#111827',
            bordercard: '#1f2937'
          }
        }
      }
    };
  </script>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    .card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .ts-badge {
      display: inline-flex;
      align-items: center;
      font-size: 0.75rem;
      color: #cbd5e1;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid #334155;
      border-radius: 999px;
      padding: 2px 10px;
      white-space: nowrap;
    }
    /* Dato non aggiornato da più del previsto o scaricato solo in parte */
    .ts-badge.ts-warn {
      color: #fcd34d;
      border-color: rgba(217, 119, 6, 0.6);
      background: rgba(69, 26, 3, 0.6);
    }
    /* Ultimo download non riuscito: si vedono i dati del run precedente */
    .ts-badge.ts-err {
      color: #fda4af;
      border-color: rgba(225, 29, 72, 0.6);
      background: rgba(76, 5, 25, 0.6);
    }
    /* Barra "Stato dati": una pillola per gruppo con semaforo verde / ambra / rosso */
    .st-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.7rem;
      color: #cbd5e1;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid #334155;
      border-radius: 999px;
      padding: 2px 9px 2px 7px;
      white-space: nowrap;
      cursor: pointer;
    }
    .st-pill:hover { border-color: #64748b; }
    .st-pill::before {
      content: '';
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #64748b;
    }
    .st-pill.st-ok::before { background: #34d399; }
    .st-pill.st-warn { color: #fcd34d; border-color: rgba(217, 119, 6, 0.6); }
    .st-pill.st-warn::before { background: #f59e0b; }
    .st-pill.st-err { color: #fda4af; border-color: rgba(225, 29, 72, 0.6); }
    .st-pill.st-err::before { background: #f43f5e; }
    /* Nastro sopra i contenuti AI non aggiornati: chi legge capisce che non sono di oggi */
    .stale-ribbon {
      font-size: 0.75rem;
      line-height: 1.35;
      color: #fde68a;
      background: repeating-linear-gradient(135deg, rgba(120, 53, 15, 0.55) 0 12px, rgba(69, 26, 3, 0.55) 12px 24px);
      border: 1px solid rgba(217, 119, 6, 0.55);
      border-radius: 10px;
      padding: 6px 10px;
      margin-bottom: 12px;
    }
    .stale-ribbon strong { color: #fcd34d; letter-spacing: 0.04em; }
    .stale-ribbon.ribbon-err { color: #fecdd3; border-color: rgba(225, 29, 72, 0.55); background: repeating-linear-gradient(135deg, rgba(76, 5, 25, 0.6) 0 12px, rgba(40, 4, 15, 0.6) 12px 24px); }
    .stale-ribbon.ribbon-err strong { color: #fda4af; }
    .ai-stale-content { opacity: 0.72; }
    /* Notizia più vecchia della finestra di recenza: resta visibile ma in secondo piano */
    article.news-old { opacity: 0.5; }
    article.news-old:hover { opacity: 0.85; }
    /* Watchlist: tabella scorrevole in orizzontale con la colonna Asset bloccata a sinistra.
       La cella bloccata ha sfondo opaco (colore della card + colore della riga) per coprire le colonne che scorrono sotto. */
    .wl-sticky {
      position: sticky;
      left: 0;
      z-index: 1;
      background: #111827;
      box-shadow: 6px 0 6px -6px rgba(0, 0, 0, 0.7);
    }
    tr.wl-row:hover .wl-sticky { background: linear-gradient(rgba(30, 41, 59, 0.4), rgba(30, 41, 59, 0.4)), #111827; }
    tr.wl-sel .wl-sticky, tr.wl-sel:hover .wl-sticky { background: linear-gradient(rgba(8, 47, 73, 0.4), rgba(8, 47, 73, 0.4)), #111827; }
  </style>
</head>
<body class="bg-slatebg text-slate-100 min-h-screen antialiased">

  <!-- HEADER -->
  <header class="border-b border-bordercard bg-cardbg/80 backdrop-blur sticky top-0 z-20">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
      <div>
        <h1 class="text-xl sm:text-2xl font-bold tracking-tight text-white">
          Dashboard Macro, Tassi &amp; Mercati
        </h1>
        <div class="flex flex-wrap items-center gap-2 mt-1">
          <span id="ts-globale" class="ts-badge" title="Ultima esecuzione dello script di aggiornamento (non significa che tutti i dati siano nuovi: vedi Stato dati)">Ultimo controllo: —</span>
          <p id="last-update" class="text-xs text-slate-400">
            In attesa dei dati...
          </p>
        </div>
      </div>


    </div>

    <nav aria-label="Sezioni dashboard" class="max-w-7xl mx-auto px-4 sm:px-6 pb-3 flex flex-wrap items-center gap-2 text-xs">
      <button type="button" data-tab="macro" class="page-tab-btn px-3 py-1.5 rounded-lg bg-sky-600 text-white font-medium cursor-pointer">Macro</button>
      <button type="button" data-tab="ai" class="page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer">AI</button>
      <button type="button" data-tab="scienza" class="page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer">Scienza</button>
      <button type="button" data-tab="agricoltura" class="page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer">Agricoltura</button>
      <button type="button" data-tab="energia" class="page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer">Energia</button>
      <button type="button" data-tab="normative" class="page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer">Normative</button>
      <button type="button" data-tab="bandi" class="page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer">Bandi Veneto</button>
    </nav>
  </header>

  <!-- STATO DATI: semaforo per ogni gruppo di dati (clic per aprire la sezione) -->
  <div class="max-w-7xl mx-auto px-4 sm:px-6 pt-4 flex flex-wrap items-center gap-1.5">
    <span class="text-[11px] uppercase tracking-wider text-slate-500 font-semibold mr-1">Stato dati</span>
    <div id="stato-dati" class="flex flex-wrap items-center gap-1.5"></div>
    <span class="text-[10px] text-slate-500 ml-1" title="Verde: aggiornato. Ambra: più vecchio del previsto. Rosso: ultimo aggiornamento non riuscito, si vedono i dati precedenti.">● verde aggiornato · ambra vecchio · rosso non riuscito</span>
  </div>

  <main class="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">

    <!-- BANNER ERRORE / AVVISO -->
    <div id="alert-box" class="hidden rounded-xl border border-amber-500/40 bg-amber-950/40 text-amber-200 px-4 py-3 text-sm"></div>

    <!-- VISTA SEZIONE TEMATICA (AI, SCIENZA, AGRICOLTURA, ENERGIA, NORMATIVE, BANDI) -->
    <section id="tab-topic-view" class="hidden space-y-6">
      <div class="rounded-2xl bg-cardbg border border-bordercard p-5 space-y-4">
        <div class="card-header">
          <div>
            <span class="text-xs uppercase tracking-wider text-sky-400 font-semibold">Sezione Tematica</span>
            <h2 id="topic-title" class="text-xl font-bold text-white mt-0.5">—</h2>
          </div>
          <div class="flex items-center gap-2">
            <span id="topic-ts" class="ts-badge">Aggiornato: —</span>
            <span id="topic-status" class="ts-badge">—</span>
          </div>
        </div>

        <div id="topic-ribbon" class="stale-ribbon hidden"></div>
        <div id="topic-summary-box" class="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
          <h3 class="text-xs uppercase tracking-wider text-emerald-400 font-semibold mb-1.5">Quadro della Giornata</h3>
          <p id="topic-summary" class="text-sm text-slate-200 leading-relaxed whitespace-pre-line">Caricamento...</p>
        </div>

        <div id="topic-news-ribbon" class="stale-ribbon hidden"></div>
        <div id="topic-filters" class="flex flex-wrap gap-2"></div>

        <div id="topic-news-grid" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4"></div>
      </div>
    </section>

    <!-- VISTA MACRO (HOME) -->
    <div id="tab-macro-view" class="space-y-6">

      <!-- STRISCIA INDICI PRINCIPALI & VIX -->
      <section aria-label="Indici principali e volatilità">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
          <span class="text-xs uppercase tracking-wider text-sky-400 font-semibold">Indici &amp; Volatilità</span>
          <span id="ts-indici" class="ts-badge">Indici: —</span>
        </div>
        <div id="indices-strip" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3"></div>
      </section>

      <!-- FASCIA 1: METEO + SINTESI AI -->
      <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-5 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between">
          <div>
            <div class="flex items-center justify-between gap-2 mb-3">
              <div>
                <span class="text-xs uppercase tracking-wider text-sky-400 font-semibold">Meteo Locale</span>
                <h2 id="meteo-location" class="text-lg font-semibold text-white">Alonte (VI)</h2>
                <div class="mt-1">
                  <span id="ts-meteo" class="ts-badge">Meteo: —</span>
                </div>
              </div>
              <span class="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-300 border border-slate-700">Open-Meteo</span>
            </div>

            <div class="flex items-baseline gap-4 my-3">
              <span id="meteo-temp" class="text-4xl font-bold text-white">--°C</span>
              <div class="text-xs text-slate-400 space-y-0.5">
                <p id="meteo-feels">Percepita: --°C</p>
                <p id="meteo-humidity-wind">Umidità: --% · Vento: -- km/h</p>
              </div>
            </div>
          </div>

          <div id="meteo-forecast" class="grid grid-cols-5 gap-2 pt-3 border-t border-bordercard text-center text-xs"></div>
        </div>

        <div class="lg:col-span-7 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between">
          <div>
            <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
              <span class="text-xs uppercase tracking-wider text-emerald-400 font-semibold">Briefing AI</span>
              <div class="flex items-center gap-2">
                <span id="ts-ai" class="ts-badge">Sintesi AI: —</span>
                <span id="news-count-badge" class="text-xs text-slate-400">0 notizie selezionate</span>
              </div>
            </div>
            <h2 class="text-lg font-semibold text-white mb-2">Quadro della Giornata</h2>
            <div class="stale-ribbon hidden" data-stale="home"></div>
            <div id="ai-summary" class="text-sm sm:text-base text-slate-300 leading-relaxed space-y-2">
              Caricamento sintesi...
            </div>
          </div>

          <div class="mt-4 pt-3 border-t border-bordercard flex flex-wrap items-center gap-2 text-xs">
            <span class="text-slate-400 font-medium">Fonti ufficiali:</span>
            <a href="https://www.ecb.europa.eu/" target="_blank" rel="noopener noreferrer" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 transition">BCE</a>
            <a href="https://www.federalreserve.gov/" target="_blank" rel="noopener noreferrer" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 transition">Federal Reserve</a>
            <a href="https://www.bancaditalia.it/" target="_blank" rel="noopener noreferrer" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 transition">Banca d'Italia</a>
            <a href="https://ec.europa.eu/eurostat" target="_blank" rel="noopener noreferrer" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 transition">Eurostat</a>
            <a href="https://www.borsaitaliana.it/" target="_blank" rel="noopener noreferrer" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 transition">Borsa Italiana</a>
            <a href="https://fred.stlouisfed.org/" target="_blank" rel="noopener noreferrer" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 transition">FRED Data</a>
          </div>
        </div>
      </section>

      <!-- RIEPILOGO SETTIMANALE WEEKEND -->
      <section id="weekend-summary-section" class="hidden rounded-2xl bg-gradient-to-br from-slate-900 via-cardbg to-sky-950/30 border border-sky-800/50 p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span class="text-xs uppercase tracking-wider text-sky-400 font-semibold">Speciale Weekend · Bilancio Settimanale</span>
            <h2 id="weekend-title" class="text-lg sm:text-xl font-bold text-white mt-0.5">Bilancio della Settimana</h2>
          </div>
          <span class="text-xs px-2.5 py-1 rounded-full bg-sky-950/80 text-sky-300 border border-sky-700/60">Mercati chiusi</span>
        </div>
        <ul id="weekend-points" class="space-y-2 text-sm text-slate-200 list-disc list-inside"></ul>
        <div class="pt-3 border-t border-slate-800">
          <h3 class="text-xs uppercase tracking-wider text-emerald-400 font-semibold mb-1">Bilancio Mercati</h3>
          <p id="weekend-markets" class="text-sm text-slate-300 leading-relaxed">—</p>
        </div>
      </section>

      <!-- FASCIA 2: TASSI + APPUNTAMENTI MACRO -->
      <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-7 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between space-y-4">
          <div>
            <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <span class="text-xs uppercase tracking-wider text-indigo-400 font-semibold">Politica Monetaria &amp; Obbligazioni</span>
                <h2 class="text-lg font-semibold text-white">Tassi di Riferimento e Rendimenti</h2>
                <div class="mt-1">
                  <span id="ts-tassi" class="ts-badge">Tassi: —</span>
                </div>
              </div>
              <div id="spread-badge" class="px-3 py-1 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-300">
                Spread BTP-Bund: <strong class="text-white">-- pb</strong>
              </div>
            </div>
            <div id="rates-grid" class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3"></div>
          </div>

          <div class="pt-3 border-t border-bordercard">
            <h3 class="text-xs uppercase tracking-wider text-teal-400 font-semibold mb-2.5">
              Tasso di Interesse Reale Stimato (Nominale − Inflazione YoY)
            </h3>
            <div id="real-rates-grid" class="grid grid-cols-1 sm:grid-cols-2 gap-3"></div>
          </div>
        </div>

        <div class="lg:col-span-5 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between">
          <div>
            <div class="flex items-center justify-between mb-4">
              <div>
                <span class="text-xs uppercase tracking-wider text-rose-400 font-semibold">Market Movers</span>
                <h2 class="text-lg font-semibold text-white">Prossimi Appuntamenti Macro</h2>
              </div>
              <span id="macro-events-count" class="text-xs text-slate-400">0 eventi</span>
            </div>
            <div class="stale-ribbon hidden" data-stale="home"></div>
            <div id="macro-events-list" class="space-y-3"></div>
          </div>
        </div>
      </section>

      <!-- FASCIA 3: WATCHLIST + GRAFICO -->
      <section class="rounded-2xl bg-cardbg border border-bordercard p-5 space-y-5">
        <div class="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <span class="text-xs uppercase tracking-wider text-amber-400 font-semibold">Mercati &amp; Asset</span>
            <h2 class="text-lg font-semibold text-white">Watchlist Personale <span class="text-xs font-normal text-slate-400">(clicca su un asset per il grafico a 30 giorni)</span></h2>
            <div class="mt-1">
              <span id="ts-watchlist" class="ts-badge">Watchlist: —</span>
            </div>
          </div>
          <div class="flex flex-col sm:flex-row gap-2.5">
            <select id="category-filter" aria-label="Filtra categoria asset" class="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-200">
              <option value="TUTTE">Tutte le categorie</option>
              <option value="Azioni">Azioni</option>
              <option value="Valute">Valute</option>
              <option value="Materie Prime">Materie Prime</option>
            </select>
            <input id="asset-search" type="text" placeholder="Cerca asset o ticker..." class="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-200 placeholder-slate-500" />
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div class="lg:col-span-7 overflow-x-auto wl-scroll">
            <table class="w-full min-w-[640px] text-left border-collapse whitespace-nowrap">
              <thead>
                <tr class="border-b border-bordercard text-xs uppercase tracking-wider text-slate-400">
                  <th class="py-3 px-3 wl-sticky">Asset</th>
                  <th class="py-3 px-3">Categoria</th>
                  <th class="py-3 px-3 text-right">Prezzo</th>
                  <th class="py-3 px-3 text-right">Var. %</th>
                  <th class="py-3 px-3 text-right">Capitaliz.</th>
                  <th class="py-3 px-3 text-right">Range 52s</th>
                </tr>
              </thead>
              <tbody id="watchlist-body" class="divide-y divide-bordercard/70 text-sm"></tbody>
            </table>
          </div>

          <div class="lg:col-span-5 rounded-xl bg-slate-900/90 border border-slate-800 p-4">
            <div class="flex items-center justify-between mb-2">
              <div>
                <span class="text-[11px] uppercase tracking-wider text-sky-400 font-semibold">Storico 30 Giorni</span>
                <h3 id="chart-asset-title" class="text-base font-semibold text-white">Seleziona un asset</h3>
              </div>
              <span id="chart-asset-ticker" class="font-mono text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300">—</span>
            </div>
            <div class="relative h-56 w-full">
              <canvas id="asset-history-chart"></canvas>
            </div>
            <dl id="asset-details" class="mt-4 pt-3 border-t border-slate-800 grid grid-cols-3 gap-x-4 gap-y-2.5 text-xs"></dl>
          </div>
        </div>
      </section>

      <!-- FASCIA 4: ASPETTATIVE + CONCETTO -->
      <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div class="lg:col-span-8 rounded-2xl bg-cardbg border border-bordercard p-5">
          <div class="mb-4">
            <span class="text-xs uppercase tracking-wider text-cyan-400 font-semibold">Consensus &amp; Scenario AI</span>
            <h2 class="text-lg font-semibold text-white">Previsioni e Aspettative su Borse, Tassi e Valute</h2>
          </div>
          <div class="stale-ribbon hidden" data-stale="home"></div>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div class="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
              <h3 class="text-xs uppercase tracking-wider text-sky-400 font-semibold mb-2">Indici &amp; Azionario</h3>
              <p id="exp-indices" class="text-xs sm:text-sm text-slate-300 leading-relaxed">—</p>
            </div>
            <div class="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
              <h3 class="text-xs uppercase tracking-wider text-indigo-400 font-semibold mb-2">Tassi BCE &amp; Fed</h3>
              <p id="exp-rates" class="text-xs sm:text-sm text-slate-300 leading-relaxed">—</p>
            </div>
            <div class="rounded-xl bg-slate-900/80 border border-slate-800 p-4">
              <h3 class="text-xs uppercase tracking-wider text-amber-400 font-semibold mb-2">Valute &amp; Materie Prime</h3>
              <p id="exp-fx" class="text-xs sm:text-sm text-slate-300 leading-relaxed">—</p>
            </div>
          </div>
        </div>

        <div class="lg:col-span-4 rounded-2xl bg-gradient-to-br from-slate-900 to-indigo-950/40 border border-indigo-800/40 p-5 flex flex-col justify-between">
          <div>
            <span class="text-xs uppercase tracking-wider text-indigo-300 font-semibold">Angolo Studio · Glossario AI</span>
            <h2 id="concept-term" class="text-lg font-bold text-white mt-1 mb-2">Concetto del Giorno</h2>
            <p id="concept-explanation" class="text-xs sm:text-sm text-slate-200 leading-relaxed">Caricamento...</p>
          </div>
          <div class="mt-4 pt-3 border-t border-indigo-800/40">
            <p id="concept-link" class="text-xs text-indigo-200/90 italic">—</p>
          </div>
        </div>
      </section>

      <!-- FASCIA 5: OPERAZIONI -->
      <section class="rounded-2xl bg-cardbg border border-bordercard p-5">
        <div class="mb-4">
          <span class="text-xs uppercase tracking-wider text-orange-400 font-semibold">Finanza Straordinaria &amp; Corporate</span>
          <h2 class="text-lg font-semibold text-white">Operazioni Aziendali in Evidenza (M&amp;A, OPA, Trimestrali)</h2>
        </div>
        <div class="stale-ribbon hidden" data-stale="home"></div>
        <div id="deals-grid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4"></div>
      </section>

      <!-- FASCIA 6: RASSEGNA -->
      <section class="rounded-2xl bg-cardbg border border-bordercard p-5">
        <div class="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 mb-5">
          <div>
            <span class="text-xs uppercase tracking-wider text-purple-400 font-semibold">Rassegna Selezionata</span>
            <h2 class="text-lg font-semibold text-white">Notizie Economiche, Aziendali &amp; Politica</h2>
          </div>
          <div id="news-filters" class="flex flex-wrap gap-2">
            <button data-cat="TUTTE" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-600 text-white cursor-pointer">Tutte</button>
            <button data-cat="Economia" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">Economia</button>
            <button data-cat="Tassi & Politica Monetaria" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">Tassi &amp; Monetaria</button>
            <button data-cat="Operazioni Aziendali" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">Operazioni Aziendali</button>
            <button data-cat="Politica Essenziale" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">Politica Essenziale</button>
          </div>
        </div>
        <div id="home-news-ribbon" class="stale-ribbon hidden"></div>
        <div id="news-grid" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4"></div>
      </section>
    </div>

  </main>

  <script>
    const TOPIC_CONFIG = {
      ai: { label: 'Intelligenza Artificiale', short: 'AI', file: 'data_ai.json' },
      scienza: { label: 'Scienza & Ricerca', short: 'Scienza', file: 'data_scienza.json' },
      agricoltura: { label: 'Agricoltura & Viticoltura', short: 'Agricoltura', file: 'data_agricoltura.json' },
      energia: { label: 'Energia, Fotovoltaico & Agrivoltaico', short: 'Energia', file: 'data_energia.json' },
      normative: { label: 'Normative & Fisco', short: 'Normative', file: 'data_normative.json', settimanale: true },
      bandi: { label: 'Bandi & Incentivi Veneto', short: 'Bandi', file: 'data_bandi.json', settimanale: true }
    };

    // Soglie di freschezza (ore) e finestre di recenza delle notizie (giorni), allineate a build_dashboard.py
    const SOGLIE_ORE = { mercati: 2, ai: 26, settimanale: 8 * 24 };
    const GIORNI_RECENTI = { home: 2, giornaliera: 4, settimanale: 21 };

    let activeTab = 'macro';
    let dashboardData = null;
    let selectedNewsCategory = 'TUTTE';
    let selectedTicker = null;
    let historyChartInstance = null;
    const topicCache = {};
    let activeTopicCategory = 'TUTTE';

    const nf2 = new Intl.NumberFormat('it-IT', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    const nf4 = new Intl.NumberFormat('it-IT', { minimumFractionDigits: 2, maximumFractionDigits: 4 });

    function formatPrice(val) {
      if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
      const num = Number(val);
      return Math.abs(num) < 10 ? nf4.format(num) : nf2.format(num);
    }

    // Numeri grandi in forma compatta: 4.964 mld, 20,8 mln, 99.376
    function formatCompatto(val) {
      if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
      const n = Number(val), a = Math.abs(n);
      const fmt = (x) => new Intl.NumberFormat('it-IT', { maximumFractionDigits: x >= 100 ? 0 : 1 }).format(x);
      if (a >= 1e9) return `${fmt(n / 1e9)} mld`;
      if (a >= 1e6) return `${fmt(n / 1e6)} mln`;
      return new Intl.NumberFormat('it-IT', { maximumFractionDigits: 0 }).format(n);
    }

    function formatPctColorato(val) {
      if (val === null || val === undefined || Number.isNaN(Number(val))) return '<span class="text-slate-500">—</span>';
      const n = Number(val);
      const cls = n > 0 ? 'text-emerald-400' : n < 0 ? 'text-rose-400' : 'text-slate-300';
      return `<span class="${cls}">${n > 0 ? '+' : ''}${nf2.format(n)}%</span>`;
    }

    function formatDateShort(isoDate) {
      if (!isoDate) return '—';
      const d = new Date(isoDate + 'T00:00:00');
      if (Number.isNaN(d.getTime())) return isoDate;
      return d.toLocaleDateString('it-IT', { weekday: 'short', day: '2-digit', month: '2-digit' });
    }

    // ---------- Date e orari (sempre nel fuso di Roma) ----------
    const TZ = 'Europe/Rome';
    const SOLO_DATA = /^\d{4}-\d{2}-\d{2}$/;

    function toDate(val) {
      if (!val) return null;
      const d = new Date(SOLO_DATA.test(val) ? `${val}T12:00:00Z` : val);
      return Number.isNaN(d.getTime()) ? null : d;
    }

    function giornoRoma(d) {
      return d.toLocaleDateString('en-CA', { timeZone: TZ }); // YYYY-MM-DD
    }

    function oraRoma(d) {
      return d.toLocaleTimeString('it-IT', { timeZone: TZ, hour: '2-digit', minute: '2-digit' });
    }

    // "oggi 09:15", "ieri 18:40", "3 gg fa (19/12)", "12 nov 2026"
    function fmtRel(val, { conOra = true } = {}) {
      const d = toDate(val);
      if (!d) return '—';
      const ora = conOra && !SOLO_DATA.test(val) ? ` ${oraRoma(d)}` : '';
      const oggi = giornoRoma(new Date());
      const giorno = giornoRoma(d);
      const diff = Math.round((new Date(oggi) - new Date(giorno)) / 864e5);
      if (diff <= 0) return `oggi${ora}`;
      if (diff === 1) return `ieri${ora}`;
      if (diff < 7) return `${diff} gg fa (${d.toLocaleDateString('it-IT', { timeZone: TZ, day: '2-digit', month: '2-digit' })})`;
      return d.toLocaleDateString('it-IT', { timeZone: TZ, day: 'numeric', month: 'short', year: 'numeric' });
    }

    function fmtCompleta(val) {
      const d = toDate(val);
      if (!d) return '';
      return SOLO_DATA.test(val)
        ? d.toLocaleDateString('it-IT', { timeZone: TZ, day: '2-digit', month: '2-digit', year: 'numeric' })
        : d.toLocaleString('it-IT', { timeZone: TZ, day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
    }

    function fmtMese(val) {
      const d = toDate(val);
      return d ? d.toLocaleDateString('it-IT', { timeZone: 'UTC', month: 'short', year: 'numeric' }) : '—';
    }

    function oreDa(val) {
      const d = toDate(val);
      return d ? (Date.now() - d.getTime()) / 36e5 : Infinity;
    }

    // Imposta testo e colore di un badge di aggiornamento:
    // rosso se l'ultimo download è fallito, ambra se parziale o più vecchio di 'oreMax'.
    function setBadgeAggiornamento(id, testo, { stato, scaricatoAlle, oreMax, testoErrore = 'ultimo download non riuscito' }) {
      const el = document.getElementById(id);
      if (!el) return;
      el.classList.remove('ts-warn', 'ts-err');
      let suffisso = '';
      if (stato === 'errore') {
        el.classList.add('ts-err');
        suffisso = ` · ${testoErrore}`;
      } else if (stato === 'parziale') {
        el.classList.add('ts-warn');
        suffisso = ' · dati parziali';
      } else if (oreDa(scaricatoAlle) > oreMax) {
        el.classList.add('ts-warn');
      }
      el.textContent = testo + suffisso;
      el.title = scaricatoAlle ? `Scaricato il ${fmtCompleta(scaricatoAlle)}` : '';
    }

    // Momento a cui si riferisce un prezzo: "● in corso · 21:31" oppure "Chiusura oggi 17:35"
    function fmtQuotazione(item) {
      if (!item?.quotazione_alle) return '';
      if (item.mercato_aperto) {
        return `<span class="text-emerald-400">●</span> in corso · ${fmtRel(item.quotazione_alle)}`;
      }
      return `Chiusura ${fmtRel(item.quotazione_alle)}`;
    }

    // Data di una notizia, con badge "Rilevante" per quelle vecchie tenute perché importanti
    function fmtDataNotizia(n) {
      if (!n?.pubblicato_iso) return '<span class="text-slate-500" title="Data di pubblicazione non disponibile">data n/d</span>';
      return `<span title="${fmtCompleta(n.pubblicato_iso)}">${fmtRel(n.pubblicato_iso)}</span>`;
    }

    // Notizia fuori dalla finestra di recenza (o senza data): la card resta visibile ma in grigio
    function eVecchia(n, giorni) {
      if (!n?.pubblicato_iso) return true;
      if (n.importante) return false;
      return oreDa(n.pubblicato_iso) > giorni * 24;
    }

    function escHtml(t) {
      return String(t ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    }

    // ---------- Freschezza dei contenuti AI ----------
    // ultimoOk: ultima analisi riuscita; tentativo/esito: ultimo tentativo (anche fallito).
    // stato: 'ok' (entro la soglia), 'warn' (più vecchio del previsto), 'err' (ultimo tentativo fallito o mai riuscito)
    function freschezzaAI({ ultimoOk, tentativo, esitoOk, oreMax }) {
      const fallito = !!tentativo && !esitoOk && (!ultimoOk || toDate(tentativo) > toDate(ultimoOk));
      let stato = 'ok';
      if (!ultimoOk || fallito) stato = 'err';
      else if (oreDa(ultimoOk) > oreMax) stato = 'warn';
      return { ultimoOk, tentativo, fallito, stato };
    }

    function freschezzaTopic(tab, payload) {
      const cfg = TOPIC_CONFIG[tab] || {};
      return freschezzaAI({
        ultimoOk: payload.ai_aggiornato_alle !== undefined ? payload.ai_aggiornato_alle : (payload.ai_ok ? payload.aggiornato_alle : null),
        tentativo: payload.ai_ultimo_tentativo_alle,
        esitoOk: !!payload.ai_ok,
        oreMax: cfg.settimanale ? SOGLIE_ORE.settimanale : SOGLIE_ORE.ai,
      });
    }

    // Nastro "ARCHIVIO" sopra un contenuto AI non aggiornato; il contenuto successivo viene attenuato
    function setRibbon(el, f, nome, esito, attenua = true) {
      if (!el) return;
      const next = attenua ? el.nextElementSibling : null;
      if (f.stato === 'ok') {
        el.classList.add('hidden');
        next?.classList.remove('ai-stale-content');
        return;
      }
      const quando = f.ultimoOk ? `del ${fmtCompleta(f.ultimoOk)}` : 'non ancora disponibile';
      let testo = `<strong>ARCHIVIO</strong> · ${nome} ${quando}: non è l'analisi di oggi.`;
      testo += f.fallito
        ? ` Ultimo tentativo ${fmtRel(f.tentativo)} non riuscito${esito ? ` (${escHtml(esito)})` : ''}.`
        : ' Il prossimo aggiornamento automatico non è ancora arrivato.';
      el.innerHTML = testo;
      el.classList.toggle('ribbon-err', f.stato === 'err');
      el.classList.remove('hidden');
      next?.classList.add('ai-stale-content');
    }

    // Nastro informativo per l'elenco notizie preso direttamente dai feed RSS (AI non disponibile)
    function setRibbonRss(el, soloRss, aggiornateAlle) {
      if (!el) return;
      if (!soloRss) { el.classList.add('hidden'); return; }
      el.innerHTML = `<strong>SOLO RSS</strong> · Notizie aggiornate ${fmtRel(aggiornateAlle)} direttamente dai feed, senza selezione e riassunti AI (l'analisi AI non è riuscita).`;
      el.classList.remove('ribbon-err', 'hidden');
    }

    // ---------- Barra "Stato dati" ----------
    const statoDati = {};
    const ORDINE_PILLOLE = ['indici', 'watchlist', 'tassi', 'meteo', 'home_ai', ...Object.keys(TOPIC_CONFIG)];

    function setPillola(chiave, info) {
      statoDati[chiave] = info;
      const box = document.getElementById('stato-dati');
      box.innerHTML = '';
      ORDINE_PILLOLE.filter((k) => statoDati[k]).forEach((k) => {
        const i = statoDati[k];
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `st-pill st-${i.stato}`;
        b.textContent = `${i.etichetta} · ${i.testo}`;
        b.title = i.title || '';
        b.addEventListener('click', () => switchTab(i.tab || 'macro'));
        box.appendChild(b);
      });
    }

    function pillolaTopic(tab, payload) {
      const cfg = TOPIC_CONFIG[tab];
      const f = freschezzaTopic(tab, payload);
      let title = f.ultimoOk ? `Sintesi AI del ${fmtCompleta(f.ultimoOk)}` : 'Sintesi AI mai prodotta';
      if (f.fallito) title += ` · ultimo tentativo ${fmtCompleta(f.tentativo)} non riuscito: ${payload.stato_ai || 'n/d'}`;
      if (payload.solo_rss) title += ` · notizie RSS aggiornate ${fmtCompleta(payload.aggiornato_alle)}`;
      setPillola(tab, {
        etichetta: cfg.short,
        testo: f.ultimoOk ? fmtRel(f.ultimoOk) : 'mai',
        stato: f.stato,
        title,
        tab,
      });
      return f;
    }

    async function caricaJsonTopic(tab, forceReload = false) {
      if (topicCache[tab] && !forceReload) return topicCache[tab];
      const resp = await fetch(`./${TOPIC_CONFIG[tab].file}?t=${Date.now()}`, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      topicCache[tab] = await resp.json();
      return topicCache[tab];
    }

    // Pillole delle sezioni tematiche (una richiesta per file, in parallelo)
    async function aggiornaPilloleTopic() {
      await Promise.all(Object.keys(TOPIC_CONFIG).map(async (tab) => {
        try {
          pillolaTopic(tab, await caricaJsonTopic(tab, true));
        } catch (err) {
          setPillola(tab, { etichetta: TOPIC_CONFIG[tab].short, testo: 'n/d', stato: 'err', title: `File non disponibile (${err.message})`, tab });
        }
      }));
    }

    function badgeRilevante(n) {
      if (!n?.importante) return '';
      return `<span class="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-700/60" title="Notizia non recentissima, mantenuta perché ancora rilevante">Rilevante</span>`;
    }

    function weatherLabel(code) {
      if (code === null || code === undefined) return 'N/D';
      if (code === 0) return 'Sereno';
      if ([1, 2, 3].includes(code)) return 'Nuvoloso';
      if ([45, 48].includes(code)) return 'Nebbia';
      if ([51, 53, 55, 61, 63, 65, 80, 81, 82].includes(code)) return 'Pioggia';
      if ([71, 73, 75, 77, 85, 86].includes(code)) return 'Neve';
      if ([95, 96, 99].includes(code)) return 'Temporale';
      return `Cod. ${code}`;
    }

    function sentimentBadgeClass(sentiment) {
      if (sentiment === 'Positivo') return 'bg-emerald-950 text-emerald-300 border-emerald-700/60';
      if (sentiment === 'Negativo') return 'bg-rose-950 text-rose-300 border-rose-700/60';
      return 'bg-slate-800 text-slate-300 border-slate-700';
    }

    function showAlert(message) {
      const box = document.getElementById('alert-box');
      box.textContent = message;
      box.classList.remove('hidden');
    }

    function hideAlert() {
      const box = document.getElementById('alert-box');
      box.textContent = '';
      box.classList.add('hidden');
    }

    function setTabButtonsState() {
      document.querySelectorAll('.page-tab-btn').forEach((btn) => {
        const isActive = btn.getAttribute('data-tab') === activeTab;
        btn.className = isActive
          ? 'page-tab-btn px-3 py-1.5 rounded-lg bg-sky-600 text-white font-medium cursor-pointer'
          : 'page-tab-btn px-3 py-1.5 rounded-lg bg-slate-800 text-slate-300 hover:bg-slate-700 transition cursor-pointer';
      });
    }

    async function switchTab(tab, forceReload = false) {
      activeTab = tab;
      setTabButtonsState();
      hideAlert();

      const macroView = document.getElementById('tab-macro-view');
      const topicView = document.getElementById('tab-topic-view');

      if (tab === 'macro') {
        topicView.classList.add('hidden');
        macroView.classList.remove('hidden');
        await loadDashboard();
        return;
      }

      macroView.classList.add('hidden');
      topicView.classList.remove('hidden');
      activeTopicCategory = 'TUTTE';
      await loadTopicTab(tab, forceReload);
    }

    async function loadTopicTab(tab, forceReload = false) {
      const cfg = TOPIC_CONFIG[tab];
      if (!cfg) return;

      document.getElementById('topic-title').textContent = cfg.label;
      document.getElementById('topic-ts').textContent = 'Aggiornato: —';
      document.getElementById('topic-status').textContent = 'Caricamento...';
      document.getElementById('topic-summary').textContent = 'Caricamento sintesi...';
      document.getElementById('topic-filters').innerHTML = '';
      document.getElementById('topic-news-grid').innerHTML = '';

      try {
        const payload = await caricaJsonTopic(tab, forceReload);

        document.getElementById('topic-title').textContent = payload.tema || cfg.label;
        // Sezioni settimanali (normative, bandi) aggiornate una volta a settimana, le altre ogni giorno
        const oreMaxTopic = cfg.settimanale ? SOGLIE_ORE.settimanale : SOGLIE_ORE.ai;
        setBadgeAggiornamento('topic-ts', `Notizie: ${payload.aggiornato_alle ? fmtRel(payload.aggiornato_alle) : (payload.aggiornato_roma || '—')}`, {
          scaricatoAlle: payload.aggiornato_alle,
          oreMax: oreMaxTopic,
        });
        const f = pillolaTopic(tab, payload);
        setBadgeAggiornamento('topic-status', `Sintesi AI: ${f.ultimoOk ? fmtRel(f.ultimoOk) : 'mai prodotta'}`, {
          stato: f.fallito ? 'errore' : undefined,
          scaricatoAlle: f.ultimoOk,
          oreMax: oreMaxTopic,
          testoErrore: 'ultimo tentativo non riuscito',
        });
        if (f.fallito) document.getElementById('topic-status').title = `Ultimo tentativo ${fmtCompleta(f.tentativo)}: ${payload.stato_ai || 'n/d'}`;
        else if (payload.modello_ai) document.getElementById('topic-status').title = `Sintesi del ${fmtCompleta(f.ultimoOk)} · modello ${payload.modello_ai}`;
        setRibbon(document.getElementById('topic-ribbon'), f, 'Quadro della giornata', payload.stato_ai);
        setRibbonRss(document.getElementById('topic-news-ribbon'), payload.solo_rss, payload.aggiornato_alle);
        document.getElementById('topic-summary').textContent = payload.quadro_giornata || 'Sintesi non disponibile.';

        const items = Array.isArray(payload.notizie) ? payload.notizie : [];
        const categories = ['TUTTE', ...new Set(items.map((n) => n.categoria).filter(Boolean))];
        renderTopicFilters(tab, categories);
        renderTopicNews(items, cfg.settimanale ? GIORNI_RECENTI.settimanale : GIORNI_RECENTI.giornaliera);
      } catch (err) {
        document.getElementById('topic-status').textContent = 'non disponibile';
        document.getElementById('topic-summary').textContent = `File ${cfg.file} non ancora disponibile (${err.message}). Esegui il job corrispondente in GitHub Actions.`;
      }
    }

    function renderTopicFilters(tab, categories) {
      const container = document.getElementById('topic-filters');
      container.innerHTML = '';
      categories.forEach((cat) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        const isActive = cat === activeTopicCategory;
        btn.className = isActive
          ? 'px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-600 text-white cursor-pointer'
          : 'px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
        btn.textContent = cat === 'TUTTE' ? 'Tutte' : cat;
        btn.addEventListener('click', () => {
          activeTopicCategory = cat;
          const payload = topicCache[tab];
          const items = Array.isArray(payload?.notizie) ? payload.notizie : [];
          renderTopicFilters(tab, categories);
          renderTopicNews(items, TOPIC_CONFIG[tab]?.settimanale ? GIORNI_RECENTI.settimanale : GIORNI_RECENTI.giornaliera);
        });
        container.appendChild(btn);
      });
    }

    function renderTopicNews(items, giorniRecenti = GIORNI_RECENTI.giornaliera) {
      const grid = document.getElementById('topic-news-grid');
      const filtered = activeTopicCategory === 'TUTTE'
        ? items
        : items.filter((n) => n.categoria === activeTopicCategory);

      grid.innerHTML = '';
      if (filtered.length === 0) {
        grid.innerHTML = `
          <div class="col-span-full rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-sm text-slate-400">
            Nessuna notizia disponibile in questa sezione/categoria.
          </div>
        `;
        return;
      }

      filtered.forEach((n) => {
        const rawUrl = n.url || n.link || '#';
        const safeLink = rawUrl.startsWith('https://') || rawUrl.startsWith('http://') ? rawUrl : '#';
        const card = document.createElement('article');
        const vecchia = eVecchia(n, giorniRecenti);
        card.className = `rounded-xl bg-slate-900/80 border border-slate-800 hover:border-slate-700 p-4 flex flex-col justify-between transition${vecchia ? ' news-old' : ''}`;
        if (vecchia) card.title = n.pubblicato_iso ? `Notizia di più di ${giorniRecenti} giorni fa` : 'Data di pubblicazione non disponibile';
        card.innerHTML = `
          <div>
            <div class="flex items-center justify-between gap-2 mb-2">
              <div class="flex items-center gap-1.5">
                <span class="text-[11px] font-semibold px-2 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-800/60">
                  ${n.categoria || 'RSS'}
                </span>
                ${badgeRilevante(n)}
              </div>
              <span class="text-[11px] text-slate-400 truncate">${n.fonte || 'Fonte'}</span>
            </div>
            <h3 class="text-sm sm:text-base font-semibold text-white leading-snug mb-2">
              <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="hover:text-sky-400 transition">
                ${n.titolo || 'Senza titolo'}
              </a>
            </h3>
            <p class="text-xs sm:text-sm text-slate-300 leading-relaxed mb-4">
              ${n.sintesi || n.riassunto || ''}
            </p>
          </div>
          <div class="pt-3 border-t border-slate-800 flex items-center justify-between text-xs text-slate-400">
            <span>${fmtDataNotizia(n)}</span>
            <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="text-sky-400 hover:underline font-medium">Leggi →</a>
          </div>
        `;
        grid.appendChild(card);
      });
    }

    function renderIndices(indici) {
      const strip = document.getElementById('indices-strip');
      strip.innerHTML = '';
      (Array.isArray(indici) ? indici : []).forEach((idx) => {
        const isVix = idx.ticker === '^VIX';
        const card = document.createElement('div');
        card.className = isVix
          ? 'rounded-xl bg-slate-900 border border-amber-700/50 p-3.5'
          : 'rounded-xl bg-cardbg border border-bordercard p-3.5';

        const pct = idx.variazione_pct;
        let pctStr = '—';
        let pctCls = 'text-slate-400';
        if (pct !== null && pct !== undefined && !Number.isNaN(Number(pct))) {
          const n = Number(pct);
          pctStr = `${n > 0 ? '+' : ''}${nf2.format(n)}%`;
          pctCls = n > 0 ? 'text-emerald-400' : n < 0 ? 'text-rose-400' : 'text-slate-300';
        }

        const subTag = isVix && idx.regime_vix
          ? `<span class="text-[10px] px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-700/50">${idx.regime_vix}</span>`
          : `<span class="text-[11px] text-slate-400">${idx.area || ''}</span>`;

        card.innerHTML = `
          <div class="flex items-center justify-between gap-1 mb-1">
            <span class="text-xs font-semibold text-slate-200 truncate">${idx.nome}</span>
            ${subTag}
          </div>
          <div class="flex items-baseline justify-between gap-2 mt-1.5">
            <span class="text-base sm:text-lg font-bold font-mono text-white">${formatPrice(idx.prezzo)}</span>
            <span class="text-xs font-mono font-semibold ${pctCls}">${pctStr}</span>
          </div>
          <div class="text-[10px] text-slate-500 mt-1 truncate" title="${fmtCompleta(idx.quotazione_alle)}">${fmtQuotazione(idx)}</div>
        `;
        strip.appendChild(card);
      });
    }

    function renderMeteo(meteo) {
      if (!meteo) return;
      document.getElementById('meteo-location').textContent = meteo.localita || 'Alonte (VI)';
      const curr = meteo.attuale;
      if (curr && curr.temperatura_c !== null && curr.temperatura_c !== undefined) {
        document.getElementById('meteo-temp').textContent = `${nf2.format(curr.temperatura_c).replace(',00', '')}°C`;
        const percepita = curr.percepita_c !== null && curr.percepita_c !== undefined ? `${nf2.format(curr.percepita_c).replace(',00', '')}°C` : '—';
        const umidita = curr.umidita_pct !== null && curr.umidita_pct !== undefined ? `${curr.umidita_pct}%` : '—';
        const vento = curr.vento_kmh !== null && curr.vento_kmh !== undefined ? `${nf2.format(curr.vento_kmh)} km/h` : '—';
        document.getElementById('meteo-feels').textContent = `Percepita: ${percepita} · ${weatherLabel(curr.weather_code)}`;
        document.getElementById('meteo-humidity-wind').textContent = `Umidità: ${umidita} · Vento: ${vento}`;
      } else {
        document.getElementById('meteo-temp').textContent = '—';
        document.getElementById('meteo-feels').textContent = meteo.errore || 'Dato meteo non disponibile';
      }

      const forecastContainer = document.getElementById('meteo-forecast');
      forecastContainer.innerHTML = '';
      (Array.isArray(meteo.previsioni_5_giorni) ? meteo.previsioni_5_giorni : []).forEach((g) => {
        const cell = document.createElement('div');
        cell.className = 'rounded-lg bg-slate-900/80 border border-slate-800 p-2 flex flex-col items-center gap-1';
        const tMin = g.temp_min !== null && g.temp_min !== undefined ? `${Math.round(g.temp_min)}°` : '—';
        const tMax = g.temp_max !== null && g.temp_max !== undefined ? `${Math.round(g.temp_max)}°` : '—';
        const pioggia = g.prob_pioggia_pct !== null && g.prob_pioggia_pct !== undefined ? `${g.prob_pioggia_pct}%` : '—';
        cell.innerHTML = `
          <span class="font-medium text-slate-300 capitalize">${formatDateShort(g.data)}</span>
          <span class="text-[11px] text-slate-400">${weatherLabel(g.weather_code)}</span>
          <span class="text-xs font-semibold text-white">${tMax} / <span class="text-slate-400">${tMin}</span></span>
          <span class="text-[11px] text-sky-400">💧 ${pioggia}</span>
        `;
        forecastContainer.appendChild(cell);
      });
    }

    function renderWeekendSummary(data) {
      const section = document.getElementById('weekend-summary-section');
      const riepilogo = data?.news_ai?.riepilogo_settimana;
      if (!data?.is_weekend || !riepilogo) {
        section.classList.add('hidden');
        return;
      }
      section.classList.remove('hidden');
      document.getElementById('weekend-title').textContent = riepilogo.titolo || 'Bilancio della Settimana';
      const ul = document.getElementById('weekend-points');
      ul.innerHTML = '';
      (Array.isArray(riepilogo.punti_chiave) ? riepilogo.punti_chiave : []).forEach((pt) => {
        const li = document.createElement('li');
        li.className = 'leading-relaxed';
        li.textContent = pt;
        ul.appendChild(li);
      });
      document.getElementById('weekend-markets').textContent = riepilogo.bilancio_mercati || '—';
    }

    function renderTassi(tassiData) {
      const grid = document.getElementById('rates-grid');
      const realGrid = document.getElementById('real-rates-grid');
      const spreadBadge = document.getElementById('spread-badge');
      grid.innerHTML = '';
      realGrid.innerHTML = '';
      if (!tassiData) return;

      const spread = tassiData.spread_btp_bund_bps;
      spreadBadge.innerHTML = (spread !== null && spread !== undefined && !Number.isNaN(Number(spread)))
        ? `Spread BTP-Bund: <strong class="text-indigo-300 font-mono">${spread} pb</strong>${tassiData.spread_data ? ` <span class="text-slate-500">· ${tassiData.spread_frequenza === 'giornaliera' ? fmtRel(tassiData.spread_data) : `${fmtMese(tassiData.spread_data)} (mensile)`}</span>` : ''}`
        : `Spread BTP-Bund: <strong class="text-slate-400">—</strong>`;

      (Array.isArray(tassiData.elenco) ? tassiData.elenco : []).forEach((r) => {
        const card = document.createElement('div');
        card.className = 'rounded-xl bg-slate-900/80 border border-slate-800 p-3.5 flex flex-col justify-between';
        const valStr = r.valore_pct !== null && r.valore_pct !== undefined ? `${nf2.format(Number(r.valore_pct))}%` : '—';
        let deltaHtml = '';
        if (r.variazione_pt !== null && r.variazione_pt !== undefined && Number(r.variazione_pt) !== 0) {
          const d = Number(r.variazione_pt);
          const sign = d > 0 ? '+' : '';
          const cls = d > 0 ? 'text-amber-400' : 'text-emerald-400';
          deltaHtml = `<span class="text-[11px] font-mono ${cls}">${sign}${nf2.format(d)} pt</span>`;
        }
        card.innerHTML = `
          <div>
            <div class="flex items-center justify-between gap-1 mb-1">
              <span class="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">${r.area || ''}</span>
              ${deltaHtml}
            </div>
            <h3 class="text-xs sm:text-sm font-medium text-slate-200 leading-snug">${r.nome}</h3>
          </div>
          <div class="mt-2.5">
            <div class="text-lg font-bold font-mono text-white">${valStr}</div>
            <div class="text-[11px] text-slate-500 mt-0.5">${r.data_rilevazione
              ? (r.frequenza === 'mensile'
                ? `Dato di ${fmtMese(r.data_rilevazione)} · mensile`
                : `Dato ${fmtRel(r.data_rilevazione)} · giornaliero`) + (r.fonte ? ` · ${r.fonte}` : '')
              : ''}</div>
          </div>
        `;
        grid.appendChild(card);
      });

      (Array.isArray(tassiData.tassi_reali) ? tassiData.tassi_reali : []).forEach((rr) => {
        const card = document.createElement('div');
        card.className = 'rounded-xl bg-slate-900/80 border border-teal-800/40 p-3 flex items-center justify-between gap-3';
        const realStr = rr.tasso_reale_pct !== null && rr.tasso_reale_pct !== undefined ? `${rr.tasso_reale_pct > 0 ? '+' : ''}${nf2.format(Number(rr.tasso_reale_pct))}%` : '—';
        const nomStr = rr.tasso_nominale_pct !== null && rr.tasso_nominale_pct !== undefined ? `${nf2.format(Number(rr.tasso_nominale_pct))}%` : '—';
        const infStr = rr.inflazione_yoy_pct !== null && rr.inflazione_yoy_pct !== undefined ? `${nf2.format(Number(rr.inflazione_yoy_pct))}%` : '—';
        card.innerHTML = `
          <div>
            <div class="text-xs font-semibold text-white">${rr.area} · ${rr.tasso_nominale_nome || ''}</div>
            <div class="text-[11px] text-slate-400 mt-0.5">Nominale ${nomStr} − Inflazione ${infStr}</div>
            ${rr.data_inflazione ? `<div class="text-[10px] text-slate-500">Inflazione a ${fmtMese(rr.data_inflazione)}</div>` : ''}
          </div>
          <div class="text-right">
            <div class="text-base font-bold font-mono text-teal-300">${realStr}</div>
            <div class="text-[10px] text-slate-500">Reale</div>
          </div>
        `;
        realGrid.appendChild(card);
      });
    }

    function renderAppuntamentiMacro(eventi) {
      const list = document.getElementById('macro-events-list');
      const countBadge = document.getElementById('macro-events-count');
      list.innerHTML = '';
      const items = Array.isArray(eventi) ? eventi : [];
      countBadge.textContent = `${items.length} eventi`;
      if (items.length === 0) {
        list.innerHTML = `<div class="rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-400">Nessun appuntamento macro imminente estratto dalle notizie odierne.</div>`;
        return;
      }
      items.forEach((ev) => {
        const row = document.createElement('div');
        row.className = 'rounded-xl bg-slate-900/80 border border-slate-800 p-3';
        const impBadge = ev.importanza === 'Alta'
          ? 'bg-rose-950 text-rose-300 border-rose-700/60'
          : 'bg-amber-950 text-amber-300 border-amber-700/60';
        row.innerHTML = `
          <div class="flex items-center justify-between gap-2 mb-1">
            <span class="text-[11px] font-semibold text-sky-400">${ev.periodo || 'Prossimi giorni'} · ${ev.area || ''}</span>
            <span class="text-[10px] font-semibold px-2 py-0.5 rounded border ${impBadge}">Impatto ${ev.importanza || 'Media'}</span>
          </div>
          <h3 class="text-xs sm:text-sm font-semibold text-white mb-1">${ev.evento || ''}</h3>
          <p class="text-xs text-slate-400 leading-relaxed">${ev.perche_conta || ''}</p>
        `;
        list.appendChild(row);
      });
    }

    function renderAssetChart(asset) {
      if (!asset) return;
      selectedTicker = asset.ticker;
      document.getElementById('chart-asset-title').textContent = asset.nome || asset.ticker;
      document.getElementById('chart-asset-ticker').textContent = asset.ticker;
      renderAssetDetails(asset);
      if (typeof Chart === 'undefined') return;

      const storico = Array.isArray(asset.storico_30d) ? asset.storico_30d : [];
      const labels = storico.map((p) => p.data.slice(5));
      const values = storico.map((p) => p.chiusura);
      const isUp = values.length >= 2 && values[values.length - 1] >= values[0];
      const lineColor = isUp ? '#34d399' : '#fb7185';
      const fillColor = isUp ? 'rgba(52, 211, 153, 0.12)' : 'rgba(251, 113, 133, 0.12)';

      const ctx = document.getElementById('asset-history-chart').getContext('2d');
      if (historyChartInstance) historyChartInstance.destroy();
      historyChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
          labels,
          datasets: [{ label: asset.nome, data: values, borderColor: lineColor, backgroundColor: fillColor, borderWidth: 2, pointRadius: 2, pointHoverRadius: 4, fill: true, tension: 0.25 }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: '#94a3b8', maxTicksLimit: 6, font: { size: 10 } }, grid: { color: 'rgba(31, 41, 55, 0.5)' } },
            y: { ticks: { color: '#94a3b8', font: { size: 10 }, callback: (val) => formatPrice(val) }, grid: { color: 'rgba(31, 41, 55, 0.5)' } }
          }
        }
      });
    }

    // Riquadro sotto il grafico: dati dell'ultima seduta, volumi e performance dell'asset selezionato
    function renderAssetDetails(a) {
      const dl = document.getElementById('asset-details');
      const v = a.valuta ? ` ${a.valuta}` : '';
      const prezzo = (x) => (x === null || x === undefined ? '—' : `${formatPrice(x)}`);
      let range52 = '—';
      if (a.min_52w != null && a.max_52w != null && a.prezzo != null && a.max_52w > a.min_52w) {
        const pos = Math.min(100, Math.max(0, ((a.prezzo - a.min_52w) / (a.max_52w - a.min_52w)) * 100));
        range52 = `${formatPrice(a.min_52w)} – ${formatPrice(a.max_52w)}
          <div class="relative mt-1 h-1 rounded bg-slate-700"><span class="absolute -top-0.5 h-2 w-0.5 bg-sky-400" style="left:${pos.toFixed(1)}%"></span></div>`;
      }
      // Righe da tre: seduta, scambi, fondamentali, performance
      const celle = [
        ['Apertura', prezzo(a.apertura)],
        ['Min giorno', prezzo(a.min_giorno)],
        ['Max giorno', prezzo(a.max_giorno)],
        ['Chiusura prec.', prezzo(a.chiusura_prec)],
        ['Volume (q.tà)', formatCompatto(a.volume)],
        ['Vol. medio 30 gg', formatCompatto(a.volume_medio_30g)],
        ['Capitalizzazione', a.capitalizzazione ? `${formatCompatto(a.capitalizzazione)}${v}` : '—'],
        ['P/E (ttm)', a.pe_ttm == null ? '—' : nf2.format(a.pe_ttm)],
        ['EPS (ttm)', a.eps_ttm == null ? '—' : `${formatPrice(a.eps_ttm)}${a.eps_valuta ? ` ${a.eps_valuta}` : ''}`],
        ['Var. 1 mese', formatPctColorato(a.var_1m_pct)],
        ['Var. da inizio anno', formatPctColorato(a.var_ytd_pct)],
        ['Var. 1 anno', formatPctColorato(a.var_1y_pct)],
      ];
      dl.innerHTML = celle.map(([k, val]) =>
        `<div><dt class="text-[10px] uppercase tracking-wider text-slate-500">${k}</dt><dd class="font-mono text-slate-200">${val}</dd></div>`
      ).join('') + `<div class="col-span-3"><dt class="text-[10px] uppercase tracking-wider text-slate-500">Range 52 settimane</dt><dd class="font-mono text-slate-200">${range52}</dd></div>`;
    }

    function renderWatchlist(watchlist) {
      const tbody = document.getElementById('watchlist-body');
      const catFilter = document.getElementById('category-filter').value;
      const searchText = document.getElementById('asset-search').value.trim().toLowerCase();
      const items = (Array.isArray(watchlist) ? watchlist : []).filter((item) => {
        const matchesCat = catFilter === 'TUTTE' || item.categoria === catFilter;
        const matchesSearch = !searchText || (item.nome || '').toLowerCase().includes(searchText) || (item.ticker || '').toLowerCase().includes(searchText);
        return matchesCat && matchesSearch;
      });
      tbody.innerHTML = '';
      if (items.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="py-6 px-3 text-center text-slate-400">Nessun asset trovato con i filtri selezionati.</td></tr>`;
        return;
      }
      if (!selectedTicker && items.length > 0) renderAssetChart(items[0]);

      items.forEach((item) => {
        const pct = item.variazione_pct;
        let pctHtml = '<span class="text-slate-400">—</span>';
        if (pct !== null && pct !== undefined && !Number.isNaN(Number(pct))) {
          const numPct = Number(pct);
          const sign = numPct > 0 ? '+' : '';
          const colorClass = numPct > 0 ? 'text-emerald-400 bg-emerald-950/60 border-emerald-700/50' : numPct < 0 ? 'text-rose-400 bg-rose-950/60 border-rose-700/50' : 'text-slate-300 bg-slate-800 border-slate-700';
          pctHtml = `<span class="inline-block px-2 py-0.5 rounded border text-xs font-semibold ${colorClass}">${sign}${nf2.format(numPct)}%${item.alert_soglia ? ' ⚡' : ''}</span>`;
        }
        const valuta = item.valuta ? `<span class="text-[11px] text-slate-400 ml-1">${item.valuta}</span>` : '';
        const tr = document.createElement('tr');
        tr.className = `wl-row cursor-pointer transition ${item.ticker === selectedTicker ? 'wl-sel bg-sky-950/40' : 'hover:bg-slate-800/40'}`;
        tr.innerHTML = `
          <td class="py-3 px-3 wl-sticky whitespace-normal min-w-[8rem] max-w-[11rem]"><div class="font-medium text-white leading-snug">${item.nome || item.ticker}</div><div class="font-mono text-[11px] text-slate-400">${item.ticker}</div></td>
          <td class="py-3 px-3"><span class="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">${item.categoria || 'Asset'}</span></td>
          <td class="py-3 px-3 text-right font-mono font-semibold text-white">${formatPrice(item.prezzo)}${valuta}<div class="font-sans font-normal text-[10px] text-slate-500 whitespace-nowrap" title="${fmtCompleta(item.quotazione_alle)}">${fmtQuotazione(item)}</div></td>
          <td class="py-3 px-3 text-right">${pctHtml}</td>
          <td class="py-3 px-3 text-right font-mono text-xs text-slate-300">${item.capitalizzazione ? `${formatCompatto(item.capitalizzazione)}<span class="text-[10px] text-slate-500 ml-1">${item.valuta || ''}</span>` : '<span class="text-slate-500">—</span>'}</td>
          <td class="py-3 px-3 text-right font-mono text-[11px] text-slate-400">${formatPrice(item.min_52w)} – ${formatPrice(item.max_52w)}</td>
        `;
        tr.addEventListener('click', () => { renderAssetChart(item); renderWatchlist(watchlist); });
        tbody.appendChild(tr);
      });
    }

    function renderExpectationsAndConcept(newsAi) {
      const exp = newsAi?.aspettative_mercato || {};
      document.getElementById('exp-indices').textContent = exp.indici_azioni || '—';
      document.getElementById('exp-rates').textContent = exp.tassi_banche_centrali || '—';
      document.getElementById('exp-fx').textContent = exp.valute_materie_prime || '—';
      const concept = newsAi?.concetto_del_giorno || {};
      document.getElementById('concept-term').textContent = concept.termine || 'Concetto del Giorno';
      document.getElementById('concept-explanation').textContent = concept.spiegazione || '—';
      document.getElementById('concept-link').textContent = concept.collegamento_oggi ? `Oggi: ${concept.collegamento_oggi}` : '';
    }

    function renderCorporateDeals(deals) {
      const grid = document.getElementById('deals-grid');
      grid.innerHTML = '';
      const list = Array.isArray(deals) ? deals : [];
      if (list.length === 0) {
        grid.innerHTML = `<div class="col-span-full rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-400">Nessuna operazione aziendale straordinaria rilevata nelle ultime notizie.</div>`;
        return;
      }
      list.forEach((d) => {
        const safeLink = d.link && (d.link.startsWith('https://') || d.link.startsWith('http://')) ? d.link : '#';
        const card = document.createElement('article');
        card.className = 'rounded-xl bg-slate-900/80 border border-slate-800 p-4 flex flex-col justify-between';
        card.innerHTML = `
          <div>
            <div class="flex items-center justify-between gap-2 mb-2">
              <span class="text-[10px] font-semibold px-2 py-0.5 rounded bg-orange-950 text-orange-300 border border-orange-800/60">${d.tipo || 'Operazione'}</span>
              <span class="text-[10px] font-medium px-2 py-0.5 rounded border ${sentimentBadgeClass(d.impatto_atteso)}">${d.impatto_atteso || 'Neutro'}</span>
            </div>
            <div class="flex items-center justify-between gap-2 mb-1">
              <span class="text-xs font-bold text-amber-300">${d.societa || ''}</span>
              <span class="text-[10px] text-slate-500 whitespace-nowrap">${fmtDataNotizia(d)}</span>
            </div>
            <h3 class="text-sm font-semibold text-white leading-snug mb-2"><a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="hover:text-sky-400 transition">${d.titolo || ''}</a></h3>
            <p class="text-xs text-slate-300 leading-relaxed mb-3">${d.dettagli || ''}</p>
          </div>
          <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="text-xs text-sky-400 hover:underline font-medium">Approfondisci →</a>
        `;
        grid.appendChild(card);
      });
    }

    function renderNews(newsAi) {
      const grid = document.getElementById('news-grid');
      const summaryEl = document.getElementById('ai-summary');
      const countBadge = document.getElementById('news-count-badge');
      const allNews = Array.isArray(newsAi?.notizie) ? newsAi.notizie : [];
      const punti = Array.isArray(newsAi?.quadro_punti) ? newsAi.quadro_punti : [];

      summaryEl.innerHTML = punti.length > 0
        ? punti.map((p) => `<p><strong class="text-white">${p.ambito || 'Punto'}:</strong> ${p.testo || ''}</p>`).join('')
        : (newsAi?.sintesi_giornata || 'Sintesi non disponibile.');

      countBadge.textContent = newsAi?.solo_rss ? `${allNews.length} notizie dai feed RSS` : `${allNews.length} notizie selezionate`;
      const filtered = selectedNewsCategory === 'TUTTE' ? allNews : allNews.filter((n) => n.categoria === selectedNewsCategory);
      grid.innerHTML = '';

      if (filtered.length === 0) {
        grid.innerHTML = `<div class="col-span-full rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-sm text-slate-400">Nessuna notizia in questa categoria al momento.</div>`;
        return;
      }

      filtered.forEach((n) => {
        const safeLink = n.link && (n.link.startsWith('https://') || n.link.startsWith('http://')) ? n.link : '#';
        const card = document.createElement('article');
        const vecchia = eVecchia(n, GIORNI_RECENTI.home);
        card.className = `rounded-xl bg-slate-900/80 border border-slate-800 hover:border-slate-700 p-4 flex flex-col justify-between transition${vecchia ? ' news-old' : ''}`;
        if (vecchia) card.title = n.pubblicato_iso ? `Notizia di più di ${GIORNI_RECENTI.home} giorni fa` : 'Data di pubblicazione non disponibile';
        card.innerHTML = `
          <div>
            <div class="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div class="flex items-center gap-1.5">
                <span class="text-[11px] font-semibold px-2 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-800/60">${n.categoria || 'RSS'}</span>
                ${badgeRilevante(n)}
              </div>
              ${n.sentiment ? `<span class="text-[11px] font-medium px-2 py-0.5 rounded border ${sentimentBadgeClass(n.sentiment)}">${n.sentiment}</span>` : ''}
            </div>
            <h3 class="text-sm sm:text-base font-semibold text-white leading-snug mb-2"><a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="hover:text-sky-400 transition">${n.titolo || 'Senza titolo'}</a></h3>
            <p class="text-xs sm:text-sm text-slate-300 leading-relaxed mb-4">${n.riassunto || ''}</p>
          </div>
          <div class="pt-3 border-t border-slate-800 flex items-center justify-between text-xs text-slate-400">
            <span class="truncate max-w-[75%]">${n.fonte || 'Fonte'}${n.area ? ` · ${n.area}` : ''} · ${fmtDataNotizia(n)}</span>
            <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="text-sky-400 hover:underline font-medium">Leggi →</a>
          </div>
        `;
        grid.appendChild(card);
      });
    }

    async function loadDashboard() {
      hideAlert();
      try {
        const resp = await fetch(`./data.json?t=${Date.now()}`, { cache: 'no-store' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        const setText = (id, txt) => {
          const el = document.getElementById(id);
          if (el) el.textContent = txt;
        };

        setText('ts-globale', `Ultimo controllo: ${data.aggiornato_alle ? fmtRel(data.aggiornato_alle) : (data.aggiornato_roma || '—')}`);

        // Il job "fast" gira ogni 30 minuti: oltre 2 ore senza download riuscito il badge diventa ambra
        const agg = data.aggiornamenti || {};
        const badge = (id, etichetta, info, testo, oreMax = 2) => setBadgeAggiornamento(
          id,
          `${etichetta}: ${info?.scaricato_alle ? testo : (data.aggiornato_roma || '—')}`,
          { stato: info?.stato, scaricatoAlle: info?.scaricato_alle || data.aggiornato_alle, oreMax },
        );
        badge('ts-indici', 'Indici', agg.indici, `scaricati ${fmtRel(agg.indici?.scaricato_alle)}`);
        badge('ts-watchlist', 'Quotazioni', agg.watchlist, `scaricate ${fmtRel(agg.watchlist?.scaricato_alle)}`);
        badge('ts-tassi', 'Tassi', agg.tassi, `scaricati ${fmtRel(agg.tassi?.scaricato_alle)}`);
        badge('ts-meteo', 'Meteo', agg.meteo, `rilevato ${fmtRel(agg.meteo?.riferito_a || agg.meteo?.scaricato_alle)}`);

        // Pillole della barra "Stato dati" per i gruppi scaricati a ogni run
        const statoGruppo = (info, oreMax) => {
          if (!info?.scaricato_alle || info.stato === 'errore') return 'err';
          return info.stato === 'parziale' || oreDa(info.scaricato_alle) > oreMax ? 'warn' : 'ok';
        };
        [['indici', 'Indici'], ['watchlist', 'Quotazioni'], ['tassi', 'Tassi'], ['meteo', 'Meteo']].forEach(([k, etichetta]) => {
          const info = agg[k];
          setPillola(k, {
            etichetta,
            testo: info?.scaricato_alle ? fmtRel(info.scaricato_alle) : 'n/d',
            stato: statoGruppo(info, SOGLIE_ORE.mercati),
            title: info?.scaricato_alle
              ? `Scaricato il ${fmtCompleta(info.scaricato_alle)}${info.stato === 'errore' ? ' · ultimo download non riuscito' : info.stato === 'parziale' ? ' · dati parziali' : ''}`
              : 'Mai scaricato',
          });
        });

        // Sintesi AI della Home: ultima analisi riuscita e, se diverso, ultimo tentativo fallito
        const fHome = freschezzaAI({
          ultimoOk: data.news_ai_aggiornato_alle,
          tentativo: data.news_ai_ultimo_tentativo_alle,
          esitoOk: data.news_ai_ultimo_esito === 'ok',
          oreMax: SOGLIE_ORE.ai,
        });
        setBadgeAggiornamento('ts-ai', `Sintesi AI: ${fHome.ultimoOk ? fmtRel(fHome.ultimoOk) : 'mai aggiornata'}`, {
          stato: fHome.fallito ? 'errore' : undefined,
          scaricatoAlle: fHome.ultimoOk,
          oreMax: SOGLIE_ORE.ai,
          testoErrore: 'ultimo tentativo non riuscito',
        });
        let titoloAi = fHome.ultimoOk ? `Sintesi del ${fmtCompleta(fHome.ultimoOk)}${data.news_ai_modello ? ` · modello ${data.news_ai_modello}` : ''}` : 'Sintesi mai prodotta';
        if (fHome.fallito) titoloAi += ` · ultimo tentativo ${fmtCompleta(fHome.tentativo)} non riuscito: ${data.news_ai_ultimo_esito}`;
        document.getElementById('ts-ai').title = titoloAi;
        setPillola('home_ai', {
          etichetta: 'Sintesi AI',
          testo: fHome.ultimoOk ? fmtRel(fHome.ultimoOk) : 'mai',
          stato: fHome.stato,
          title: titoloAi,
        });
        document.querySelectorAll('[data-stale="home"]').forEach((el, i) => setRibbon(
          el, fHome, i === 0 ? 'Sintesi AI' : 'Contenuto della sintesi AI', i === 0 ? data.news_ai_ultimo_esito : null,
        ));
        const newsRibbon = document.getElementById('home-news-ribbon');
        if (data.news_ai?.solo_rss) setRibbonRss(newsRibbon, true, data.news_ai.notizie_aggiornate_alle);
        else setRibbon(newsRibbon, fHome, 'Selezione notizie AI', null, false); // le card vecchie sono già in grigio una per una

        dashboardData = data;
        if (data.aggiornato_roma) {
          document.getElementById('last-update').textContent = `Ultimo aggiornamento (Roma): ${data.aggiornato_roma}`;
        }

        renderIndices(data.indici);
        renderMeteo(data.meteo);
        renderWeekendSummary(data);
        renderTassi(data.tassi);
        renderAppuntamentiMacro(data.news_ai?.appuntamenti_macro);
        renderWatchlist(data.watchlist);
        renderExpectationsAndConcept(data.news_ai);
        renderCorporateDeals(data.news_ai?.operazioni_evidenza);
        renderNews(data.news_ai);
      } catch (err) {
        showAlert(`Impossibile leggere data.json (${err.message}).`);
      }
      aggiornaPilloleTopic();
    }

    document.querySelectorAll('.page-tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.getAttribute('data-tab') || 'macro'));
    });



    document.getElementById('category-filter').addEventListener('change', () => {
      if (dashboardData) renderWatchlist(dashboardData.watchlist);
    });

    document.getElementById('asset-search').addEventListener('input', () => {
      if (dashboardData) renderWatchlist(dashboardData.watchlist);
    });

    document.querySelectorAll('.news-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        selectedNewsCategory = btn.getAttribute('data-cat') || 'TUTTE';
        document.querySelectorAll('.news-filter-btn').forEach((b) => {
          b.className = 'news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer';
        });
        btn.className = 'news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-600 text-white cursor-pointer';
        if (dashboardData) renderNews(dashboardData.news_ai);
      });
    });

    loadDashboard();
  </script>
</body>
</html>
````

### 3.4 `.github/workflows/update.yml`

````yaml
name: Aggiorna Dashboard Macro

on:
  schedule:
    # Ogni run schedulato usa la modalità "auto": dati di mercato sempre, analisi AI solo per le sezioni
    # la cui ultima analisi riuscita è scaduta (giornaliere: prima delle 06:00 di oggi, settimanali: prima
    # dell'ultimo lunedì). GitHub ritarda o salta spesso i cron, quindi l'orario esatto non conta:
    # il primo run utile dopo la soglia fa l'analisi, e se fallisce ci riprova il run successivo.
    # Minuti diversi da :00/:30 riducono i run saltati nelle ore di punta di GitHub.
    - cron: '17,47 * * * *'
  workflow_dispatch:
    inputs:
      mode:
        description: "Modalità di aggiornamento"
        required: true
        default: "auto"
        type: choice
        options:
          - auto
          - fast
          - daily
          - weekly
          - all

permissions:
  contents: write

concurrency:
  group: dashboard-macro-update
  cancel-in-progress: false

jobs:
  update-data:
    runs-on: ubuntu-latest
    timeout-minutes: 15

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.12'

      - name: Installa dipendenze
        run: |
          pip install --upgrade pip
          pip install -r requirements.txt

      - name: Esegui build_dashboard.py
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
        run: |
          echo "Event: ${{ github.event_name }} | Schedule: ${{ github.event.schedule }}"
          if [ "${{ github.event_name }}" = "workflow_dispatch" ]; then
            MODE="${{ github.event.inputs.mode || 'auto' }}"
          else
            MODE="auto"
          fi

          echo "Modalità attiva: $MODE"
          python -u build_dashboard.py --mode "$MODE"

      - name: Commit e push dei file JSON aggiornati
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

          git add data*.json
          if git diff --cached --quiet; then
            echo "Nessuna modifica ai JSON da committare."
          else
            git commit -m "Aggiornamento dati dashboard (${{ github.event_name }})"
            git push
          fi
````

### 3.5 Recenza delle notizie e orari di aggiornamento

Questa sezione spiega due regole:
* quali notizie vengono mostrate;
* come la pagina indica quanto sono aggiornati i dati.

#### Finestre di recenza

Ogni sezione ha due soglie, in giorni:

| Sezione | `giorni_recenti` | `giorni_max` | Dove si configura |
|---|---|---|---|
| Home (Macro) | 2 | 7 | `HOME_GIORNI_RECENTI`, `HOME_GIORNI_MAX` |
| AI, Scienza, Agricoltura, Energia | 4 | 14 | ultimi due valori di ogni voce di `DAILY_JOBS` |
| Normative, Bandi Veneto | 21 | 60 | ultimi due valori di ogni voce di `WEEKLY_JOBS` |

Le finestre di Normative e Bandi sono più ampie perché un bando aperto o una norma in vigore restano utili per settimane.

#### Come viene applicato il filtro

1. **Raccolta (`fetch_rss_news`):**
   * Alle ricerche Google News viene aggiunto `when:Nd` (con N = `giorni_max`), quindi il feed restituisce solo articoli recenti.
   * Le notizie più vecchie di `giorni_max` vengono scartate.
   * Vengono scartate anche le notizie senza data, perché non si può sapere se sono attuali.
   * Le altre vengono ordinate dalla più recente e numerate con un `id`.
2. **Analisi AI:**
   * L'AI riceve ogni notizia con la data, per esempio `2026-12-20 (2 giorni fa)`.
   * Ha l'istruzione di privilegiare gli ultimi `giorni_recenti` giorni.
   * Può includere una notizia più vecchia solo se è ancora molto rilevante; in quel caso la marca `importante: true`.
   * Per ogni notizia restituisce l'`id_fonte`, cioè l'`id` della notizia di partenza.
3. **Post-filtro (`_applica_date_e_filtra`):**
   * Il codice ricollega ogni notizia al feed originale tramite `id_fonte`, o tramite il link se l'id è sbagliato.
   * Da lì copia `pubblicato_iso`: la data **non** viene mai scritta dall'AI, quindi non può essere inventata.
   * Scarta le notizie più vecchie di `giorni_recenti` che non sono `importante`, e quelle che non si riesce a ricollegare a una notizia del feed (senza data).
   * Ordina dalla più recente.

   Lo stesso filtro vale per le operazioni aziendali, che ricevono la data ma non vengono scartate. Vale anche quando l'AI non risponde e la Home mostra le notizie grezze.

Nella pagina ogni notizia mostra la data in forma breve ("oggi 14:20", "ieri", "3 gg fa (19/12)"); la data completa compare passando il mouse. Le notizie tenute perché importanti hanno il badge **Rilevante**.

#### Orari di aggiornamento in `data.json`

Il blocco `aggiornamenti` contiene una voce per ogni gruppo di dati: `meteo`, `tassi`, `indici`, `watchlist`. Ogni voce ha questi campi:

| Campo | Significato |
|---|---|
| `scaricato_alle` | orario (ISO) dell'ultimo download riuscito |
| `riferito_a` | momento a cui si riferisce il dato più recente del gruppo: ultima quotazione, ultima data FRED o CNBC, rilevazione meteo |
| `stato` | `ok`, `parziale` (alcuni elementi mancanti) o `errore` (nessun elemento scaricato) |
| `mercato_aperto` | solo per `indici`: almeno una borsa è in seduta |

Se un gruppo esce con `errore`, lo script (`_gruppo_aggiornato`) mantiene i dati e l'orario del run precedente. Così la pagina non presenta dati vecchi come freschi.

Altri campi con data o fonte:
* **Indici e watchlist:** ogni asset ha `quotazione_alle` (orario della quotazione secondo Yahoo, preso da `regularMarketTime`) e `mercato_aperto` (preso da `currentTradingPeriod`).
* **Dettagli della watchlist** (riquadro sotto il grafico). Tutti i campi seguenti valgono per l'ultima seduta presente nello storico di Yahoo:
  * `apertura`, `min_giorno`, `max_giorno`, `chiusura_prec`;
  * `volume` (quantità scambiate) e `volume_medio_30g`;
  * `capitalizzazione`;
  * `var_1m_pct`, `var_ytd_pct`, `var_1y_pct`;
  * solo per le azioni: `pe_ttm`, `eps_ttm`, `eps_valuta` (letti da `tk.info`).
* **Tassi:** ogni tasso ha `data_rilevazione`, `frequenza` (`giornaliera` o `mensile`) e `fonte` (`FRED` o `CNBC`).
* **Spread:** ha `spread_data` e `spread_frequenza`.
* **Meteo:** ha `rilevato_alle`.

#### Stato delle analisi AI

In `data.json`:

| Campo | Significato |
|---|---|
| `news_ai_aggiornato_alle` | ultima analisi AI della Home riuscita |
| `news_ai_ultimo_tentativo_alle` | ultimo tentativo, anche fallito |
| `news_ai_ultimo_esito` | `ok` oppure il motivo del fallimento |
| `news_ai_modello` | modello che ha prodotto la sintesi |
| `news_ai.solo_rss` | le notizie vengono dai feed RSS, senza AI |
| `news_ai.notizie_aggiornate_alle` | ultimo rinnovo dell'elenco notizie |

In ogni `data_*.json`:

| Campo | Significato |
|---|---|
| `aggiornato_alle` | ultimo rinnovo delle notizie |
| `ai_aggiornato_alle` | ultima analisi AI riuscita |
| `ai_ultimo_tentativo_alle` | ultimo tentativo, anche fallito |
| `ai_ok`, `stato_ai` | esito dell'ultimo tentativo |
| `modello_ai` | modello usato |
| `solo_rss` | le notizie vengono dai feed RSS, senza AI |

#### Barra "Stato dati" e nastri

Sotto l'intestazione, la barra **Stato dati** ha una pillola per ogni gruppo: indici, quotazioni, tassi, meteo, sintesi AI e ogni sezione tematica.
* **Verde:** aggiornato.
* **Ambra:** più vecchio della soglia.
* **Rosso:** ultimo tentativo non riuscito, oppure mai riuscito.

Il tooltip della pillola mostra data completa, modello ed eventuale motivo del fallimento. Un clic apre la sezione.

Sopra ogni contenuto AI non aggiornato compare un nastro a righe **ARCHIVIO** con la data dell'analisi e l'esito dell'ultimo tentativo; il contenuto sotto il nastro viene attenuato. Un nastro **SOLO RSS** indica che l'elenco notizie viene direttamente dai feed. Le notizie oltre la finestra di recenza, o senza data, sono in grigio.

#### Badge nella pagina

Ogni gruppo ha un badge con l'orario del download. Ogni prezzo, tasso e notizia mostra il momento a cui si riferisce, per esempio "● in corso · oggi 21:32", "Chiusura oggi 17:35" o "Dato di ott 2026 · mensile".

Colori dei badge:
* **Grigio:** dato fresco (badge "Ultimo controllo" = ultima esecuzione dello script, non ultimo dato nuovo).
* **Ambra:** dati parziali, oppure nessun download riuscito da più del previsto:
  * 2 ore per mercati, tassi e meteo;
  * 26 ore per la sintesi AI e le sezioni giornaliere;
  * 8 giorni per Normative e Bandi.
* **Rosso:** l'ultimo download (o tentativo AI) non è riuscito e la pagina mostra i dati precedenti.

## 4. Procedura Operativa di Installazione e Deploy

### Passo 1: Ottenere la chiave API gratuita di Google Gemini

1. Vai su **Google AI Studio** (`https://aistudio.google.com/`).
2. Accedi con il tuo account Google e seleziona **Get API key** -> **Create API key**.
3. Copia la chiave generata (piano gratuito senza carta di credito).

### Passo 2: Test in locale (facoltativo ma consigliato)

1. Clona il repository o crea una cartella `dashboard-macro` con i file della sezione 3.
2. Apri il terminale nella cartella e installa le librerie:

   ```bash
   pip install -r requirements.txt
   ```

3. Crea un file `.env` nella cartella con la chiave. Il file è ignorato da git e non viene pubblicato.

   ```text
   GEMINI_API_KEY=LA_TUA_CHIAVE_API
   ```

4. Genera i file JSON. Con `fast` non si usa l'AI; con `all` si aggiorna tutto, ma si consumano 7 richieste della quota giornaliera:

   ```bash
   python build_dashboard.py --mode fast
   python build_dashboard.py --mode all
   ```

5. Avvia un server web locale e apri la dashboard nel browser (`http://localhost:8000`):

   ```bash
   python -m http.server 8000
   ```

### Passo 3: Creazione Repository su GitHub e Caricamento File

1. Crea un nuovo repository su GitHub chiamato `dashboard-macro`. Impostalo come **Public**: così i minuti di GitHub Actions sono gratuiti e illimitati e GitHub Pages è disponibile senza limiti.
2. Carica i file dal terminale:

   ```bash
   git init
   git add .
   git commit -m "Setup completo dashboard macro"
   git branch -M main
   git remote add origin https://github.com/TUO_USERNAME/dashboard-macro.git
   git push -u origin main
   ```

### Passo 4: Configurazione Secret API su GitHub

1. Nel repository GitHub vai su **Settings** -> **Secrets and variables** -> **Actions**.
2. Clicca su **New repository secret**.
3. Inserisci:
   * **Name:** `GEMINI_API_KEY`
   * **Secret:** la chiave API copiata al Passo 1.
4. Salva con **Add secret**.

### Passo 5: Attivazione GitHub Actions e GitHub Pages

1. Vai nella scheda **Actions** del repository e seleziona **Aggiorna Dashboard Macro**. Clicca su **Run workflow**, scegli la modalità `all` e avvia il primo aggiornamento completo.
2. Vai su **Settings** -> **Pages**:
   * In **Source**, seleziona **Deploy from a branch**.
   * Scegli branch **`main`** e cartella **`/(root)`**, poi clicca su **Save**.
3. Dopo 1-2 minuti la dashboard sarà raggiungibile all'URL:
   `https://TUO_USERNAME.github.io/dashboard-macro/`

Nota: il workflow fa commit dei file `data*.json` su `main` ogni 30 minuti. Prima di fare push di modifiche al codice, esegui `git pull` per allinearti.

## 5. Guida alle Future Personalizzazioni

### Aggiungere o rimuovere asset nella Watchlist e soglia Alert

* Modifica il dizionario `WATCHLIST_TICKERS` in `build_dashboard.py` usando i simboli di Yahoo Finance (es. `ENEL.MI`, `UCG.MI`, `SWDA.MI`).
* Modifica `ALERT_THRESHOLD_PCT = 2.0` per cambiare la soglia percentuale che attiva l'icona `⚡` accanto alla variazione giornaliera.
* Lo script legge P/E ed EPS (ttm) solo per gli asset con `"categoria": "Azioni"`, con una chiamata in più a Yahoo per ciascuno (`_fondamentali`). Se la chiamata fallisce, i due campi restano vuoti e gli altri dati dell'asset restano validi.
* Per valute e materie prime Yahoo non fornisce capitalizzazione, P/E ed EPS. Per le valute mancano anche le quantità scambiate. Nella pagina queste voci compaiono come "—".

### Aggiungere o modificare Indici di Riferimento

Modifica `MARKET_INDICES` in `build_dashboard.py`, per esempio aggiungendo `^GDAXI` per il DAX tedesco o `^N225` per il Nikkei 225.

### Aggiungere tassi o rendimenti

Aggiungi una voce a `FRED_RATES_SERIES` con `id` della serie FRED, `nome`, `area`, `nota` e `frequenza` (`giornaliera` o `mensile`). Prima controlla su `https://fred.stlouisfed.org/` la frequenza effettiva della serie: molte serie europee sono mensili. Per avere anche il dato giornaliero da CNBC, aggiungi in `RENDIMENTI_GIORNALIERI` la coppia `id FRED -> simbolo CNBC`, per esempio `"FR10Y-FR"` per l'OAT francese.

Il servizio CNBC è pubblico ma non documentato e potrebbe cambiare senza preavviso. Se smette di funzionare:
* nel log del workflow compare la riga `[Tassi] Rendimenti giornalieri non disponibili, uso il dato mensile FRED`;
* le card dei tassi mostrano "mensile · FRED".

### Cambiare le finestre di recenza delle notizie

Vedi la tabella in 3.5: modifica `HOME_GIORNI_RECENTI` / `HOME_GIORNI_MAX` per la Home, oppure gli ultimi due valori di ogni voce in `DAILY_JOBS` e `WEEKLY_JOBS`.

### Cambiare località del Meteo

Modifica le costanti `ALONTE_LAT`, `ALONTE_LON` e la stringa `"localita"` dentro `fetch_meteo` in `build_dashboard.py`.

### Aggiungere o sostituire fonti RSS

* **Home:** lista `RSS_FEEDS`.
* **Sezioni tematiche:** liste `RSS_AI`, `RSS_SCIENZA`, `RSS_AGRICOLTURA`, `RSS_ENERGIA`, `RSS_NORMATIVE`, `RSS_BANDI_VENETO`.

Puoi creare feed mirati su Google News usando:
`https://news.google.com/rss/search?q=PAROLA1+PAROLA2&hl=it&gl=IT&ceid=IT:it`

Non serve aggiungere `when:`, che lo script inserisce da solo. Se una testata cambia indirizzo, nel log compare `[RSS] Feed non disponibile (...): 404`. Il nuovo indirizzo di solito si trova nella pagina RSS della testata. Per esempio, nel dicembre 2026 Il Sole 24 Ore e ANSA Scienza sono passati a `/rss/finanza.xml` e `scienzaetecnica_rss.xml`.

## 6. Funzionalità Integrate

* [x] **Tassi di riferimento, Spread BTP-Bund giornaliero e Tasso di interesse reale stimato.** Comprende BCE e Fed al netto dell'inflazione annua ufficiale FRED. Ogni tasso indica data, frequenza e fonte.
* [x] **Striscia Indici Azionari & Volatilità (VIX)** con indicatore del regime di volatilità e orario della quotazione ("in corso" o "chiusura").
* [x] **Grafici storici interattivi a 30 giorni** sulla watchlist tramite Chart.js, con soglie di variazione (`ALERT_THRESHOLD_PCT`).
* [x] **Watchlist con capitalizzazione e dettagli del titolo.** La tabella scorre in orizzontale con la colonna Asset bloccata. Sotto il grafico ci sono:
  * dati della seduta (apertura, minimo, massimo, chiusura precedente);
  * volumi (ultima seduta e media a 30 giorni);
  * fondamentali (capitalizzazione, P/E ed EPS ttm);
  * performance a 1 mese, da inizio anno e a 1 anno;
  * range a 52 settimane, con la posizione del prezzo.
* [x] **Previsioni e Aspettative AI** su borse, banche centrali e valute/materie prime.
* [x] **Box "Concetto Economico del Giorno"** con spiegazione universitaria collegata alle notizie odierne.
* [x] **Bilancio della settimana** nel weekend.
* [x] **Sei sezioni tematiche**: AI, Scienza, Agricoltura, Energia, Normative, Bandi Veneto.
* [x] **Solo notizie recenti, con data**: finestre di recenza per sezione e badge "Rilevante" per le notizie meno recenti ma ancora importanti.
* [x] **Orario di aggiornamento per ogni gruppo di dati**, con badge colorati: dato fresco, vecchio o download fallito.
* [x] **Robustezza**: se l'AI o un download falliscono, si mantengono i dati precedenti senza presentarli come aggiornati.
