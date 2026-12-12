# Manuale Tecnico: Dashboard Macro, Mercati & News AI (Costo Zero)

Questo documento raccoglie l'architettura, il codice sorgente completo e le istruzioni operative per creare, pubblicare e mantenere una dashboard web personale e pubblica a costo zero (0 €), aggiornata automaticamente tramite Python, Google Gemini API (Free Tier), GitHub Actions e GitHub Pages.

## 1. Architettura del Progetto

Il sistema separa la raccolta ed elaborazione dei dati (backend serverless schedulato) dalla visualizzazione (frontend statico ultra-leggero):

* **Raccolta Dati (Gratuita):**
  * **Meteo:** Open-Meteo API (nessuna API key richiesta).
  * **Tassi, Rendimenti e Inflazione:** FRED — Federal Reserve Bank of St. Louis (CSV pubblici diretti senza API key) con calcolo automatico dello **Spread BTP-Bund** e del **Tasso di interesse reale stimato** ($r \approx i - \pi$).
  * **Indici Azionari, Volatilità (VIX) & Watchlist Mercati:** libreria `yfinance` con salvataggio dello storico a 30 giorni per grafici interattivi e soglie di variazione.
  * **Notizie, Operazioni Aziendali, Appuntamenti & Aspettative:** feed RSS istituzionali e Google News RSS.
* **Intelligenza Artificiale (Gratuita):** Google Gemini API (`gemini-3.8-flash` su Google AI Studio Free Tier) con *Structured Outputs* (Pydantic) per:
  * filtrare e riassumere le notizie;
  * estrarre i prossimi appuntamenti macroeconomici;
  * isolare le **Operazioni Aziendali** (M&A, OPA, trimestrali rilevanti);
  * sintetizzare le **Previsioni e Aspettative di mercato** su indici, tassi e valute;
  * generare un **Box Concetto Economico del Giorno** collegato all'attualità.
* **Automazione & Hosting (Gratuiti):**
  * **GitHub Actions:** esegue lo script Python ogni 30 minuti e aggiorna `data.json`.
  * **GitHub Pages:** pubblica `index.html` sul web leggendo `data.json`.

## 2. Struttura del Repository

```text
dashboard-macro/
├── .github/
│   └── workflows/
│       └── update.yml       # Automazione aggiornamento ogni 30 minuti
├── build_dashboard.py       # Script Python raccolta dati + analisi AI completa
├── index.html               # Frontend web (HTML + Tailwind CSS + Chart.js + JS)
├── requirements.txt         # Dipendenze Python
└── data.json                # File dati generato automaticamente
```

## 3. Codice Sorgente dei File

### 3.1 `requirements.txt`

```text
requests
feedparser
yfinance
pydantic
google-genai
```

### 3.2 `build_dashboard.py`

```python
import csv
from datetime import datetime, timezone
import io
import json
import os
from typing import Literal

import feedparser
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import requests
import yfinance as yf

# ==============================================================================
# 1. CONFIGURAZIONE INIZIALE
# ==============================================================================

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
        "nome": "Tasso Depositi BCE",
        "area": "Eurozona",
        "nota": "Tasso di riferimento principale BCE",
    },
    {
        "id": "DFF",
        "nome": "Fed Funds Rate",
        "area": "USA",
        "nota": "Tasso effettivo Federal Reserve",
    },
    {
        "id": "IRLTLT01ITM156N",
        "nome": "BTP 10 Anni (Rendimento)",
        "area": "Italia",
        "nota": "Titolo di Stato decennale italiano",
    },
    {
        "id": "IRLTLT01DEM156N",
        "nome": "Bund 10 Anni (Rendimento)",
        "area": "Germania",
        "nota": "Benchmark decennale area Euro",
    },
    {
        "id": "DGS10",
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
    # Economia e finanza (Italia / Mondo)
    "https://www.ilsole24ore.com/rss/economia.xml",
    "https://www.ilsole24ore.com/rss/finanza-e-mercati.xml",
    "https://news.google.com/rss/search?q=economia+tassi+BCE+Fed+inflazione&hl=it&gl=IT&ceid=IT:it",
    # Operazioni aziendali rilevanti (M&A, OPA, fusioni, bilanci)
    "https://news.google.com/rss/search?q=(acquisizione+OR+fusione+OR+OPA+OR+trimestrale+OR+dividendo)+borsa+aziende&hl=it&gl=IT&ceid=IT:it",
    # Politica essenziale con impatto economico/istituzionale
    "https://news.google.com/rss/search?q=(governo+OR+parlamento+OR+UE+OR+dazi+OR+manovra)+economia+fisco&hl=it&gl=IT&ceid=IT:it",
    # Prossimi appuntamenti macroeconomici e riunioni banche centrali
    "https://news.google.com/rss/search?q=(riunione+BCE+OR+riunione+Fed+OR+dati+inflazione+OR+PIL+Eurozona+OR+calendario+economico)+settimana&hl=it&gl=IT&ceid=IT:it",
    # Previsioni, outlook e aspettative su borse, tassi e valute
    "https://news.google.com/rss/search?q=(previsioni+OR+outlook+OR+attese+OR+taglio+tassi+OR+target)+borse+BCE+Fed+euro+dollaro&hl=it&gl=IT&ceid=IT:it",
]

GEMINI_MODEL = "gemini-3.8-flash"
MAX_RAW_ITEMS = 65
MAX_OUTPUT_NEWS = 18


# ==============================================================================
# 2. SCHEMA DI OUTPUT STRUTTURATO PER GEMINI
# ==============================================================================


class NotiziaFiltrata(BaseModel):
  titolo: str = Field(description="Titolo chiaro e conciso in italiano")
  riassunto: str = Field(
      description="Sintesi in 1-2 frasi del fatto e dell'impatto economico"
  )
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
  evento: str = Field(
      description="Nome dell'evento macro (es. Decisione tassi BCE, Dato inflazione CPI USA)"
  )
  importanza: Literal["Alta", "Media"]
  perche_conta: str = Field(
      description="Spiegazione sintetica in 1 frase dell'impatto su tassi o mercati"
  )


class AspettativeMercato(BaseModel):
  indici_azioni: str = Field(
      description="Sintesi in 2 frasi su attese, driver e rischi per gli indici azionari"
  )
  tassi_banche_centrali: str = Field(
      description="Sintesi in 2 frasi sulle aspettative di mercato su prossime mosse BCE e Fed"
  )
  valute_materie_prime: str = Field(
      description="Sintesi in 2 frasi su scenario atteso per EUR/USD, Yen, Oro e materie prime"
  )


class ConcettoEconomico(BaseModel):
  termine: str = Field(description="Nome del concetto economico o finanziario collegato all'attualità del giorno")
  spiegazione: str = Field(
      description="Spiegazione chiara e rigorosa in 3-4 righe adatta a studenti universitari di economia"
  )
  collegamento_oggi: str = Field(
      description="1 frase che collega il concetto a una notizia o dato reale di oggi"
  )


class RisultatoAnalisiAI(BaseModel):
  sintesi_giornata: str = Field(
      description="Breve quadro di 2-3 righe su mercati, macro e temi chiave"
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
    resp = requests.get(url, params=params, timeout=15)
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

    return {
        "localita": "Alonte (VI)",
        "coordinate": {"lat": lat, "lon": lon},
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
# 4. RACCOLTA TASSI, INFLAZIONE E TASSO REALE STIMATO (FRED CSV PUBBLICI)
# ==============================================================================


def fetch_fred_rows(series_id: str) -> list[tuple[str, float]]:
  url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
  resp = requests.get(url, timeout=15)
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


def fetch_tassi_e_reali(series_list: list[dict], inflation_map: dict) -> dict:
  tassi = []
  by_id = {}

  for s in series_list:
    record = {
        "id": s["id"],
        "nome": s["nome"],
        "area": s["area"],
        "nota": s["nota"],
        "valore_pct": None,
        "variazione_pt": None,
        "data_rilevazione": None,
        "errore": None,
    }
    try:
      rows = fetch_fred_rows(s["id"])
      if rows:
        last_date, last_val = rows[-1]
        prev_val = rows[-2][1] if len(rows) >= 2 else None
        delta = round(last_val - prev_val, 3) if prev_val is not None else None
        record["valore_pct"] = round(last_val, 3)
        record["data_rilevazione"] = last_date
        record["variazione_pt"] = delta
        by_id[s["id"]] = round(last_val, 3)
    except Exception as exc:
      record["errore"] = str(exc)

    tassi.append(record)

  # Spread BTP-Bund in punti base
  spread_bps = None
  if "IRLTLT01ITM156N" in by_id and "IRLTLT01DEM156N" in by_id:
    spread_bps = round((by_id["IRLTLT01ITM156N"] - by_id["IRLTLT01DEM156N"]) * 100)

  # Calcolo Inflazione YoY (%) e Tasso Reale Ex-Post (Tasso nominale - Inflazione YoY)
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
      rows = fetch_fred_rows(cpi_id)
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
      "tassi_reali": tassi_reali,
  }


# ==============================================================================
# 5. RACCOLTA INDICI, VIX E WATCHLIST CON STORICO 30 GIORNI (YFINANCE)
# ==============================================================================


def fetch_market_indices(indices_map: dict) -> list[dict]:
  risultati = []
  for symbol, meta in indices_map.items():
    item = {
        "ticker": symbol,
        "nome": meta["nome"],
        "area": meta["area"],
        "prezzo": None,
        "variazione_pct": None,
        "regime_vix": None,
    }
    try:
      tk = yf.Ticker(symbol)
      hist = tk.history(period="10d")
      if hist is not None and not hist.empty and "Close" in hist.columns:
        closes = hist["Close"].dropna()
        if len(closes) >= 1:
          ultimo = float(closes.iloc[-1])
          item["prezzo"] = round(ultimo, 2)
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
    risultati.append(item)
  return risultati


def fetch_watchlist(tickers_map: dict) -> list[dict]:
  risultati = []
  for symbol, meta in tickers_map.items():
    item = {
        "ticker": symbol,
        "nome": meta["nome"],
        "categoria": meta["categoria"],
        "prezzo": None,
        "variazione_pct": None,
        "variazione_assoluta": None,
        "valuta": None,
        "min_52w": None,
        "max_52w": None,
        "alert_soglia": False,
        "storico_30d": [],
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

          item["min_52w"] = round(float(closes.min()), 4)
          item["max_52w"] = round(float(closes.max()), 4)

          # Serie storica ultimi 30 giorni di borsa per grafico interattivo
          recent = closes.tail(30)
          item["storico_30d"] = [
              {"data": idx.strftime("%Y-%m-%d"), "chiusura": round(float(val), 4)}
              for idx, val in recent.items()
          ]

      fast = getattr(tk, "fast_info", None)
      if fast:
        valuta = getattr(fast, "currency", None)
        if valuta:
          item["valuta"] = valuta
        if item["prezzo"] is None:
          lp = getattr(fast, "last_price", None)
          if lp is not None:
            item["prezzo"] = round(float(lp), 4)

    except Exception as exc:
      item["errore"] = str(exc)

    risultati.append(item)

  return risultati


# ==============================================================================
# 6. RACCOLTA FEED RSS
# ==============================================================================


def fetch_rss_news(feed_urls: list[str], max_items: int = MAX_RAW_ITEMS) -> list[dict]:
  viste = set()
  raccolte = []

  for url in feed_urls:
    try:
      parsed = feedparser.parse(url)
      feed_title = parsed.feed.get("title", "RSS")
      for entry in parsed.entries:
        titolo = (entry.get("title") or "").strip()
        link = (entry.get("link") or "").strip()
        chiave = titolo.lower() or link
        if not chiave or chiave in viste:
          continue
        viste.add(chiave)

        raccolte.append({
            "titolo": titolo,
            "link": link,
            "fonte": entry.get("source", {}).get("title")
            if isinstance(entry.get("source"), dict)
            else feed_title,
            "pubblicato": entry.get("published", ""),
            "estratto": (entry.get("summary") or "")[:400],
        })

        if len(raccolte) >= max_items:
          return raccolte
    except Exception:
      continue

  return raccolte


# ==============================================================================
# 7. ANALISI COMPLETA CON GEMINI API
# ==============================================================================


def analizza_con_gemini(raw_news: list[dict], oggi_str: str) -> dict:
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

  if not raw_news:
    return {
        "sintesi_giornata": "Nessuna notizia grezza recuperata dai feed RSS.",
        "notizie": [],
        "operazioni_evidenza": [],
        "appuntamenti_macro": [],
        "aspettative_mercato": fallback_aspettative,
        "concetto_del_giorno": fallback_concetto,
    }

  api_key = os.getenv("GEMINI_API_KEY")
  if not api_key:
    return {
        "sintesi_giornata": "GEMINI_API_KEY non impostata: mostro notizie non filtrate.",
        "notizie": [
            {
                "titolo": n["titolo"],
                "riassunto": n["estratto"] or n["titolo"],
                "categoria": "Economia",
                "area": "Italia",
                "sentiment": "Neutro",
                "fonte": n["fonte"],
                "link": n["link"],
            }
            for n in raw_news[:MAX_OUTPUT_NEWS]
        ],
        "operazioni_evidenza": [],
        "appuntamenti_macro": [],
        "aspettative_mercato": fallback_aspettative,
        "concetto_del_giorno": fallback_concetto,
    }

  client = genai.Client(api_key=api_key)

  prompt = f"""
Data odierna: {oggi_str}.
Sei un analista economico e finanziario che prepara una dashboard per un imprenditore
e per due studenti universitari di economia.

Analizza l'elenco di notizie RSS in ingresso (in formato JSON) e produci:
1. "notizie": rimuovi duplicati e cronaca minore; seleziona fino a {MAX_OUTPUT_NEWS} notizie rilevanti negli ambiti:
   - Economia
   - Tassi & Politica Monetaria
   - Operazioni Aziendali
   - Politica Essenziale
   Per ciascuna scrivi un riassunto chiaro in 1-2 frasi in italiano, mantenendo esattamente il "link" originale.
2. "operazioni_evidenza": estrai fino a 4 operazioni aziendali straordinarie di grande rilevanza
   (M&A, fusioni, acquisizioni, OPA, IPO, trimestrali fuori dalle attese o cambi ai vertici) evidenziando
   società coinvolte, tipologia, dettagli e impatto atteso.
3. "appuntamenti_macro": estrai fino a 6 prossimi appuntamenti macroeconomici o riunioni di banche centrali
   che risultano imminenti dalle notizie. Non inventare date se non presenti nel testo.
4. "aspettative_mercato": sintetizza le attese e il consenso degli operatori su:
   - indici_azioni (outlook borse e settori)
   - tassi_banche_centrali (attese su prossime mosse BCE e Fed)
   - valute_materie_prime (attese su EUR/USD, Yen, Oro/energia)
5. "concetto_del_giorno": scegli un concetto tecnico di economia o finanza collegato alle notizie di oggi,
   spiegalo in modo chiaro e universitario in 3-4 righe e collegalo a un fatto del giorno.
6. "sintesi_giornata": breve quadro di 2-3 righe sui temi chiave della giornata.

Notizie in ingresso:
{json.dumps(raw_news, ensure_ascii=False)}
"""

  try:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RisultatoAnalisiAI,
            temperature=0.2,
        ),
    )
    parsed_result = RisultatoAnalisiAI.model_validate_json(response.text)
    return parsed_result.model_dump()
  except Exception as exc:
    return {
        "sintesi_giornata": f"Analisi AI non disponibile in questo ciclo: {exc}",
        "notizie": [
            {
                "titolo": n["titolo"],
                "riassunto": n["estratto"] or n["titolo"],
                "categoria": "Economia",
                "area": "Italia",
                "sentiment": "Neutro",
                "fonte": n["fonte"],
                "link": n["link"],
            }
            for n in raw_news[:MAX_OUTPUT_NEWS]
        ],
        "operazioni_evidenza": [],
        "appuntamenti_macro": [],
        "aspettative_mercato": fallback_aspettative,
        "concetto_del_giorno": fallback_concetto,
    }


# ==============================================================================
# 8. ESECUZIONE E SALVATAGGIO IN data.json
# ==============================================================================


def main() -> None:
  now_utc = datetime.now(timezone.utc)
  oggi_str = now_utc.strftime("%Y-%m-%d")

  meteo = fetch_meteo(ALONTE_LAT, ALONTE_LON, TIMEZONE)
  tassi = fetch_tassi_e_reali(FRED_RATES_SERIES, FRED_INFLATION_SERIES)
  indici = fetch_market_indices(MARKET_INDICES)
  watchlist = fetch_watchlist(WATCHLIST_TICKERS)
  raw_news = fetch_rss_news(RSS_FEEDS, max_items=MAX_RAW_ITEMS)
  ai_output = analizza_con_gemini(raw_news, oggi_str)

  output = {
      "aggiornato_alle": now_utc.isoformat(),
      "soglia_alert_pct": ALERT_THRESHOLD_PCT,
      "meteo": meteo,
      "tassi": tassi,
      "indici": indici,
      "watchlist": watchlist,
      "news_ai": ai_output,
  }

  with open("data.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

  print(
      f"Completato: {len(indici)} indici, {len(tassi.get('elenco', []))} tassi, "
      f"{len(watchlist)} asset, {len(ai_output.get('notizie', []))} notizie salvate in data.json"
  )


if __name__ == "__main__":
  main()
```

### 3.3 `index.html`

```html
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
        <p id="last-update" class="text-xs text-slate-400 mt-0.5">
          In attesa dei dati...
        </p>
      </div>
      <div class="flex items-center gap-2">
        <button
          id="refresh-btn"
          type="button"
          class="px-3.5 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 active:bg-sky-700 text-white text-sm font-medium transition cursor-pointer"
        >
          Aggiorna vista
        </button>
      </div>
    </div>
  </header>

  <main class="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">

    <!-- BANNER ERRORE / AVVISO -->
    <div id="alert-box" class="hidden rounded-xl border border-amber-500/40 bg-amber-950/40 text-amber-200 px-4 py-3 text-sm"></div>

    <!-- STRISCIA INDICI PRINCIPALI & VIX -->
    <section aria-label="Indici principali e volatilità">
      <div id="indices-strip" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        <!-- Popolato via JS -->
      </div>
    </section>

    <!-- FASCIA 1: METEO + SINTESI AI -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">

      <!-- METEO ALONTE -->
      <div class="lg:col-span-5 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between">
        <div>
          <div class="flex items-center justify-between mb-3">
            <div>
              <span class="text-xs uppercase tracking-wider text-sky-400 font-semibold">Meteo Locale</span>
              <h2 id="meteo-location" class="text-lg font-semibold text-white">Alonte (VI)</h2>
            </div>
            <span class="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
              Open-Meteo
            </span>
          </div>

          <div class="flex items-baseline gap-4 my-3">
            <span id="meteo-temp" class="text-4xl font-bold text-white">--°C</span>
            <div class="text-xs text-slate-400 space-y-0.5">
              <p id="meteo-feels">Percepita: --°C</p>
              <p id="meteo-humidity-wind">Umidità: --% · Vento: -- km/h</p>
            </div>
          </div>
        </div>

        <div id="meteo-forecast" class="grid grid-cols-5 gap-2 pt-3 border-t border-bordercard text-center text-xs">
          <!-- Popolato via JS -->
        </div>
      </div>

      <!-- SINTESI GIORNATA AI -->
      <div class="lg:col-span-7 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between">
        <div>
          <div class="flex items-center justify-between mb-2">
            <span class="text-xs uppercase tracking-wider text-emerald-400 font-semibold">Briefing AI</span>
            <span id="news-count-badge" class="text-xs text-slate-400">0 notizie selezionate</span>
          </div>
          <h2 class="text-lg font-semibold text-white mb-2">Quadro della Giornata</h2>
          <p id="ai-summary" class="text-sm sm:text-base text-slate-300 leading-relaxed">
            Caricamento sintesi...
          </p>
        </div>

        <!-- LINK RAPIDI ISTITUZIONALI -->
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

    <!-- FASCIA 2: TASSI NOMINALI, TASSI REALI & APPUNTAMENTI MACRO -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">

      <!-- TASSI E RENDIMENTI + TASSI REALI -->
      <div class="lg:col-span-7 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between space-y-4">
        <div>
          <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <span class="text-xs uppercase tracking-wider text-indigo-400 font-semibold">Politica Monetaria &amp; Obbligazioni</span>
              <h2 class="text-lg font-semibold text-white">Tassi di Riferimento e Rendimenti</h2>
            </div>
            <div id="spread-badge" class="px-3 py-1 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-300">
              Spread BTP-Bund: <strong class="text-white">-- pb</strong>
            </div>
          </div>

          <div id="rates-grid" class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
            <!-- Popolato via JS -->
          </div>
        </div>

        <!-- TASSI REALI STIMATI -->
        <div class="pt-3 border-t border-bordercard">
          <div class="flex items-center justify-between mb-2.5">
            <h3 class="text-xs uppercase tracking-wider text-teal-400 font-semibold">
              Tasso di Interesse Reale Stimato (Nominale − Inflazione YoY)
            </h3>
          </div>
          <div id="real-rates-grid" class="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <!-- Popolato via JS -->
          </div>
        </div>
      </div>

      <!-- CALENDARIO APPUNTAMENTI MACRO -->
      <div class="lg:col-span-5 rounded-2xl bg-cardbg border border-bordercard p-5 flex flex-col justify-between">
        <div>
          <div class="flex items-center justify-between mb-4">
            <div>
              <span class="text-xs uppercase tracking-wider text-rose-400 font-semibold">Market Movers</span>
              <h2 class="text-lg font-semibold text-white">Prossimi Appuntamenti Macro</h2>
            </div>
            <span id="macro-events-count" class="text-xs text-slate-400">0 eventi</span>
          </div>

          <div id="macro-events-list" class="space-y-3">
            <!-- Popolato via JS -->
          </div>
        </div>
      </div>

    </section>

    <!-- FASCIA 3: WATCHLIST ASSET + GRAFICO STORICO 30 GIORNI -->
    <section class="rounded-2xl bg-cardbg border border-bordercard p-5 space-y-5">
      <div class="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <span class="text-xs uppercase tracking-wider text-amber-400 font-semibold">Mercati &amp; Asset</span>
          <h2 class="text-lg font-semibold text-white">Watchlist Personale <span class="text-xs font-normal text-slate-400">(clicca su un asset per il grafico a 30 giorni)</span></h2>
        </div>

        <div class="flex flex-col sm:flex-row gap-2.5">
          <select
            id="category-filter"
            aria-label="Filtra categoria asset"
            class="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-200 focus:outline-none focus:border-sky-500"
          >
            <option value="TUTTE">Tutte le categorie</option>
            <option value="Azioni">Azioni</option>
            <option value="Valute">Valute</option>
            <option value="Materie Prime">Materie Prime</option>
          </select>

          <input
            id="asset-search"
            type="text"
            placeholder="Cerca asset o ticker..."
            class="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:border-sky-500"
          />
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <!-- TABELLA ASSET -->
        <div class="lg:col-span-7 overflow-x-auto">
          <table class="w-full text-left border-collapse">
            <thead>
              <tr class="border-b border-bordercard text-xs uppercase tracking-wider text-slate-400">
                <th class="py-3 px-3">Asset</th>
                <th class="py-3 px-3">Categoria</th>
                <th class="py-3 px-3 text-right">Prezzo</th>
                <th class="py-3 px-3 text-right">Var. %</th>
                <th class="py-3 px-3 text-right hidden sm:table-cell">Range 52s</th>
              </tr>
            </thead>
            <tbody id="watchlist-body" class="divide-y divide-bordercard/70 text-sm">
              <!-- Popolato via JS -->
            </tbody>
          </table>
        </div>

        <!-- PANNELLO GRAFICO STORICO 30G -->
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
        </div>
      </div>
    </section>

    <!-- FASCIA 4: ASPETTATIVE DI MERCATO + CONCETTO ECONOMICO DEL GIORNO -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-6">

      <!-- PREVISIONI E ASPETTATIVE DI BORSA, TASSI E VALUTE -->
      <div class="lg:col-span-8 rounded-2xl bg-cardbg border border-bordercard p-5">
        <div class="mb-4">
          <span class="text-xs uppercase tracking-wider text-cyan-400 font-semibold">Consensus &amp; Scenario AI</span>
          <h2 class="text-lg font-semibold text-white">Previsioni e Aspettative su Borse, Tassi e Valute</h2>
        </div>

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

      <!-- BOX CONCETTO ECONOMICO DEL GIORNO -->
      <div class="lg:col-span-4 rounded-2xl bg-gradient-to-br from-slate-900 to-indigo-950/40 border border-indigo-800/40 p-5 flex flex-col justify-between">
        <div>
          <span class="text-xs uppercase tracking-wider text-indigo-300 font-semibold">Angolo Studio · Glossario AI</span>
          <h2 id="concept-term" class="text-lg font-bold text-white mt-1 mb-2">Concetto del Giorno</h2>
          <p id="concept-explanation" class="text-xs sm:text-sm text-slate-200 leading-relaxed">
            Caricamento...
          </p>
        </div>
        <div class="mt-4 pt-3 border-t border-indigo-800/40">
          <p id="concept-link" class="text-xs text-indigo-200/90 italic">
            —
          </p>
        </div>
      </div>

    </section>

    <!-- FASCIA 5: OPERAZIONI AZIENDALI IN EVIDENZA -->
    <section class="rounded-2xl bg-cardbg border border-bordercard p-5">
      <div class="flex items-center justify-between mb-4">
        <div>
          <span class="text-xs uppercase tracking-wider text-orange-400 font-semibold">Finanza Straordinaria &amp; Corporate</span>
          <h2 class="text-lg font-semibold text-white">Operazioni Aziendali in Evidenza (M&amp;A, OPA, Trimestrali)</h2>
        </div>
      </div>

      <div id="deals-grid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <!-- Popolato via JS -->
      </div>
    </section>

    <!-- FASCIA 6: RASSEGNA NOTIZIE FILTRATA DALL'AI -->
    <section class="rounded-2xl bg-cardbg border border-bordercard p-5">
      <div class="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 mb-5">
        <div>
          <span class="text-xs uppercase tracking-wider text-purple-400 font-semibold">Rassegna Selezionata</span>
          <h2 class="text-lg font-semibold text-white">Notizie Economiche, Aziendali &amp; Politica</h2>
        </div>

        <div id="news-filters" class="flex flex-wrap gap-2">
          <button data-cat="TUTTE" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-sky-600 text-white cursor-pointer">
            Tutte
          </button>
          <button data-cat="Economia" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">
            Economia
          </button>
          <button data-cat="Tassi & Politica Monetaria" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">
            Tassi &amp; Monetaria
          </button>
          <button data-cat="Operazioni Aziendali" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">
            Operazioni Aziendali
          </button>
          <button data-cat="Politica Essenziale" type="button" class="news-filter-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer">
            Politica Essenziale
          </button>
        </div>
      </div>

      <div id="news-grid" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        <!-- Popolato via JS -->
      </div>
    </section>

  </main>

  <script>
    let dashboardData = null;
    let selectedNewsCategory = 'TUTTE';
    let selectedTicker = null;
    let historyChartInstance = null;

    const nf2 = new Intl.NumberFormat('it-IT', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2
    });

    const nf4 = new Intl.NumberFormat('it-IT', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 4
    });

    function formatPrice(val) {
      if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
      const num = Number(val);
      return Math.abs(num) < 10 ? nf4.format(num) : nf2.format(num);
    }

    function formatDateShort(isoDate) {
      if (!isoDate) return '—';
      const d = new Date(isoDate + 'T00:00:00');
      if (Number.isNaN(d.getTime())) return isoDate;
      return d.toLocaleDateString('it-IT', { weekday: 'short', day: '2-digit', month: '2-digit' });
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

    function renderIndices(indici) {
      const strip = document.getElementById('indices-strip');
      strip.innerHTML = '';
      const list = Array.isArray(indici) ? indici : [];

      list.forEach((idx) => {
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
        const percepita = curr.percepita_c !== null && curr.percepita_c !== undefined
          ? `${nf2.format(curr.percepita_c).replace(',00', '')}°C`
          : '—';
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
      const giorni = Array.isArray(meteo.previsioni_5_giorni) ? meteo.previsioni_5_giorni : [];

      giorni.forEach((g) => {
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

    function renderTassi(tassiData) {
      const grid = document.getElementById('rates-grid');
      const realGrid = document.getElementById('real-rates-grid');
      const spreadBadge = document.getElementById('spread-badge');
      grid.innerHTML = '';
      realGrid.innerHTML = '';

      if (!tassiData) return;

      const spread = tassiData.spread_btp_bund_bps;
      if (spread !== null && spread !== undefined && !Number.isNaN(Number(spread))) {
        spreadBadge.innerHTML = `Spread BTP-Bund: <strong class="text-indigo-300 font-mono">${spread} pb</strong>`;
      } else {
        spreadBadge.innerHTML = `Spread BTP-Bund: <strong class="text-slate-400">—</strong>`;
      }

      const elenco = Array.isArray(tassiData.elenco) ? tassiData.elenco : [];
      elenco.forEach((r) => {
        const card = document.createElement('div');
        card.className = 'rounded-xl bg-slate-900/80 border border-slate-800 p-3.5 flex flex-col justify-between';

        const valStr = r.valore_pct !== null && r.valore_pct !== undefined
          ? `${nf2.format(Number(r.valore_pct))}%`
          : '—';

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
            <div class="text-[11px] text-slate-500 mt-0.5">${r.data_rilevazione ? `Ril. ${r.data_rilevazione}` : ''}</div>
          </div>
        `;
        grid.appendChild(card);
      });

      const reali = Array.isArray(tassiData.tassi_reali) ? tassiData.tassi_reali : [];
      reali.forEach((rr) => {
        const card = document.createElement('div');
        card.className = 'rounded-xl bg-slate-900/80 border border-teal-800/40 p-3 flex items-center justify-between gap-3';

        const realStr = rr.tasso_reale_pct !== null && rr.tasso_reale_pct !== undefined
          ? `${rr.tasso_reale_pct > 0 ? '+' : ''}${nf2.format(Number(rr.tasso_reale_pct))}%`
          : '—';
        const nomStr = rr.tasso_nominale_pct !== null && rr.tasso_nominale_pct !== undefined
          ? `${nf2.format(Number(rr.tasso_nominale_pct))}%`
          : '—';
        const infStr = rr.inflazione_yoy_pct !== null && rr.inflazione_yoy_pct !== undefined
          ? `${nf2.format(Number(rr.inflazione_yoy_pct))}%`
          : '—';

        card.innerHTML = `
          <div>
            <div class="text-xs font-semibold text-white">${rr.area} · ${rr.tasso_nominale_nome || ''}</div>
            <div class="text-[11px] text-slate-400 mt-0.5">Nominale ${nomStr} − Inflazione ${infStr}</div>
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
        list.innerHTML = `
          <div class="rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-400">
            Nessun appuntamento macro imminente estratto dalle notizie odierne.
          </div>
        `;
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
            <span class="text-[10px] font-semibold px-2 py-0.5 rounded border ${impBadge}">
              Impatto ${ev.importanza || 'Media'}
            </span>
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

      const storico = Array.isArray(asset.storico_30d) ? asset.storico_30d : [];
      const labels = storico.map((p) => p.data.slice(5));
      const values = storico.map((p) => p.chiusura);

      const isUp = values.length >= 2 && values[values.length - 1] >= values[0];
      const lineColor = isUp ? '#34d399' : '#fb7185';
      const fillColor = isUp ? 'rgba(52, 211, 153, 0.12)' : 'rgba(251, 113, 133, 0.12)';

      const ctx = document.getElementById('asset-history-chart').getContext('2d');
      if (historyChartInstance) {
        historyChartInstance.destroy();
      }

      historyChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
          labels,
          datasets: [{
            label: asset.nome,
            data: values,
            borderColor: lineColor,
            backgroundColor: fillColor,
            borderWidth: 2,
            pointRadius: 2,
            pointHoverRadius: 4,
            fill: true,
            tension: 0.25
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (context) => `Chiusura: ${formatPrice(context.parsed.y)}`
              }
            }
          },
          scales: {
            x: {
              ticks: { color: '#94a3b8', maxTicksLimit: 6, font: { size: 10 } },
              grid: { color: 'rgba(31, 41, 55, 0.5)' }
            },
            y: {
              ticks: {
                color: '#94a3b8',
                font: { size: 10 },
                callback: (val) => formatPrice(val)
              },
              grid: { color: 'rgba(31, 41, 55, 0.5)' }
            }
          }
        }
      });
    }

    function renderWatchlist(watchlist) {
      const tbody = document.getElementById('watchlist-body');
      const catFilter = document.getElementById('category-filter').value;
      const searchText = document.getElementById('asset-search').value.trim().toLowerCase();

      const items = (Array.isArray(watchlist) ? watchlist : []).filter((item) => {
        const matchesCat = catFilter === 'TUTTE' || item.categoria === catFilter;
        const matchesSearch =
          !searchText ||
          (item.nome || '').toLowerCase().includes(searchText) ||
          (item.ticker || '').toLowerCase().includes(searchText);
        return matchesCat && matchesSearch;
      });

      tbody.innerHTML = '';

      if (items.length === 0) {
        tbody.innerHTML = `
          <tr>
            <td colspan="5" class="py-6 px-3 text-center text-slate-400">
              Nessun asset trovato con i filtri selezionati.
            </td>
          </tr>
        `;
        return;
      }

      if (!selectedTicker && items.length > 0) {
        renderAssetChart(items[0]);
      }

      items.forEach((item) => {
        const pct = item.variazione_pct;
        let pctHtml = '<span class="text-slate-400">—</span>';
        if (pct !== null && pct !== undefined && !Number.isNaN(Number(pct))) {
          const numPct = Number(pct);
          const sign = numPct > 0 ? '+' : '';
          const colorClass =
            numPct > 0
              ? 'text-emerald-400 bg-emerald-950/60 border-emerald-700/50'
              : numPct < 0
              ? 'text-rose-400 bg-rose-950/60 border-rose-700/50'
              : 'text-slate-300 bg-slate-800 border-slate-700';
          const alertIcon = item.alert_soglia ? ' ⚡' : '';
          pctHtml = `<span class="inline-block px-2 py-0.5 rounded border text-xs font-semibold ${colorClass}">${sign}${nf2.format(numPct)}%${alertIcon}</span>`;
        }

        const valuta = item.valuta ? `<span class="text-[11px] text-slate-400 ml-1">${item.valuta}</span>` : '';
        const isSelected = item.ticker === selectedTicker;

        const tr = document.createElement('tr');
        tr.className = `cursor-pointer transition ${isSelected ? 'bg-sky-950/40' : 'hover:bg-slate-800/40'}`;
        tr.innerHTML = `
          <td class="py-3 px-3">
            <div class="font-medium text-white">${item.nome || item.ticker}</div>
            <div class="font-mono text-[11px] text-slate-400">${item.ticker}</div>
          </td>
          <td class="py-3 px-3">
            <span class="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
              ${item.categoria || 'Asset'}
            </span>
          </td>
          <td class="py-3 px-3 text-right font-mono font-semibold text-white">
            ${formatPrice(item.prezzo)}${valuta}
          </td>
          <td class="py-3 px-3 text-right">${pctHtml}</td>
          <td class="py-3 px-3 text-right font-mono text-[11px] text-slate-400 hidden sm:table-cell">
            ${formatPrice(item.min_52w)} – ${formatPrice(item.max_52w)}
          </td>
        `;
        tr.addEventListener('click', () => {
          renderAssetChart(item);
          renderWatchlist(watchlist);
        });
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
        grid.innerHTML = `
          <div class="col-span-full rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-400">
            Nessuna operazione aziendale straordinaria rilevata nelle ultime notizie.
          </div>
        `;
        return;
      }

      list.forEach((d) => {
        const card = document.createElement('article');
        card.className = 'rounded-xl bg-slate-900/80 border border-slate-800 p-4 flex flex-col justify-between';
        const safeLink = d.link && (d.link.startsWith('https://') || d.link.startsWith('http://')) ? d.link : '#';

        card.innerHTML = `
          <div>
            <div class="flex items-center justify-between gap-2 mb-2">
              <span class="text-[10px] font-semibold px-2 py-0.5 rounded bg-orange-950 text-orange-300 border border-orange-800/60">
                ${d.tipo || 'Operazione'}
              </span>
              <span class="text-[10px] font-medium px-2 py-0.5 rounded border ${sentimentBadgeClass(d.impatto_atteso)}">
                ${d.impatto_atteso || 'Neutro'}
              </span>
            </div>
            <div class="text-xs font-bold text-amber-300 mb-1">${d.societa || ''}</div>
            <h3 class="text-sm font-semibold text-white leading-snug mb-2">
              <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="hover:text-sky-400 transition">
                ${d.titolo || ''}
              </a>
            </h3>
            <p class="text-xs text-slate-300 leading-relaxed mb-3">${d.dettagli || ''}</p>
          </div>
          <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="text-xs text-sky-400 hover:underline font-medium">
            Approfondisci →
          </a>
        `;
        grid.appendChild(card);
      });
    }

    function renderNews(newsAi) {
      const grid = document.getElementById('news-grid');
      const summaryEl = document.getElementById('ai-summary');
      const countBadge = document.getElementById('news-count-badge');

      const allNews = Array.isArray(newsAi?.notizie) ? newsAi.notizie : [];
      summaryEl.textContent = newsAi?.sintesi_giornata || 'Sintesi non disponibile.';
      countBadge.textContent = `${allNews.length} notizie selezionate`;

      const filtered = allNews.filter((n) => {
        if (selectedNewsCategory === 'TUTTE') return true;
        return n.categoria === selectedNewsCategory;
      });

      grid.innerHTML = '';

      if (filtered.length === 0) {
        grid.innerHTML = `
          <div class="col-span-full rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-sm text-slate-400">
            Nessuna notizia in questa categoria al momento.
          </div>
        `;
        return;
      }

      filtered.forEach((n) => {
        const card = document.createElement('article');
        card.className = 'rounded-xl bg-slate-900/80 border border-slate-800 hover:border-slate-700 p-4 flex flex-col justify-between transition';

        const safeLink = n.link && (n.link.startsWith('https://') || n.link.startsWith('http://')) ? n.link : '#';

        card.innerHTML = `
          <div>
            <div class="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <span class="text-[11px] font-semibold px-2 py-0.5 rounded bg-sky-950 text-sky-300 border border-sky-800/60">
                ${n.categoria || 'Economia'}
              </span>
              <span class="text-[11px] font-medium px-2 py-0.5 rounded border ${sentimentBadgeClass(n.sentiment)}">
                ${n.sentiment || 'Neutro'}
              </span>
            </div>

            <h3 class="text-sm sm:text-base font-semibold text-white leading-snug mb-2">
              <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="hover:text-sky-400 transition">
                ${n.titolo || 'Senza titolo'}
              </a>
            </h3>

            <p class="text-xs sm:text-sm text-slate-300 leading-relaxed mb-4">
              ${n.riassunto || ''}
            </p>
          </div>

          <div class="pt-3 border-t border-slate-800 flex items-center justify-between text-xs text-slate-400">
            <span class="truncate max-w-[65%]">${n.fonte || 'Fonte'} · ${n.area || ''}</span>
            <a href="${safeLink}" target="_blank" rel="noopener noreferrer" class="text-sky-400 hover:underline font-medium">
              Leggi →
            </a>
          </div>
        `;
        grid.appendChild(card);
      });
    }

    async function loadDashboard() {
      hideAlert();
      try {
        const resp = await fetch(`./data.json?t=${Date.now()}`, { cache: 'no-store' });
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status}`);
        }
        const data = await resp.json();
        dashboardData = data;

        if (data.aggiornato_alle) {
          const dt = new Date(data.aggiornato_alle);
          const formatted = Number.isNaN(dt.getTime())
            ? data.aggiornato_alle
            : dt.toLocaleString('it-IT', { dateStyle: 'medium', timeStyle: 'short' });
          document.getElementById('last-update').textContent = `Ultimo aggiornamento: ${formatted}`;
        }

        renderIndices(data.indici);
        renderMeteo(data.meteo);
        renderTassi(data.tassi);
        renderAppuntamentiMacro(data.news_ai?.appuntamenti_macro);
        renderWatchlist(data.watchlist);
        renderExpectationsAndConcept(data.news_ai);
        renderCorporateDeals(data.news_ai?.operazioni_evidenza);
        renderNews(data.news_ai);
      } catch (err) {
        showAlert(`Impossibile leggere data.json (${err.message}). Esegui prima build_dashboard.py e avvia la dashboard tramite server web locale.`);
      }
    }

    document.getElementById('refresh-btn').addEventListener('click', loadDashboard);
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
```

### 3.4 `.github/workflows/update.yml`

```yaml
name: Aggiorna Dashboard Macro e News AI

on:
  schedule:
    # Ogni 30 minuti (orario UTC)
    - cron: "*/30 * * * *"
  workflow_dispatch:
    # Consente avvio manuale dalla scheda Actions di GitHub

permissions:
  contents: write

jobs:
  update-data:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Installa dipendenze
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Esegui raccolta dati e filtro AI
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
        run: python build_dashboard.py

      - name: Commit e push di data.json se aggiornato
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add data.json
          if git diff --staged --quiet; then
            echo "Nessuna modifica in data.json"
          else
            git commit -m "Aggiorna data.json [skip ci]"
            git push
          fi
```

## 4. Procedura Operativa di Installazione e Deploy

### Passo 1: Ottenere la chiave API gratuita di Google Gemini

1. Vai su **Google AI Studio** (`https://aistudio.google.com/`).
2. Accedi con il tuo account Google e seleziona **Get API key** -> **Create API key**.
3. Copia la chiave generata (piano gratuito senza carta di credito).

### Passo 2: Test in locale (facoltativo ma consigliato)

1. Crea una cartella `dashboard-macro` sul tuo computer e salva al suo interno `requirements.txt`, `build_dashboard.py` e `index.html`.
2. Apri il terminale nella cartella e installa le librerie:

   ```bash
   pip install -r requirements.txt
   ```

3. Genera il primo file `data.json`:

   ```bash
   export GEMINI_API_KEY="LA_TUA_CHIAVE_API"
   python build_dashboard.py
   ```

4. Avvia un server web locale per visualizzare la dashboard nel browser (`http://localhost:8000`):

   ```bash
   python -m http.server 8000
   ```

### Passo 3: Creazione Repository su GitHub e Caricamento File

1. Crea un nuovo repository su GitHub chiamato `dashboard-macro` (impostalo come **Public** per avere minuti di GitHub Actions gratuiti illimitati e GitHub Pages attivo senza limiti).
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

1. Vai nella scheda **Actions** del repository, seleziona **Aggiorna Dashboard Macro e News AI** e clicca su **Run workflow** per eseguire il primo aggiornamento cloud.
2. Vai su **Settings** -> **Pages**:
   * In **Source**, seleziona **Deploy from a branch**.
   * Scegli branch **`main`** e cartella **`/(root)`**, poi clicca su **Save**.
3. Dopo 1-2 minuti la dashboard sarà raggiungibile all'URL:
   `https://TUO_USERNAME.github.io/dashboard-macro/`

## 5. Guida alle Future Personalizzazioni

### Aggiungere o rimuovere asset nella Watchlist e soglia Alert

* Modifica il dizionario `WATCHLIST_TICKERS` in `build_dashboard.py` usando i simboli di Yahoo Finance (es. `ENEL.MI`, `UCG.MI`, `SWDA.MI`).
* Modifica `ALERT_THRESHOLD_PCT = 2.0` per cambiare la soglia percentuale che attiva l'icona `⚡` accanto alla variazione giornaliera.

### Aggiungere o modificare Indici di Riferimento

Modifica `MARKET_INDICES` in `build_dashboard.py` (es. aggiungendo `^GDAXI` per il DAX tedesco o `^N225` per il Nikkei 225).

### Cambiare località del Meteo

Modifica le costanti `ALONTE_LAT`, `ALONTE_LON` e la stringa `"localita"` dentro `fetch_meteo` in `build_dashboard.py`.

### Aggiungere nuove fonti RSS

Aggiungi nuovi URL nella lista `RSS_FEEDS` in `build_dashboard.py`. Puoi creare feed mirati su Google News usando:
`https://news.google.com/rss/search?q=PAROLA1+PAROLA2&hl=it&gl=IT&ceid=IT:it`

## 6. Funzionalità Integrate

* [x] **Tassi di riferimento, Spread BTP-Bund & Tasso di interesse reale stimato** (BCE e Fed al netto dell'inflazione annua ufficiale FRED).
* [x] **Striscia Indici Azionari & Volatilità (VIX)** con indicatore del regime di volatilità.
* [x] **Grafici storici interattivi a 30 giorni** sulla watchlist tramite Chart.js + soglie di variazione (`ALERT_THRESHOLD_PCT`).
* [x] **Previsioni e Aspettative AI** su borse, banche centrali e valute/materie prime.
* [x] **Box "Concetto Economico del Giorno"** con spiegazione universitaria collegata alle notizie odierne.
* [x] **Operazioni Aziendali in Evidenza** (M&A, OPA, trimestrali chiave) e **Link Rapidi Istituzionali**.