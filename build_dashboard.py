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