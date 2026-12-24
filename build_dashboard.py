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
