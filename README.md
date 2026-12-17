# AI Mail Router — Proof of Concept (PoC)

Mikroserwis pełniący rolę inteligentnego routera wiadomości przychodzących. Aplikacja przyjmuje niestandaryzowane zgłoszenia od użytkowników przez HTTP API, analizuje ich treść za pomocą lokalnego modelu językowego (**Ollama**) i — wykorzystując koncepcję **AI Agenta** (`pydantic-ai`) oraz mechanizm **tool / function calling** — samodzielnie przekazuje wiadomość e-mail (z ustawionym nagłówkiem `Reply-To`) do odpowiedniego działu.

---

## Spis treści

> Szczegółowy opis przepływu zgłoszenia i struktur danych (tool calling, schematy, tabele): [Pipeline.md](Pipeline.md).

1. [Wymagania wstępne](#wymagania-wstępne)
2. [Szybkie uruchomienie](#szybkie-uruchomienie)
3. [Konfiguracja modelu i środowiska (](#konfiguracja-modelu-i-środowiska-env)`.env`[)](#konfiguracja-modelu-i-środowiska-env)
4. [Testowanie endpointu (cURL i Swagger)](#testowanie-endpointu-curl-i-swagger)
5. [Architektura i podjęte decyzje projektowe](#architektura-i-podjęte-decyzje-projektowe)
6. [Kierunek rozwoju do MVP i skalowalność produkcyjna](#kierunek-rozwoju-do-mvp-i-skalowalność-produkcyjna)
7. [Testy automatyczne i obserwowalność](#testy-automatyczne-i-obserwowalność)

---

## Wymagania wstępne

- **Docker** oraz **Docker Compose v2+**
- Zalecane **16 GB RAM** i min. **8 rdzeni CPU**. Domyślny model `qwen2.5:3b` działa na samym CPU, a pojedyncza instancja zajmuje ok. 2,2 GiB RAM (stos całościowo ok. 2,5 GB). Konfiguracja została przetestowana na hoście z 8 vCPU i 7,8 GB RAM. Wymagania dla większej liczby instancji opisuje sekcja [Pomiary wydajności i wymagania sprzętowe](#pomiary-wydajności-i-wymagania-sprzętowe). Wsparcie GPU można opcjonalnie odkomentować w `docker-compose.yml`.
- Wolne porty na hoście: `8000` (API) oraz `8025` (panel webowy MailHog) — oba konfigurowalne przez zmienne środowiskowe.

---

## Szybkie uruchomienie

Po sklonowaniu repozytorium wystarczy jedna komenda (plik `.env` nie jest wymagany — w `docker-compose.yml` zdefiniowano bezpieczne wartości domyślne dla środowiska PoC):

```bash
docker compose up -d
```

Co dzieje się podczas startu:

1. Uruchamia się baza **PostgreSQL** (`postgres:16-alpine`), serwer pocztowy **MailHog** (`mailhog/mailhog`) oraz silnik **Ollama** (`ollama/ollama`).
2. Jednorazowy kontener inicjalizujący `ollama-init` pobiera wagi modelu (domyślnie `qwen2.5:3b`). Pierwsze uruchomienie może potrwać kilka minut w zależności od łącza internetowego (wagi są zapisywane w trwałym wolumenie `ollama-models`).
3. Serwis **API** (`python:3.12-slim` + FastAPI) startuje dopiero po pomyślnym pobraniu wag modelu (`service_completed_successfully`) oraz pełnej gotowości bazy PostgreSQL (`service_healthy`), dzięki czemu po uruchomieniu jest natychmiast gotowy do przyjmowania zapytań.

Podgląd postępu inicjalizacji i logów:

```bash
docker compose ps
docker compose logs -f ollama-init api
```

Dostępne interfejsy po uruchomieniu:

- **Swagger UI (OpenAPI):** [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs)
- **Healthcheck API:** [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)
- **Panel webowy MailHog:** [http://localhost:8025](http://localhost:8025)

---

## Konfiguracja modelu i środowiska (`.env`)

Aby dostosować parametry (np. przełączyć model LLM z `3B` na większy `7B/8B` lub zmienić klucz API), skopiuj plik przykładowy:

```bash
cp .env.example .env
```

Najważniejsze zmienne w `.env`:

- `OLLAMA_MODEL` — nazwa modelu w Ollamie obsługującego *tool calling* (domyślnie `qwen2.5:3b`; łatwa zmiana np. na `qwen2.5:7b` lub `llama3.1:8b`).
- `API_KEY` — klucz wymagany w nagłówku `X-API-Key` (domyślnie `dev-api-key-change-me`).
- `AGENT_MAX_RETRIES` — liczba ponowień wywołania Agenta przed użyciem fallbacku (domyślnie `2`, czyli łącznie maks. 3 próby).
- `OLLAMA_TIMEOUT_S` — maksymalny czas pojedynczej inferencji LLM w sekundach (domyślnie `180`).
- `OLLAMA_KEEP_ALIVE` — czas utrzymania modelu w pamięci (domyślnie `-1`, czyli bez wyładowania; unika zimnego startu po bezczynności).
- `OLLAMA_INSTANCES` — liczba równoległych instancji LLM, czyli kontenerów Ollamy (domyślnie `1`). Szczegóły w sekcji [Równoległość](#równoległość-instancje-llm-i-workery).
- `WORKER_CONCURRENCY` — liczba workerów przetwarzających zgłoszenia równolegle (domyślnie `1`).
- `AGENT_REASONING_ENABLED` — uzasadnienie decyzji agenta (domyślnie `true`). Szczegóły w sekcji [Uzasadnienie decyzji](#uzasadnienie-decyzji-agenta-a-produkcja).

Po zmianie `OLLAMA_MODEL` wystarczy wykonać `docker compose up -d` — kontener `ollama-init` automatycznie dociągnie nowy model przed restartem `api`.

### Równoległość: instancje LLM i workery

Domyślnie system przetwarza jedno zgłoszenie naraz (`OLLAMA_INSTANCES=1`, `WORKER_CONCURRENCY=1`). Obie wartości zmienia się w `.env`, a następnie wykonuje `docker compose up -d`:

```env
OLLAMA_INSTANCES=2
WORKER_CONCURRENCY=2
```

- `OLLAMA_INSTANCES` uruchamia N replik kontenera `ollama` (współdzielą wolumen z wagami, więc model jest pobierany raz). API wykrywa repliki przez DNS Dockera i dla każdego wywołania modelu rezerwuje jedną wolną instancję. Każda instancja obsługuje jedno żądanie naraz. Instancje nie spowalniają się wzajemnie tylko wtedy, gdy host ma dla każdej z nich osobne rdzenie CPU i pamięć (patrz [wymagania sprzętowe](#pomiary-wydajności-i-wymagania-sprzętowe)).
- `WORKER_CONCURRENCY` to liczba workerów pobierających zgłoszenia z kolejki. Efektywna równoległość wynosi `min(WORKER_CONCURRENCY, OLLAMA_INSTANCES)`. Nadmiarowe workery czekają na wolną instancję (czas oczekiwania nie wlicza się do `OLLAMA_TIMEOUT_S`), więc samo zwiększenie workerów bez instancji nie przyspieszy przetwarzania. Ustawiaj obie wartości razem.
- **Pamięć i CPU:** każda instancja ładuje własną kopię modelu do RAM i zużywa wszystkie dostępne rdzenie, więc `OLLAMA_INSTANCES` należy dobrać do zasobów hosta. Konkretne wartości i wyniki pomiarów podaje sekcja [Pomiary wydajności i wymagania sprzętowe](#pomiary-wydajności-i-wymagania-sprzętowe). Na hostach z GPU lepsze efekty niż wiele instancji daje zwykle jeden silnik z batchingiem (np. vLLM).

### Uzasadnienie decyzji agenta a produkcja

Po wywołaniu narzędzia agent domyślnie zwraca jednozdaniowe uzasadnienie (końcową odpowiedź modelu), zapisywane w kolumnie `messages.agent_summary`. Wymaga to **drugiego żądania do LLM** dla każdego zgłoszenia.

Na produkcji uzasadnienie można wyłączyć zmienną w `.env`:

```env
AGENT_REASONING_ENABLED=false
```

Po wyłączeniu przebieg kończy się zaraz po wykonaniu narzędzi (maile są wysyłane tak samo), `agent_summary` pozostaje puste, a każde zgłoszenie zużywa o jedno wywołanie LLM mniej. Ponieważ narzędzie przyjmuje listę działów, wszystkie właściwe działy (także przy zgłoszeniach wielowątkowych) model wskazuje w jednym wywołaniu, więc pominięcie drugiego kroku nie wpływa na routing. Model nie ma jednak wtedy okazji do poprawki w kolejnej turze, jeśli pominie któryś dział.

W pomiarach (10 różnych wiadomości, CPU) wyłączenie uzasadnienia skróciło czas przetworzenia całej partii z **376 s do 268 s, czyli o 29%**, przy identycznym routingu (szczegóły poniżej).

### Pomiary wydajności i wymagania sprzętowe

**Pomiar:** 10 różnych wiadomości wysłanych naraz, host z 8 vCPU i 7,8 GB RAM (bez GPU), model `qwen2.5:3b`. Każdy wariant uruchomiono raz, więc wyniki są orientacyjne.

| Instancje / workery | Uzasadnienie | Czas 10 wiadomości | Timeouty |
|---|---|---|---|
| 1 / 1 | włączone | 376 s | 0 |
| 1 / 1 | wyłączone | **268 s (−29%)** | 0 |
| 2 / 2 | wyłączone | 314 s | 2 |

- Wyłączenie uzasadnienia skraca czas o 29% bez zmiany routingu.
- Dwie instancje na tym hoście nie pomogły (wspólne rdzenie i pamięć, zysk ok. 8%, dwa timeouty).
- Dokładność routingu to 8/10 w każdym wariancie, co wynika z ograniczeń modelu 3B.
- Jedna instancja przetwarza ok. 2300–3200 wiadomości na dobę (zależnie od uzasadnienia), więc wolumen ok. 1 wiadomości na minutę (ok. 1440 na dobę) mieści się w niej z niewielkim zapasem.

**Wymagania sprzętowe CPU vs GPU.** Zmierzone są tylko wartości dla 1 instancji na CPU (ok. 2,2 GiB RAM i 8 rdzeni na instancję `qwen2.5:3b`). Pozostałe liczby to **szacunki**, nie zmierzone gwarancje.

| | CPU | GPU (NVIDIA) |
|---|---|---|
| Model 3B (domyślny) | 8 vCPU i 8 GB RAM (16 GB zalecane) | min. 4 GB VRAM i 8 GB RAM hosta |
| Model 7–8B | 16 GB+ RAM (ok. 5–6 GiB na instancję), inferencja wyraźnie wolniejsza | min. 8 GB VRAM |
| Model 14B | niepraktyczny | min. 12–16 GB VRAM |
| 2 i więcej instancji | po ok. 8 vCPU i 2,5 GB RAM na instancję plus ok. 3 GB na system (dla 2 instancji: min. 16 vCPU i 12 GB RAM) | VRAM razy liczba instancji (każda ładuje własną kopię modelu) |
| Szybkość (3B) | ok. 27–38 s na wiadomość (zmierzone) | zwykle wielokrotnie szybciej (niezmierzone) |
| Uruchomienie | domyślnie | NVIDIA Container Toolkit i odkomentowany blok `resources` w sekcji `deploy` usługi `ollama` w `docker-compose.yml` |

- Przy współdzielonych rdzeniach lub małej pamięci czas żądania rośnie, a przy braku RAM instancje są zabijane (OOM). Wtedy zwiększ `OLLAMA_TIMEOUT_S` albo zmniejsz `OLLAMA_INSTANCES`.
- Przed ustawieniem `OLLAMA_INSTANCES>1` sprawdź `docker stats` i wolną pamięć hosta.
- W PoC każda instancja obsługuje jedno żądanie naraz. Batching na jednej instancji GPU (np. vLLM) to kierunek MVP.

---

## Testowanie endpointu (cURL i Swagger)

Endpoint `POST /api/v1/messages` wymaga nagłówka `X-API-Key` (domyślna wartość w środowisku deweloperskim: `dev-api-key-change-me`). W interfejsie Swagger (`/api/v1/docs`) można go podać po kliknięciu przycisku **Authorize**.

### 1. Zgłoszenie problemu ze sprzętem (oczekiwany dział: `help-desk@example.com`)

```bash
curl -i -X POST http://localhost:8000/api/v1/messages \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key-change-me" \
  -d '{
    "email": "jan.nowak@example.com",
    "message": "Nie działa mi komputer służbowy, po aktualizacji widać tylko czarny ekran."
  }'
```

### 2. Wniosek urlopowy (oczekiwany dział: `kadry@example.com`)

```bash
curl -i -X POST http://localhost:8000/api/v1/messages \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key-change-me" \
  -d '{
    "email": "anna.kowalska@example.com",
    "message": "Chciałabym zgłosić urlop wypoczynkowy na jutro i piątek."
  }'
```

### 3. Zgłoszenie wielowątkowe (multi-routing do dwóch różnych działów)

```bash
curl -i -X POST http://localhost:8000/api/v1/messages \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-api-key-change-me" \
  -d '{
    "email": "piotr.wisniewski@example.com",
    "message": "Proszę o zaświadczenie o zarobkach do banku oraz zgłaszam, że drukarka na 3. piętrze nie drukuje."
  }'
```

API natychmiast odpowiada statusem `202 Accepted` z identyfikatorem zgłoszenia:

```json
{
  "id": "8e1f4c70-9c45-4c36-9f6f-6f4b3211b9a2",
  "status": "queued",
  "detail": "Zgłoszenie zostało przyjęte do asynchronicznego przetworzenia."
}
```

Po kilku–kilkunastu sekundach (czas inferencji na CPU) przechwycona wiadomość pojawia się w panelu **MailHog** pod adresem [http://localhost:8025](http://localhost:8025) z nagłówkiem `To` wskazującym wybrany dział oraz nagłówkiem `Reply-To` ustawionym na adres nadawcy z żądania HTTP.

---

## Architektura i podjęte decyzje projektowe

```text
[Klient HTTP]
     │ POST /api/v1/messages (X-API-Key)
     ▼
[FastAPI (202 Accepted)] ──► zapis statusu 'queued' ──► [PostgreSQL]
     │                                                       ▲
     ▼ asyncio.Queue (+ wznowienie z DB przy starcie)        │ zapis decyzji i statusu
[Background Worker] ──► [Pydantic AI Agent] ◄───────────────►│ ('routed' / 'fallback' / 'failed')
                              │                              │
                              ├──► inferencja + tool call ──► [Ollama (qwen2.5:3b)]
                              │
                              └──► tool: send_department_email (Reply-To) ──► [MailHog SMTP]
```

1. **Pydantic AI + Tool Calling (**`api/app/agent.py`**):**
   - Agent korzysta z biblioteki `pydantic-ai` podłączonej przez natywny `OllamaProvider` do lokalnej instancji Ollamy (`temperature=0.0`).
   - Wysyłka wiadomości e-mail realizowana jest wyłącznie przez udostępnione agentowi narzędzie `send_department_email`. Jedynym argumentem narzędzia jest lista `recipients` (1–5 adresów, po jednym na właściwy dział), której elementy ograniczono typem `Literal[...]` w schemacie JSON oraz twardą walidacją po stronie kodu Pythona (`ALLOWED_RECIPIENTS`). Walidacja jest atomowa: jeden niepoprawny adres odrzuca całe wywołanie.
   - Model **nie generuje tematu ani treści maila**. Temat to stały szablon `Zgłoszenie od <email nadawcy>`, a treść to oryginalna wiadomość użytkownika bez zmian. LLM tylko wskazuje dział, co odciąża Ollamę (mniej tokenów generowanych na CPU) i uniemożliwia modyfikację treści przez *prompt injection*.
   - Nagłówek `Reply-To` pobierany jest bezpośrednio z kontekstu żądania (`AgentDeps.sender_email`), a nie z wygenerowanych przez LLM argumentów narzędzia — eliminuje to ryzyko halucynacji lub podmiany adresu zwrotnego przez *prompt injection*.
2. **Podział odpowiedzialności działów i multi-routing (**`api/app/departments.py`**):**
   - Ponieważ lista odbiorców zawiera zbliżone tematycznie pary adresów, w prompcie systemowym przyjęto jednoznaczne granice:
     - `kadry@example.com` — urlopy, L4, umowy, wynagrodzenia, zaświadczenia kadrowo-płacowe.
     - `human-resources@example.com` — rekrutacja, onboarding, rozwój, szkolenia, benefity, oceny i relacje w zespole.
     - `help-desk@example.com` — 1. linia wsparcia użytkownika końcowego (komputer, drukarka, hasło, oprogramowanie biurowe).
     - `it@example.com` — infrastruktura, serwery, sieć, VPN, bazy danych, uprawnienia techniczne, incydenty bezpieczeństwa.
     - `other@example.com` — fallback dla zgłoszeń nierozpoznanych lub spoza zakresu powyższych działów.
   - Zgłoszenia wielowątkowe mogą zostać skierowane przez agenta do więcej niż jednego działu (z automatyczną deduplikacją chroniącą przed dwukrotną wysyłką na ten sam adres w ramach jednego zgłoszenia).
3. **Przetwarzanie asynchroniczne, trwałość danych i wznawianie po restarcie (**`api/app/worker.py`**,** `api/app/storage.py`**):**
   - Inferencja LLM na CPU trwa od kilku do kilkunastu sekund, dlatego endpoint działa w modelu *fire-and-forget*: zapisuje zgłoszenie w **PostgreSQL** (`messages`), umieszcza zadanie w kolejce `asyncio.Queue` i zwraca `202 Accepted`.
   - Wszystkie podjęte przez agenta decyzje routingu trafiają na bieżąco do powiązanej tabeli `routing_decisions`.
   - **Odporność na restart w ramach PoC:** podczas startu kontenera `api` worker pobiera z PostgreSQL niedokończone zgłoszenia (`status IN ('queued', 'processing')`) wraz z już zapisanymi decyzjami (`prior_decisions`) i wznawia ich przetwarzanie bez ponownego wysyłania zduplikowanych maili do wcześniej powiadomionych działów.
4. **Odporność na błędy LLM i rozdzielenie stanów (**`routed` **/** `fallback` **/** `failed`**):**
   - Jeśli model nie wywoła narzędzia (zwróci sam tekst), przekroczy timeout lub wystąpi błąd komunikacji z Ollamą, system wykonuje **2 ponowienia** (łącznie do 3 prób; przy braku wywołania narzędzia dołącza instrukcję korygującą).
   - Po wyczerpaniu ponowień system wysyła wiadomość awaryjną na adres `other@example.com` (z zachowanym `Reply-To` i oryginalną treścią), rejestruje decyzję z flagą `is_fallback = true` i ustawia status zgłoszenia na `fallback` (zachowując treść błędu LLM w kolumnie `error` do diagnostyki).
   - Status `failed` jest zarezerwowany wyłącznie dla realnego niedostarczenia wiadomości (np. jednoczesnej awarii LLM i serwera SMTP lub odrzucenia przy przepełnionej kolejce `503`).
5. **Pozostałe założenia przyjęte w PoC** (pełna lista: [pytania_i_zalozenia.md](pytania_i_zalozenia.md)):
   - **Język wiadomości: polski.** Prompt systemowy i opisy działów są po polsku. Model `qwen2.5:3b` radzi sobie z polskim, ale może być mniej dokładny niż większe warianty (`7B`+).
   - **Klient nie potrzebuje wyniku.** Endpoint zwraca `202 Accepted` i nie ma endpointu statusu ani webhooka. Stan zgłoszeń jest dostępny w PostgreSQL, a dostępny jest tylko endpoint `GET /api/v1/health`.
   - **Zabezpieczenie endpointu kluczem API** (`X-API-Key`, porównanie w stałym czasie, brak lub zły klucz zwraca `401`).
   - **Wolumen: tysiące wiadomości dziennie** (średnio ok. 1 na minutę). Pojedyncza instancja LLM na CPU mieści się w tym wolumenie, ale z niewielkim zapasem. Pomiary i wymagania sprzętowe: [Pomiary wydajności i wymagania sprzętowe](#pomiary-wydajności-i-wymagania-sprzętowe).
   - **Środowisko: CPU, 8–16 GB RAM.** Parametry sprzętu i skalowanie LLM i workerów opisują [Wymagania wstępne](#wymagania-wstępne) oraz sekcja o równoległości.
   - **Kolejka w pamięci procesu + PostgreSQL** zamiast zewnętrznego brokera (bez Redisa w PoC). Kierunek rozwoju: sekcja o MVP poniżej.

---

## Kierunek rozwoju do MVP i skalowalność produkcyjna

W ramach PoC utrzymano lekki zestaw kontenerów zgodny ze specyfikacją zadania (z trwałością i wznawianiem opartym na PostgreSQL dla pojedynczej instancji API). Przejście do produkcyjnego MVP o wysokim wolumenie zakłada następujące rozszerzenia architektoniczne:

- **Zewnętrzny broker zadań — Work Queue (RabbitMQ / Redis) vs Event Streaming (Kafka):**
  - Do samego rozdzielania długotrwałych zadań inferencji LLM pomiędzy pulę workerów w MVP najlepiej sprawdza się klasyczna kolejka zadań (**RabbitMQ** lub **Redis Streams / Celery / ARQ**): zapewnia natywne potwierdzenia per wiadomość (`ACK`), indywidualne opóźnione ponowienia (*exponential backoff*) oraz *Dead Letter Queue (DLQ)* bez blokowania kolejnych zgłoszeń przez pojedyncze wolne wywołanie modelu.
  - Zastosowanie **Apache Kafka** jest uzasadnione na etapie szerszej architektury *event-driven*, gdy strumień przychodzących wiadomości ma być równolegle i niezależnie konsumowany przez wiele domen (np. router AI, analitykę BI, detekcję spamu/anomali, audyt z możliwością odtworzenia historii — *event replay*). Przy samej obsłudze wolnej inferencji LLM w Kafce należałoby dodatkowo uwzględnić długi `max.poll.interval.ms` oraz ryzyko *head-of-line blocking* w obrębie partycji.
- **Skalowanie horyzontalne warstwy aplikacji:** uruchomienie wielu bezstanowych instancji serwisu API za load balancerem oraz niezależne autoskalowanie puli workerów na podstawie długości kolejki w brokerze.
- **Skalowanie warstwy LLM:** w PoC dostępne jest już uruchamianie wielu instancji Ollamy i workerów przez `OLLAMA_INSTANCES` oraz `WORKER_CONCURRENCY` (w obrębie jednej instancji API i jednego hosta). W MVP: uruchomienie wielu instancji silnika inferencji (klaster Ollama lub przejście na **vLLM** na kartach GPU z obsługą *continuous batching*) za wewnętrznym load balancerem / gatewayem AI, a także przełączenie modelu na większy wariant (`7B`–`14B`) dla jeszcze wyższej precyzji języka polskiego.
- **Spójność i obserwowalność klasy produkcyjnej:** wzorzec *Transactional Outbox* dla gwarancji atomowości zapisu do DB i publikacji do brokera, pooling połączeń do PostgreSQL (np. PgBouncer) oraz ekspozycja metryk Prometheus/OpenTelemetry (czas inferencji, długość kolejki, odsetek zgłoszeń w statusie `fallback` i `failed`).

---

## Testy automatyczne i obserwowalność

Aplikacja wypisuje na standardowe wyjście (`stdout`) strukturalne logi w formacie **JSON** obejmujące przyjęcie zgłoszenia, kolejne próby inferencji, wywołania narzędzia `send_department_email`, czasy wykonania oraz ewentualne fallbacki.

Uruchomienie zestawu testów jednostkowych i integracyjnych (`pytest` z zamockowanym modelem `FunctionModel` z `pydantic-ai` oraz zamockowanym SMTP):

```bash
cd api
pip install -r requirements-dev.txt
pytest -v
```
