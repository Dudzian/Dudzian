# Budowa pakietu instalacyjnego OEM

Nowy panel administracyjny oraz kreator pierwszego uruchomienia wymagają gotowej paczki
zawierającej aplikację Qt, zasoby QML oraz mostki Pythona wykorzystywane przez UI.
Poniższa procedura wykorzystuje `PyInstaller` do zbudowania podpisanego updatera i
spakowania artefaktów w katalogu `var/dist/desktop`.

## Wymagania

* Zbudowana wersja `Release` aplikacji (`bot_trading_shell`) z katalogu `ui/`.
* Środowisko Pythona zainstalowane wg `deploy/packaging/requirements-desktop.txt`
  (obejmuje `numpy`, `pandas`, `joblib`, `pyinstaller`, `briefcase`).
* Klucz HMAC używany do podpisania binarki updatera.

Przed uruchomieniem procesu budowania wykonaj:

```bash
python -m venv .venv-desktop
source .venv-desktop/bin/activate
pip install --upgrade pip
pip install -r deploy/packaging/requirements-desktop.txt
```

## Kroki

1. Zbuduj aplikację Qt w trybie `Release`, np.:
   ```bash
   cmake -S ui -B build/ui -DCMAKE_BUILD_TYPE=Release
   cmake --build build/ui --target bot_trading_shell -j
   ```
2. Uruchom skrypt budujący pakiet:
   ```bash
   python scripts/build_desktop_installer.py \
       --build-dir build/ui \
       --platform linux \
       --signing-key-stdin < /chroniony/updater_hmac.key
   ```
   Dostępne opcje:
   * `--reports` – katalog z raportami, które mają zostać dołączone do paczki (domyślnie `var/reports`).
 * `--updater-script` – alternatywny entrypoint updatera (domyślnie `python scripts/desktop_updater.py`).
 * `--signing-key-stdin` – klucz HMAC z chronionego, przekierowanego wejścia.
  * `--output` – katalog wynikowy (domyślnie `var/dist/desktop`).

3. Skrypt tworzy strukturę `bot_trading_shell/` zawierającą:
   * binarkę Qt,
   * katalogi `qml/`, `config/` i `bot_core/`,
   * zbudowanego przez PyInstaller updatera (`desktop_updater`),
   * plik podpisu `desktop_updater.sig`,
   * manifest `INSTALL_MANIFEST.json` z metadanymi pakietu.

4. Finalny ZIP (`bot_trading_shell_bundle.zip`) można dystrybuować operatorom.

## Integracja z CI

Workflow GitHub Actions [`deploy/ci/github_actions_desktop_packaging.yml`](../operations/hardware_locking.md)
wykonuje powyższe kroki na runnerach `linux`/`macos`/`windows`, korzystając z
`scripts/packaging/build_app_bundles.py`. Domyślne ścieżki można nadpisać
parametrami `workflow_dispatch` lub zmiennymi repozytorium (`DESKTOP_PYINSTALLER_ENTRY`,
`DESKTOP_BRIEFCASE_APP`, `DESKTOP_PYINSTALLER_DIST`, `DESKTOP_BRIEFCASE_OUTPUT`).
Każde uruchomienie czyści katalogi `var/dist/pyinstaller` i `var/dist/briefcase`,
buduje artefakty, generuje manifest z sumami SHA-256 (`var/dist/desktop_packaging_<platforma>.json`)
i publikuje kompletny pakiet do pobrania z poziomu Actions.【F:deploy/ci/github_actions_desktop_packaging.yml†L1-L261】

### Walidacja manifestu bundlera

Po pobraniu artefaktów z workflow zweryfikuj manifest przed dystrybucją:

```bash
python -m scripts.packaging.validate_desktop_manifest \
    var/dist/desktop_packaging_linux.json \
    --pyinstaller-root /ścieżka/do/artefaktów/pyinstaller \
    --briefcase-root /ścieżka/do/artefaktów/briefcase
```

Skrypt porówna rozmiary i sumy SHA-256 wszystkich plików z manifestu z lokalnymi
artefaktami. W przypadku braków lub rozbieżności zakończy się kodem wyjścia ≠ 0,
co umożliwia wczesne wykrycie problemów z uploadem lub podpisami.

## Aktualizacje w terenie

`desktop_updater.py` weryfikuje podpis HMAC, przygotowuje nakładkę plików poza
aktywnym katalogiem i dopiero wtedy podmienia katalog aplikacji. Pliki spoza
archiwum są zachowywane. Wersję można sprawdzić w `update_manifest.json`.

Podpis aktualizacji w wersji 2 obejmuje SHA-256 i rozmiar archiwum oraz SHA-256
dokładnych bajtów zewnętrznego manifestu. Nie zależy od ścieżki dystrybucji.
Przygotuj podpis przez `python -m scripts.sign_desktop_update --archive update.zip
--manifest manifest.json --signature update.sig --key-file /chroniony/klucz`.
Przekaż te same trzy pliki updaterowi. Zmiana choćby formatowania manifestu
wymaga nowego podpisu. Wcześniejsze podpisy obejmujące wyłącznie metadane
są odrzucane i wymagają ponownego wygenerowania; nie ma trybu zgodności, który
pomija weryfikację treści. Podpis binarki updatera z `build_desktop_installer`
jest osobnym artefaktem i nie zastępuje podpisu archiwum aktualizacji.

Klucz do weryfikacji przekaż przez przekierowane wejście standardowe. Podaj ścieżkę
do pliku chronionego przez uprawnienia operatora, poza katalogami paczki.

```bash
python -m scripts.desktop_updater --archive update.zip --manifest manifest.json \
  --signature update.sig --target /ścieżka/do/instalacji --key-stdin < /chroniony/klucz
```

ZIP, manifest i podpis muszą być zwykłymi plikami. Podaj bezpośrednie ścieżki
bez dowiązań w katalogach nadrzędnych. Na Windows użyj ścieżki z literą dysku,
bez punktów ponownej analizy (reparse points) i alternatywnych strumieni danych.
Updater weryfikuje podpis v2 i rozpakowuje tę samą prywatną kopię ZIP.


Na Windows przekaż plik przez przekierowanie wejścia standardowego procesu, np.
`Start-Process -RedirectStandardInput`. Konsola i nieprawidłowe dane klucza są odrzucane.
Przed aktualizacją zamknij aplikację i programy zapisujące w jej katalogu. Na Windows
uruchom updater i ustaw katalog roboczy poza instalacją. Otwarte pliki mogą
uniemożliwić podmianę lub przywrócenie poprzedniej wersji.

`--backup` zapisuje ZIP poprzedniej wersji poza katalogiem instalacji. Jeśli
katalog zawiera dowiązania, wykonanie kopii ZIP kończy się odmową przed publikacją.
Przy błędzie podmiany updater próbuje przywrócić poprzednią wersję również bez
`--backup`. Jeśli odtworzenie zawiedzie, komunikat wskazuje zachowaną kopię.
Czytelnicy mogą zobaczyć stan przejściowy podczas podmiany. Zachowanie po
fizycznej utracie zasilania wymaga osobnej kwalifikacji.

## Dokumentacja użytkownika

Operatorzy znajdują w panelu administracyjnym zakładki:

* **Strategia** – edycja instrumentu i parametrów performance guard,
* **Monitorowanie** – podgląd raportów z `bot_core.reporting` i eksport plików,
* **Licencje i profile** – zarządzanie licencją OEM oraz profilami RBAC.

Przy pierwszym uruchomieniu kreator prowadzi użytkownika przez zapis fingerprintu,
walidację licencji i blokuje uruchomienie na innym sprzęcie, dopóki licencja nie
zostanie aktywowana.

## Parametry uruchomieniowe UI

`bot_trading_shell` udostępnia dodatkowe opcje CLI dla mostka raportów:

* `--reports-directory` – katalog bazowy z raportami (domyślnie `var/reports`).
* `--reporting-python` – ścieżka do interpretera Pythona uruchamiającego bridge.

Te same ustawienia można nadpisać zmiennymi środowiskowymi
`BOT_CORE_UI_REPORTS_DIR` oraz `BOT_CORE_UI_REPORTS_PYTHON`, co ułatwia
konfigurację na stanowiskach operatorskich bez zmiany skryptów startowych.

## Dialogi administracyjne raportów

Panel administratora udostępnia dwa główne dialogi operacyjne:

* **Usuń** – deleguje komendę `python -m bot_core.reporting.ui_bridge delete`,
  usuwając wskazany raport lub katalog eksportów. Podgląd dialogu uruchamia się
  z zaznaczeniem „Podgląd” (odpowiednik `--dry-run`), dzięki czemu operator
  widzi liczbę plików i rozmiar przed potwierdzeniem trwałej operacji.
* **Archiwizuj** – korzysta z `python -m bot_core.reporting.ui_bridge archive`,
  kopiując raporty do katalogu archiwum (`--destination`) w jednym z formatów:
  `directory`, `zip`, `tar`. Opcja „Nadpisz istniejące” mapuje się na flagę
  `--overwrite`. W trybie podglądu UI prezentuje wynik `--dry-run`.

Konfiguracja dialogów wymaga poprawnych ścieżek w ustawieniach UI:

1. **Katalog raportów** – `var/reports` lub lokalizacja wskazana przez
   `BOT_CORE_UI_REPORTS_DIR` / `--reports-directory`. Ścieżka musi być dostępna
   do zapisu dla konta operatorskiego.
2. **Interpreter Pythona** – pełna ścieżka do środowiska zawierającego moduł
   `bot_core.reporting.ui_bridge` (np. `/opt/dudzian/venv/bin/python`).
3. **Katalog docelowy archiwów** – UI wykorzystuje wartości z konfiguracji
   profilu (sekcja `reporting.archive_destination`). Ścieżka powinna wskazywać
   zasób poza katalogiem raportów – domyślnie `var/reports_archives`.

### Scenariusz: Usunięcie raportu z poziomu UI

1. W widoku Raportów zaznacz katalog lub plik wymagający usunięcia.
2. Wybierz „Usuń” → „Podgląd” i zweryfikuj statystyki (`removed_files`,
   `removed_size`). Jeśli wynik budzi wątpliwości, zrezygnuj z operacji i
   skonsultuj filtr w CLI (`overview`).
3. Utwórz kopię zapasową (np. `rsync -av var/reports/<ścieżka>
   audit/backups/<ścieżka>_$(date +%Y%m%d)/`).
4. Potwierdź operację w UI. Wynik (`status=deleted`) zapisz w notatce
   operacyjnej (np. `audit/maintenance_logs/`).

### Scenariusz: Archiwizacja dziennych raportów z UI

1. Zaznacz raporty dzienne (możliwe zaznaczenie wielu elementów).
2. Wybierz „Archiwizuj” i ustaw format `ZIP`. Włącz „Podgląd”, aby upewnić się,
   że katalog docelowy posiada wystarczającą ilość miejsca.
3. Po akceptacji przełożonego wyłącz podgląd i uruchom archiwizację. UI
   zapisze raport JSON w `logs/report_center.log`, który należy dołączyć do
   dziennika audytowego.
4. Zweryfikuj powstałe archiwa (sprawdź zawartość `summary.json`, `ledger.csv`).

### Wskazówki bezpieczeństwa

* Wymuś w konfiguracji systemowej limit uprawnień – konto operatora powinno
  mieć dostęp wyłącznie do katalogów raportów/archiwów, bez możliwości
  modyfikacji pozostałych zasobów.
* Przed potwierdzeniem dialogu „Usuń” lub „Archiwizuj” wykonaj eksport
  wyników `--dry-run` i przechowuj go w repozytorium audytowym co najmniej 24
  miesiące (wymóg zgodności). Podgląd jest dostępny w panelu w formie JSON.
* Więcej procedur i checklist znajduje się w runbooku
  [`docs/runbooks/report_maintenance.md`](../runbooks/report_maintenance.md).

## Pakiet wsparcia

Zakładka **Wsparcie** w panelu administratora wywołuje skrypt
`python scripts/export_support_bundle.py`, który pakuje katalogi `logs/`,
`var/reports`, `var/licenses`, `var/metrics` oraz opcjonalnie `var/audit` do
archiwum `tar.gz` lub `zip`. Operator może wskazać dodatkowe zasoby (`--support-bundle-include label=/ścieżka`) oraz wyłączyć
domyślne elementy (`--support-bundle-disable logs`). Zmienna
`BOT_CORE_UI_SUPPORT_OUTPUT_DIR` pozwala skierować pakiety np. na dysk USB,
co przyspiesza przekazanie danych zespołowi wsparcia.
