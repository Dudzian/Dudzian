# Aktualizacje offline

Ten dokument opisuje proces przygotowania oraz instalacji pakietów offline z modelami
i strategiami bota handlowego. Zestaw narzędzi obejmuje dwa skrypty:

- `scripts/package_offline_release.py` – buduje paczkę `.tar.gz`, tworzy manifest
  `manifest.json` i opcjonalnie podpisuje go kluczem HMAC.
- `scripts/offline_update.py` – udostępnia polecenia `prepare-release`,
  `verify-release` i `install-release` do późniejszej dystrybucji oraz instalacji
  paczek na stanowiskach bez dostępu do sieci.

## Budowanie paczki offline

1. Przygotuj katalogi `data/models/` i `data/strategies/` zawierające artefakty,
   które mają zostać dostarczone.
2. Wygeneruj paczkę i manifest:

   ```bash
   python scripts/package_offline_release.py \
     --version 2024.10.0 \
     --output var/releases/offline-2024.10.0.tar.gz \
     --models-dir data/models \
     --strategies-dir data/strategies \
     --signing-key-stdin --signing-key-id SERVICE < /chroniony/release_hmac.key
   ```

   Skrypt wypisze na standardowe wyjście manifest i, jeżeli podano
   `--manifest-output`, zapisze go także do wskazanego pliku.

## Weryfikacja paczki

Na stacji air-gapped można zweryfikować integralność i podpis:

```bash
python scripts/offline_update.py verify-release \
  --archive var/releases/offline-2024.10.0.tar.gz \
  --signing-key-stdin --signing-key-id SERVICE < /chroniony/release_hmac.key
```

Wynikiem jest manifest JSON zawierający listę artefaktów wraz z sumami SHA-384.
Bez klucza polecenie wykonuje wyłącznie diagnostykę struktury i sum. Instalacja
zawsze wymaga poprawnego podpisu. Stdin przyjmuje pojedynczy wiersz z materiałem
klucza po prawej stronie dawnego `KEY_ID=SECRET`.
Jawne prefiksy `base64:`, `hex:` i `utf8:` wskazują format. Dla zgodności
materiał bez prefiksu jest interpretowany kolejno jako Base64, HEX i UTF-8.
Dotychczasowy klucz zawierający dosłowny prefiks zapisz z dodatkowym prefiksem `utf8:`.
Identyfikator można podać przez `--signing-key-id`.

## Instalacja na środowisku docelowym

1. Skopiuj paczkę `.tar.gz` na stanowisko docelowe.
2. Uruchom instalację, wskazując docelowe katalogi modeli i strategii.

   ```bash
    python scripts/offline_update.py install-release \
      --archive /mnt/usb/offline-2024.10.0.tar.gz \
      --models-dir data/models \
      --strategies-dir data/strategies \
      --backup-dir var/offline_updates/backups \
      --signing-key-stdin < /chroniony/release_hmac.key
   ```

   Skrypt automatycznie tworzy kopie zapasowe w katalogu `--backup-dir`, weryfikuje
   wymagany podpis, a następnie publikuje artefakty w katalogach roboczych.

## Dobre praktyki

- Przechowuj klucze HMAC w sejfie offline i przekazuj je do skryptów tylko w
  kontrolowanym środowisku.
- Po każdej instalacji zachowaj manifest i raport z `install-release` w repozytorium
  audytowym (np. `var/audit/offline_updates/`).
- Przed dystrybucją nowego pakietu wykonaj testy jednostkowe
  `pytest tests/test_offline_updates.py`, aby upewnić się, że proces wykrywa
  manipulacje manifestem i poprawnie odtwarza kopie zapasowe.

## Zakres publikacji i odzyskiwanie

Modele i strategie są przygotowywane na systemach plików docelowych. Publikacja
zapisuje `.offline-release-inventory.json` razem z plikami danej kategorii.
Instalator uwierzytelnia ewidencję kluczem HMAC użytym przy weryfikacji wydania.
Ewidencja wiąże wykaz artefaktów ze skrótem podpisanego manifestu, kategorią,
ścieżką docelową i tożsamością opublikowanego katalogu. Kopia ewidencji przeniesiona
do innego katalogu nie ustala pochodzenia plików. Operator powinien chronić klucz
i katalogi nadrzędne instalacji.

Wycofany plik jest usuwany, jeżeli ewidencja potwierdza jego pochodzenie,
jego bieżący SHA-384 odpowiada wydaniu i nowy wykaz go pomija. Pliki operatora,
zmodyfikowane wycofane pliki oraz kategorie pominięte w wydaniu pozostają.
Nowa instalacja zapisuje pierwszą ewidencję. Starsza, uszkodzona lub brakująca
ewidencja powoduje pozostawienie wycofanych plików, których pochodzenia nie da
się potwierdzić. Kolejne wydanie zapisuje ewidencję własnych artefaktów.

Opcja `--previous-release` jest potwierdzeniem operatora, że to konkretne
archiwum było faktycznie zainstalowane we wskazanych celach. Użyj jej na podstawie
historii instalacji. Instalator weryfikuje podpis i bajty tego archiwum. Sprzeczność
z wiarygodną ewidencją wstrzymuje publikację. Instalator używa jednego klucza
weryfikacyjnego. Po zmianie klucza poprzednia ewidencja ustępuje podpisanemu
archiwum wskazanemu na podstawie historii instalacji, jeżeli można je zweryfikować
aktualnym kluczem. W pozostałych przypadkach wycofane pliki są zachowywane.

Aktualizuj po zatrzymaniu innych programów zapisujących do tych katalogów.
Zajęty cel zgłasza odmowę. W przypadku błędu podmiany instalator przywraca
rozpoczęte zmiany w odwrotnej kolejności. Jeśli odzyskanie zawiedzie, komunikat
wskazuje zachowane kopie i kolejne aktualizacje każdego uczestniczącego celu
wymagają odzyskania. Każdy katalog roboczy odwołuje się do wspólnego stanu
operacji. Dopiero po zapisaniu stanu zatwierdzonego lub przywróconego można
usuwać znaczniki. Awaria zapisu końcowego stanu zachowuje blokadę i materiały
odzyskiwania. Pozostałości sprzątania po rozstrzygniętej operacji powodują
ostrzeżenie z faktycznym stanem i ścieżką. Kolejna aktualizacja może wtedy ruszyć.
Podczas publikacji czytelnicy mogą widzieć stan przejściowy. Gwarancja
odzyskiwania dotyczy obsłużonych błędów procesu.
