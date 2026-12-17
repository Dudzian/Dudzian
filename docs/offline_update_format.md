# Format pakietów aktualizacji offline

Pakiety aktualizacji dystrybuowane lokalnie zawierają obecnie:

1. `manifest.json` – metadane aktualizacji wraz z listą artefaktów,
2. pliki `payload` (`.tar`) oraz opcjonalne łatki różnicowe (`.patch`),
3. opcjonalny manifest integralności (lista docelowych plików z sumami SHA-256).

## Manifest

```json
{
  "id": "desktop-shell",
  "version": "2024.05",
  "platform": "linux-x86_64",
  "runtime": "bot-shell",
  "artifacts": [
    {
      "path": "payload.tar",
      "sha384": "…",
      "sha256": "…",
      "size": 10485760,
      "type": "full"
    },
    {
      "path": "delta.patch",
      "sha384": "…",
      "sha256": "…",
      "size": 524288,
      "type": "diff",
      "base_id": "desktop-shell@2024.04"
    }
  ],
  "integrity_manifest": {
    "path": "integrity.json",
    "sha256": "…"
  },
  "signature": {
    "algorithm": "hmac-sha384",
    "value": "base64…",
    "key_id": "oem-updates"
  }
}
```

* każdy artefakt musi posiadać hash `sha384` lub `sha256` (rekomendowane oba),
* pola `type=diff` sygnalizują łatki różnicowe (OfflineUpdateManager sprawdzi zgodność z wersją bazową),
* podpis HMAC chroni manifest. Aktualizator Qt weryfikuje go kluczem z jawnie skonfigurowanego pliku poza katalogiem pakietów.

## Narzędzie CLI `scripts/update_package.py`

Budowa pakietu:

```bash
python3 scripts/update_package.py build \
  --output-dir var/updates/packages/demo \
  --package-id desktop-shell \
  --version 2024.05 \
  --platform linux-x86_64 \
  --runtime bot-shell \
  --payload build/payload.tar \
  --diff build/delta.patch \
  --base-id desktop-shell@2024.04 \
  --integrity-manifest build/integrity.json \
  --key-file /chroniony/update-hmac.key --key-id oem-updates
```

Walidację pakietu można wykonać osobno przed dostarczeniem do Qt.

```bash
python3 scripts/update_package.py verify \
  --package-dir var/updates/packages/demo \
  --key-file /chroniony/update-hmac.key
```

CLI zwraca JSON z polem `signature_verified`. Bez skonfigurowanego klucza polecenie
`verify` wykonuje diagnostykę integralności.

## Instalacja w Qt

Przygotuj zaufane środowisko Pythona z zainstalowanym pakietem projektu.
Podaj bezwzględną ścieżkę interpretera i ścieżkę pliku klucza poza
`var/updates/packages` i katalogiem instalacji. Plik zawiera jeden
wiersz z prefiksem `hex:`, `base64:` albo `utf8:`. Prefiks opisuje zapis
istniejących bajtów HMAC. Maksymalny rozmiar pliku to 4096 bajtów.
Na POSIX ogranicz uprawnienia pliku do właściciela, na przykład `0600`,
i umieść go pod chronionymi katalogami. Na Windows użyj lokalnego
NTFS z DACL ograniczającą dostęp do zaufanych kont oraz `pywin32` w wersji
z `deploy/packaging/requirements-windows-runtime.lock`. Plik klucza
przygotowuje operator.

```bash
bot_trading_shell --offline-update-python /chroniony/venv/bin/python \
  --offline-update-key-file /chroniony/update-hmac.key
```

Panel Marketplace korzysta z `scripts.qt_offline_update` uruchamianego
w trybie izolowanym Pythona. Backend wymaga odczytanego klucza i poprawnego
podpisu przed publikacją. W przypadku łatki weryfikuje też podpisaną bazę
i sprawdza jej zgodność ze wskazaniem w manifeście. Pakiet, którego podpisany
fingerprint wskazuje inne urządzenie, zostanie odrzucony. Pakiet ogólny
może mieć podpis ważny dla wszystkich urządzeń.

Archiwum i stan instalacji przygotowywane są poza aktywnym katalogiem.
Poprzednia zawartość pozostaje dostępna do odzyskania przy błędzie podmiany.
Stan jest zatwierdzany razem z archiwum w
`var/updates/install/.installed-updates.json`. Starszy
`var/updates/state.json` jest odczytywany przy pierwszej operacji.
Czynność **Usuń wpis** dotyczy stanu instalacji.

### Powiązanie łatki Qt z bazą

Instalator Qt uwierzytelnia manifesty i używane pliki obu pakietów przed
publikacją. Podpisana referencja `ID@wersja` lub jawne, zgodne pola
`base_id` i `base_version` określają dokładną tożsamość bazy. Pole wersji w
`delta.json` musi zgadzać się z podpisaną referencją. Producent pipeline zapisuje
`ID@wersja` dla poprzedniego wydania tej samej rodziny pakietów. Producent
desktopowy i `update_package build` przyjmują `--base-id ID@wersja`.

Historyczne łatki zawierające tylko ID, samą wersję lub niejednoznaczne
`ID-wersja` wymagają ponownego przygotowania i podpisania. Pełny artefakt z
takiego pakietu nadal można zainstalować zgodnie z kontraktem pełnej aktualizacji.
Jawny wybór bazy i argumenty wersji ograniczają wybór do zgodnego podpisanego
pakietu. Kilka katalogów z tą samą uwierzytelnioną tożsamością powoduje odmowę.

Publikacja zachowuje archiwum bazy zgodne bajtowo z prywatną zweryfikowaną kopią,
użytą do nałożenia łatki. Kolizja z istniejącym plikiem o innej zawartości
wstrzymuje publikację i zachowuje pliki instalacji.
