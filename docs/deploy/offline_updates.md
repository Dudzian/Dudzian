# Aktualizacje offline (.dudzianpkg)

Poniższa instrukcja opisuje proces przygotowania i instalacji podpisanych pakietów
aktualizacji przeznaczonych do dystrybucji offline. Pakiety w formacie `.dudzianpkg`
umożliwiają dostarczenie aktualizacji modeli, strategii lub zasobów aplikacji bez
konieczności łączenia się z serwerami zewnętrznymi.

## Tworzenie pakietu `.dudzianpkg`

1. Przygotuj katalog z zasobami, które mają zostać zaktualizowane, np.:

   ```text
   payload/
     models/
       regime_v3.bin
     strategies/
       breakout.json
   ```

2. Uruchom skrypt `scripts/package_update.py`, wskazując katalog źródłowy, plik
   wynikowy oraz podstawowe metadane pakietu:

   ```bash
   python scripts/package_update.py \
       payload/ build/releases/regime_update.dudzianpkg \
       --package-id regime-update \
       --version 1.0.0 \
       --fingerprint HWID-123456 \
       --metadata kanał=stable opis="Aktualizacja modeli" \
       --signing-key-file secrets/offline_update.key \
       --signing-key-id desk-prod
   ```

   * `--package-id` – unikalny identyfikator pakietu.
   * `--version` – wersja wyświetlana w UI.
   * `--fingerprint` – opcjonalne powiązanie z konkretnym urządzeniem.
   * `--metadata` – lista par `klucz=wartość` dodawanych do manifestu.
   * `--signing-key-stdin` lub `--signing-key-file` – klucz HMAC wykorzystywany do
     podpisania manifestu (`bot_core.security.signing`).
   * `--signing-key-id` – identyfikator klucza zapisywany w podpisie.

   Skrypt tworzy archiwum `.dudzianpkg` zawierające manifest (`manifest.json`),
   podpis (`manifest.sig`) oraz spakowaną zawartość (`payload.tar`).

## Import pakietu na stanowisku operatorskim

1. Przenieś plik `.dudzianpkg` na komputer docelowy i uruchom aplikację desktopową.
2. W menu ustawień otwórz dialog **Aktualizacja offline (.dudzianpkg)**.
3. Wskaż plik pakietu oraz – jeżeli to wymagane – wprowadź klucz podpisu HMAC.
4. Kliknij **Importuj**. Kontroler `OfflineUpdateController` zweryfikuje podpis,
   gdy operator poda klucz, oraz sprawdzi skonfigurowany fingerprint i sumy kontrolne.
   Następnie opublikuje pakiet w katalogu
   `var/updates/packages/<id>-<version>`.
5. Po poprawnym imporcie w panelu aktualizacji pojawi się informacja o nowym
   pakiecie, a logi trafią do katalogu `logs/ui/updates/offline_update.log`
   tworzonego automatycznie przez `OfflineUpdateController`.

## Integracja z pipeline CI/CD

* Testy jednostkowe `tests/update/test_offline_updater.py` weryfikują integralność
  procesu budowania i importu pakietów.
* Do automatycznego publikowania paczek offline można wykorzystać powyższy
  skrypt w ramach kroku `release` w pipeline (np. tworząc artefakt `.dudzianpkg`).
* Zaleca się przechowywanie kluczy HMAC w `secrets/` lub bezpiecznym magazynie,
  aby nie trafiły do repozytorium.

## Dodatkowe wskazówki bezpieczeństwa

* Pakiet zostanie odrzucony, jeśli przy skonfigurowanym oczekiwaniu fingerprint jest
  nieobecny, pusty lub niezgodny. Przy podanym kluczu wymagany jest poprawny podpis.
  Tryb bez klucza zakłada zaufanie do źródła pakietu i sprawdza inwentarz oraz sumy.
* Natywna instalacja Qt ponownie weryfikuje podpis i inwentarz przy użyciu
  osobno skonfigurowanego zaufanego pliku klucza. Szczegóły opisuje
  [format pakietów i konfiguracja Qt](../offline_update_format.md).

