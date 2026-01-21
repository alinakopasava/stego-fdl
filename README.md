# Stegoanaliza obrazów cyfrowych przy użyciu głębokich sieci neuronowych

Projekt badawczy poświęcony wykrywaniu ukrytych danych w obrazach cyfrowych (stegoanaliza). System wykorzystuje sieci CNN do klasyfikacji binarnej, rozróżniając obrazy czyste (Cover) od obrazów zawierających ukrytą informację (Stego)

## Architektury modeli
W projekcie zaimplementowano i przetestowano dwa podejścia:
* Xu-Net: Model dedykowany stegoanalizie, wykorzystujący filtr KV do ekstrakcji szumu cyfrowego oraz technikę Label Smoothing
* EfficientNet-B3: Model wykorzystujący zestaw 30 filtrów SRM (Spatial Rich Model) oraz transfer learning.

## Zbiory danych
* ALASKA2: Podzbiór 20 000 obrazów (J-UNIWARD)
* Własny dataset: 20 000 obrazów z informacją ukrytą algorytmem LSB

## Instrukcja uruchomienia

1. Klonowanie repozytorium
   ```bash
   git clone [https://github.com/alinakopasava/stego-fdl.git](https://github.com/alinakopasava/stego-fdl.git)
    ```
    ```bash
   cd stego-fdl
    ```

2. Tworzenie wirtualnego środowiska
    ```bash
   python -m venv venv
    ```
3. Aktywacja środowiska
    ```bash
   venv\Scripts\activate
    ```
