from typing import Literal

DepartmentRecipient = Literal[
    "human-resources@example.com",
    "help-desk@example.com",
    "it@example.com",
    "kadry@example.com",
    "other@example.com",
]

FALLBACK_DEPARTMENT: DepartmentRecipient = "other@example.com"

# Adres docelowy -> opis zakresu spraw (używany w prompcie systemowym agenta AI).
# Granice pomiędzy nakładającymi się działami (HR vs kadry, help-desk vs IT) zostały
# zdefiniowane w ramach założeń architektonicznych PoC.
DEPARTMENTS: dict[DepartmentRecipient, str] = {
    "kadry@example.com": (
        "Sprawy formalno-kadrowe i płacowe: WSZYSTKIE urlopy i wnioski urlopowe "
        "(wypoczynkowe, na żądanie, okolicznościowe), zwolnienia lekarskie (L4), "
        "ewidencja czasu pracy, umowy o pracę/zlecenie, wynagrodzenia, przelewy pensji, "
        "PIT, zaświadczenia o zatrudnieniu i zarobkach."
    ),
    "human-resources@example.com": (
        "Miękki HR: rekrutacja, onboarding, oceny pracownicze, rozwój i szkolenia, "
        "benefity pozapłacowe (karta sportowa, opieka medyczna), kultura organizacyjna, "
        "konflikty w zespole. UWAGA: NIE kieruj tu urlopów, L4, umów ani płac (od tego jest kadry@example.com)."
    ),
    "help-desk@example.com": (
        "Wsparcie użytkownika końcowego (1. linia): niedziałający komputer, laptop, "
        "monitor, myszka, drukarka, problem z logowaniem lub resetem hasła, "
        "konto pocztowe, oprogramowanie biurowe na stanowisku pracy."
    ),
    "it@example.com": (
        "Infrastruktura, administracja systemami i bezpieczeństwo (2./3. linia): "
        "awarie serwerów, sieć firmowa, Wi-Fi w biurze, VPN, środowiska produkcyjne/testowe, "
        "bazy danych, uprawnienia systemowe/repozytoria, incydenty cyberbezpieczeństwa."
    ),
    FALLBACK_DEPARTMENT: (
        "Fallback dla zgłoszeń nierozpoznanych, niezwiązanych z pracą żadnego "
        "z powyższych działów lub niemożliwych do jednoznacznego przypisania."
    ),
}

ALLOWED_RECIPIENTS: frozenset[str] = frozenset(DEPARTMENTS.keys())
