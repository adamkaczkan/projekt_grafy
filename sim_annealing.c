/**
 * @file sim_annealing.c
 * @brief Poszukiwanie spĂłjnych grafĂłw caĹ‚kowitych metodÄ… symulowanego wyĹĽarzania z deduplikacjÄ… nauty.
 *
 * Program generuje losowe grafy spojne o n wierzcholkach i K krawedziach,
 * optymalizuje je za pomoca symulowanego wyzarzania (Simulated Annealing),
 * kanonizuje znalezione grafy calkowite za pomoca biblioteki nauty i wypisuje
 * unikalne klasy izomorfizmu w formacie graph6 na standardowe wyjscie.
 *
 * Kompilacja:
 * @code
 * gcc -O3 -Wall -Wextra -Inauty2_8_9 sim_annealing.c nauty2_8_9/nauty.a -o sim_annealing -lm
 * @endcode
 */

#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nauty.h"

/** @brief Maksymalna obslugiwana liczba wierzcholkow grafu. */
#define NMAX 20

/** @brief Rozmiar bufora tekstowego dla reprezentacji graph6. */
#define BUFSIZE 1024

/** @brief Prog bledu spektralnego uznawany za graf calkowity. */
#define INTEGRAL_EPS 1e-7L

/** @brief Macierz sasiedztwa grafu o rozmiarze maksymalnym NMAX x NMAX. */
typedef int ta[NMAX][NMAX];

/** @brief Flaga ustawiana przez obsluge sygnalow SIGINT/SIGTERM do bezpiecznego przerwania pracy. */
static volatile sig_atomic_t stop_requested = 0;

/**
 * @brief Obsluguje sygnaly zakonczenia procesu (SIGINT, SIGTERM).
 * @param sig Numer otrzymanego sygnalu.
 */
static void handle_signal(int sig) {
    (void)sig;
    stop_requested = 1;
}

/**
 * @brief Zwraca pseudolosowa liczbe zmiennoprzecinkowa z przedzialu [0, 1).
 * @return Wylosowana wartosc typu double z zakresu [0, 1).
 */
static double rnd(void) {
    return rand() / (RAND_MAX + 1.0);
}

/**
 * @brief Konwertuje dolny trojkat macierzy sasiedztwa do wektora jednowymiarowego dla eigensymmatrix_all.
 * @param N Liczba wierzcholkow grafu.
 * @param A Macierz sasiedztwa grafu (przekatna zostaje wyzerowana).
 * @param a Wyjsciowy wektor elementow dolnego trojkata indeksowany od 1.
 */
void AToa(int N, ta A, long double *a) {
    int poz = 1;
    for (int i = 0; i < N; i++) A[i][i] = 0;
    a[0] = 0.0L;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j <= i; j++) {
            a[poz++] = A[i][j] ? 1.0L : 0.0L;
        }
    }
}

/**
 * @brief Wyznacza wybrane wartosci wlasne macierzy symetrycznej (procedura A. Marciniaka).
 *
 * Dokonuje trojdiagonalizacji Householdera, a nastepnie wyznacza wartosci wlasne
 * o indeksach z przedzialu [k1, k2] metoda bisekcji z ciagami Sturma.
 *
 * @param n Rozmiar macierzy (liczba wierzcholkow grafu).
 * @param a Dolny trojkat macierzy zapisany liniowo od indeksu 1 (modyfikowany w miejscu).
 * @param k1 Indeks najmniejszej wyznaczanej wartosci wlasnej (1 <= k1 <= k2).
 * @param k2 Indeks najwiekszej wyznaczanej wartosci wlasnej (k2 <= n).
 * @param x Tablica wynikowa wartosci wlasnych zapisywanych w x[k1..k2].
 */
void eigensymmatrix_all(int n, long double *a, int k1, int k2, long double *x) {
    int i, j, k, k3, k4, L, L1, z, cond;
    long double eps, g, h, ma, mn, norm, s, t, u, w;
    long double d[NMAX + 1], e[NMAX + 1], e2[NMAX + 1], Lb[NMAX + 1];

    if ((1 <= k1) && (k1 <= k2) && (k2 <= n)) {
        i = 0;
        for (L = 1; L <= n; L++) { i += L; d[L] = a[i]; }
        for (L = n; L >= 2; L--) {
            i--; j = i; h = a[j]; s = 0;
            for (k = L - 2; k >= 1; k--) { i--; g = a[i]; s += g * g; }
            i--;
            if (s == 0) {
                e[L] = h; e2[L] = h * h; a[j] = 0.0;
            } else {
                s += h * h; e2[L] = s; g = sqrtl(s); if (h >= 0.0) g = -g;
                e[L] = g;
                s = 1.0 / (s - h * g);
                a[j] = h - g; h = 0.0; L1 = L - 1; k3 = 1;
                for (j = 1; j <= L1; j++) {
                    k4 = k3; g = 0;
                    for (k = 1; k <= L1; k++) {
                        g += a[k4] * a[i + k];
                        z = (k < j) ? 1 : k;
                        k4 += z;
                    }
                    k3 += j; g *= s; e[j] = g; h += a[i + j] * g;
                }
                h *= 0.5 * s; k3 = 1;
                for (j = 1; j <= L1; j++) {
                    s = a[i + j]; g = e[j] - h * s; e[j] = g;
                    for (k = 1; k <= j; k++) { a[k3] += -s * e[k] - a[i + k] * g; k3++; }
                }
            }
            h = d[L]; d[L] = a[i + L]; a[i + L] = h;
        }
        h = d[1]; d[1] = a[1]; a[1] = h; e[1] = 0.0; e2[1] = 0.0; s = d[n];
        t = fabsl(e[n]); mn = s - t; ma = s + t;
        for (i = n - 1; i >= 1; i--) {
            u = fabsl(e[i]); h = t + u; t = u; s = d[i]; u = s - h;
            if (u < mn) mn = u;
            u = s + h;
            if (u > ma) ma = u;
        }
        for (i = 1; i <= n; i++) { Lb[i] = mn; x[i] = ma; }
        norm = fabsl(mn); s = fabsl(ma);
        if (s > norm) norm = s;
        w = ma; eps = 7.28e-17 * norm;
        for (k = k2; k >= k1; k--) {
            s = mn; i = k;
            do {
                cond = 0; g = Lb[i];
                if (s < g) s = g; else { i--; if (i >= k1) cond = 1; }
            } while (cond);
            g = x[k];
            if (w > g) w = g;
            while (w - s > 2.91e-16 * (fabsl(s) + fabsl(w)) + eps) {
                L1 = 0; g = 1.0; t = 0.5 * (s + w);
                for (i = 1; i <= n; i++) {
                    if (g != 0) g = e2[i] / g; else g = fabsl(6.87e15 * e[i]);
                    g = d[i] - t - g;
                    if (g < 0) L1++;
                }
                if (L1 < k1) { s = t; Lb[k1] = s; }
                else {
                    if (L1 < k) {
                        s = t; Lb[L1 + 1] = s;
                        if (x[L1] > t) x[L1] = t;
                    } else w = t;
                }
            }
            x[k] = 0.5 * (s + w);
        }
    }
}

/**
 * @brief Koduje macierz sasiedztwa grafu do formatu tekstowego graph6.
 * @param N Liczba wierzcholkow grafu.
 * @param A Macierz sasiedztwa grafu.
 * @param BUFFOR Bufor wyjsciowy na zakodowany napis graph6 (zakonczony znakiem '\0').
 */
void BMKencode(int N, ta A, char *BUFFOR) {
    int bit = 32, poz = 1, acc = 0;
    BUFFOR[0] = N + 63;
    for (int i = 1; i < N; i++) {
        for (int j = 0; j < i; j++) {
            if (bit == 0) {
                BUFFOR[poz++] = acc + 63;
                acc = 0;
                bit = 32;
            }
            if (A[i][j]) acc |= bit;
            bit >>= 1;
        }
    }
    if (N > 1 && bit != 32) BUFFOR[poz++] = acc + 63;
    BUFFOR[poz] = '\0';
}

/**
 * @brief Sprawdza spojnosc grafu za pomoca przeszukiwania wszerz (BFS).
 * @param N Liczba wierzcholkow grafu.
 * @param A Macierz sasiedztwa grafu.
 * @return 1 jesli graf jest spojny, 0 w przeciwnym razie.
 */
int is_connected(int N, ta A) {
    int visited[NMAX] = {0}, queue[NMAX];
    int head = 0, tail = 0, count = 1;
    visited[0] = 1;
    queue[tail++] = 0;

    while (head < tail) {
        int u = queue[head++];
        for (int v = 0; v < N; v++) {
            if (A[u][v] && !visited[v]) {
                visited[v] = 1;
                queue[tail++] = v;
                count++;
            }
        }
    }
    return (count == N);
}

/**
 * @brief Wylicza blad spektralny grafu (odleglosc wartosci wlasnych od liczb calkowitych).
 * @param N Liczba wierzcholkow grafu.
 * @param A Macierz sasiedztwa grafu.
 * @return Suma wartosci bezwzglednych |lambda_i - round(lambda_i)|; 0.0 oznacza graf calkowity.
 */
long double evaluate_graph(int N, ta A) {
    long double a[NMAX * NMAX];
    long double x[NMAX + 1];
    AToa(N, A, a);
    eigensymmatrix_all(N, a, 1, N, x);

    long double error = 0.0L;
    for (int i = 1; i <= N; i++) {
        error += fabsl(x[i] - roundl(x[i]));
    }
    return error;
}

/**
 * @brief Generuje losowy graf spojny o zadanej liczbie wierzcholkow i krawedzi.
 *
 * Najpierw buduje losowe drzewo rozpinajace (n - 1 krawedzi) na losowej permutacji
 * wierzcholkow, a nastepnie dolosowuje brakujace krawedzie do osiagniecia liczby K.
 *
 * @param n Liczba wierzcholkow grafu.
 * @param K Docelowa liczba krawedzi grafu.
 * @param A Wyjsciowa macierz sasiedztwa wygenerowanego grafu.
 */
void generate_connected_graph(int n, int K, ta A) {
    memset(A, 0, sizeof(ta));
    int perm[NMAX];
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    // 1. Losowe drzewo rozpinajace (n - 1 krawedzi)
    for (int i = 1; i < n; i++) {
        int parent = rand() % i;
        int u = perm[i], v = perm[parent];
        A[u][v] = A[v][u] = 1;
    }

    // 2. Dolosowanie brakujacych krawedzi do K
    int edges = n - 1;
    while (edges < K) {
        int u = rand() % n;
        int v = rand() % n;
        if (u != v && !A[u][v]) {
            A[u][v] = A[v][u] = 1;
            edges++;
        }
    }
}

/**
 * @brief Optymalizuje graf w kierunku calkowitosci spektrum metoda symulowanego wyzarzania.
 *
 * W kazdej iteracji wykonuje losowa zamiane jednej krawedzi na nie-krawedz z zachowaniem
 * spojnosci grafu. Gorsze stany sa akceptowane z prawdopodobienstwem exp(-d / T) podczas
 * chlodzenia temperatury od T = 1.0 do T_min = 0.015. Aktualizuje tez najlepszy napotkany graf.
 *
 * @param n Liczba wierzcholkow grafu.
 * @param K Liczba krawedzi grafu.
 * @param A Macierz sasiedztwa grafu startowego (modyfikowana w miejscu).
 * @param best_A Bufor przechowujacy najlepszy dotychczas napotkany graf.
 * @param best_err Wskaznik na najnizszy dotychczas napotkany blad spektralny.
 * @param has_best Flaga wskazujaca, czy best_A zostalo juz zainicjalizowane.
 * @return 1 jesli znaleziono graf calkowity (cur <= INTEGRAL_EPS), 0 w przeciwnym razie.
 */
int simulated_annealing(int n, int K, ta A, ta best_A, long double *best_err, int *has_best) {
    long double cur = evaluate_graph(n, A);
    if (!*has_best || cur < *best_err) {
        *best_err = cur;
        memcpy(best_A, A, sizeof(ta));
        *has_best = 1;
    }
    if (cur <= INTEGRAL_EPS) {
        return 1;
    }

    // Graf pelny nie ma nie-krawedzi do zamiany
    if (K >= n * (n - 1) / 2) {
        return 0;
    }

    double T = 1.0;
    const double alpha = 0.99998;
    const double T_min = 0.015;
    const long max_it = 5000000L;

    for (long it = 0; it < max_it && T >= T_min && !stop_requested; it++, T *= alpha) {
        int u = -1, v = -1, x = -1, y = -1;
        int moved = 0;

        for (int attempt = 0; attempt < 100; attempt++) {
            do { u = rand() % n; v = rand() % n; } while (u == v || !A[u][v]);
            do { x = rand() % n; y = rand() % n; } while (x == y || A[x][y]);

            A[u][v] = A[v][u] = 0;
            A[x][y] = A[y][x] = 1;
            if (is_connected(n, A)) {
                moved = 1;
                break;
            }
            A[x][y] = A[y][x] = 0;
            A[u][v] = A[v][u] = 1;
        }
        if (!moved) continue;

        long double nw = evaluate_graph(n, A);
        double d = (double)(nw - cur);
        if (d <= 0.0 || rnd() < exp(-d / T)) {
            cur = nw;
            if (!*has_best || cur < *best_err) {
                *best_err = cur;
                memcpy(best_A, A, sizeof(ta));
                *has_best = 1;
            }
            if (cur <= INTEGRAL_EPS) {
                return 1;
            }
        } else {
            A[x][y] = A[y][x] = 0;
            A[u][v] = A[v][u] = 1;
        }
    }

    return 0;
}

/**
 * @struct GraphSet
 * @brief Tablica haszujaca z adresowaniem otwartym do deduplikacji napisow graph6.
 */
typedef struct {
    char **keys;  /**< Tablica wskaznikow na przechowywane napisy graph6 (NULL oznacza puste pole). */
    size_t cap;   /**< Pojemnosc tablicy (potega dwojki). */
    size_t size;  /**< Liczba zapisanych unikalnych kluczy. */
} GraphSet;

/**
 * @brief Oblicza 64-bitowy skrot FNV-1a dla lancucha znakow.
 * @param s Napis zakonczony znakiem '\0'.
 * @return Wartosc skrotu 64-bitowego.
 */
static uint64_t fnv1a_hash(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (unsigned char)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

/**
 * @brief Inicjalizuje tablice haszujaca GraphSet.
 * @param set Wskaznik na strukture GraphSet do zainicjalizowania.
 * @param initial_cap Minimalna poczatkowa pojemnosc (zaokraglana w gore do potegi dwojki).
 */
static void graphset_init(GraphSet *set, size_t initial_cap) {
    set->cap = 1;
    while (set->cap < initial_cap) set->cap <<= 1;
    set->size = 0;
    set->keys = (char **)calloc(set->cap, sizeof(char *));
}

/**
 * @brief Zwalnia cala pamiec zaalokowana przez tablice haszujaca GraphSet.
 * @param set Wskaznik na strukture GraphSet do zwolnienia.
 */
static void graphset_free(GraphSet *set) {
    if (!set->keys) return;
    for (size_t i = 0; i < set->cap; i++) {
        free(set->keys[i]);
    }
    free(set->keys);
    set->keys = NULL;
    set->cap = 0;
    set->size = 0;
}

/**
 * @brief Wstawia napis graph6 do zbioru, jesli jeszcze w nim nie wystepuje.
 * @param set Wskaznik na strukture GraphSet.
 * @param key Napis graph6 do wstawienia.
 * @return 1 jesli klucz byl nowy i zostal dodany, 0 jesli juz istnial lub zabraklo pamieci.
 */
static int graphset_insert(GraphSet *set, const char *key) {
    if ((set->size + 1) * 10 >= set->cap * 7) {
        size_t new_cap = set->cap * 2;
        char **new_keys = (char **)calloc(new_cap, sizeof(char *));
        if (!new_keys) return 0;
        for (size_t i = 0; i < set->cap; i++) {
            if (set->keys[i]) {
                size_t idx = (size_t)(fnv1a_hash(set->keys[i]) & (new_cap - 1));
                while (new_keys[idx]) idx = (idx + 1) & (new_cap - 1);
                new_keys[idx] = set->keys[i];
            }
        }
        free(set->keys);
        set->keys = new_keys;
        set->cap = new_cap;
    }

    size_t idx = (size_t)(fnv1a_hash(key) & (set->cap - 1));
    while (set->keys[idx]) {
        if (strcmp(set->keys[idx], key) == 0) return 0;
        idx = (idx + 1) & (set->cap - 1);
    }
    size_t len = strlen(key);
    char *copy = (char *)malloc(len + 1);
    if (!copy) return 0;
    memcpy(copy, key, len + 1);
    set->keys[idx] = copy;
    set->size++;
    return 1;
}

/**
 * @brief Wyznacza postac kanoniczna grafu przy uzyciu biblioteki nauty.
 * @param n Liczba wierzcholkow grafu.
 * @param A Macierz sasiedztwa grafu wejsciowego.
 * @param canon_A Wyjsciowa macierz sasiedztwa grafu w etykietowaniu kanonicznym.
 */
static void canonicalize_graph(int n, ta A, ta canon_A) {
    DYNALLSTAT(graph, g, g_sz);
    DYNALLSTAT(graph, cg, cg_sz);
    DYNALLSTAT(int, lab, lab_sz);
    DYNALLSTAT(int, ptn, ptn_sz);
    DYNALLSTAT(int, orbits, orbits_sz);
    static DEFAULTOPTIONS_GRAPH(options);
    statsblk stats;

    options.getcanon = TRUE;
    int m = SETWORDSNEEDED(n);
    nauty_check(WORDSIZE, m, n, NAUTYVERSIONID);

    DYNALLOC2(graph, g, g_sz, m, n, "malloc");
    DYNALLOC2(graph, cg, cg_sz, m, n, "malloc");
    DYNALLOC1(int, lab, lab_sz, n, "malloc");
    DYNALLOC1(int, ptn, ptn_sz, n, "malloc");
    DYNALLOC1(int, orbits, orbits_sz, n, "malloc");

    EMPTYGRAPH(g, m, n);
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (A[i][j]) ADDONEEDGE(g, i, j, m);
        }
    }

    densenauty(g, lab, ptn, orbits, &options, &stats, m, n, cg);

    memset(canon_A, 0, sizeof(ta));
    for (int i = 0; i < n; i++) {
        set *row = GRAPHROW(cg, i, m);
        for (int j = i + 1; j < n; j++) {
            if (ISELEMENT(row, j)) {
                canon_A[i][j] = canon_A[j][i] = 1;
            }
        }
    }

    DYNFREE(g, g_sz);
    DYNFREE(cg, cg_sz);
    DYNFREE(lab, lab_sz);
    DYNFREE(ptn, ptn_sz);
    DYNFREE(orbits, orbits_sz);
}

/**
 * @brief Punkt wejscia programu sim_annealing.
 *
 * Wczytuje parametry <n> <K> <ile_grafow> <seed> (0 oznacza petle nieskonczona),
 * uruchamia kolejne restarty symulowanego wyzarzania, kanonizuje i deduplikuje
 * znalezione grafy calkowite przed wypisaniem na stdout w formacie graph6.
 * Przy przerwaniu sygnalem lub braku trafien wypisuje najblizszy graf na stderr.
 *
 * @param argc Liczba argumentow wiersza polecen.
 * @param argv Tablica argumentow wiersza polecen.
 * @return 0 w przypadku poprawnego zakonczenia, 1 w przypadku bledu argumentow.
 */
int main(int argc, char *argv[]) {
    if (argc < 5) {
        fprintf(stderr, "Uzycie: %s <n> <K> <ile_grafow> <seed>\n", argv[0]);
        fprintf(stderr, "  ile_grafow = 0 oznacza petle nieskonczona az do Ctrl+C\n");
        return 1;
    }

    int n = atoi(argv[1]);
    int K = atoi(argv[2]);
    long long count = atoll(argv[3]);
    unsigned int seed = (unsigned int)strtoul(argv[4], NULL, 10);

    if (n < 2 || n > NMAX || K < n - 1 || K > n * (n - 1) / 2 || count < 0) {
        fprintf(stderr, "Bledne parametry: wymagane 2 <= n <= %d, n-1 <= K <= n*(n-1)/2, ile_grafow >= 0\n", NMAX);
        return 1;
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    srand(seed);
    ta A, canon_A, best_A;
    long double best_err = 1e18L;
    int has_best = 0;
    long long found_count = 0;
    char g6[BUFSIZE];
    GraphSet found_set;
    graphset_init(&found_set, 1024);

    for (long long i = 0; (count == 0 || i < count) && !stop_requested; i++) {
        generate_connected_graph(n, K, A);
        if (simulated_annealing(n, K, A, best_A, &best_err, &has_best)) {
            canonicalize_graph(n, A, canon_A);
            BMKencode(n, canon_A, g6);
            if (graphset_insert(&found_set, g6)) {
                found_count++;
                printf("%s\n", g6);
                fflush(stdout);
            }
        }
    }

    if (has_best && (stop_requested || found_count == 0)) {
        BMKencode(n, best_A, g6);
        fprintf(stderr, "Najblizszy graf (err=%.10Lf): %s\n", best_err, g6);
    }

    graphset_free(&found_set);
    return 0;
}
