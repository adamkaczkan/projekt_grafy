/**
 * @file random_greedy.c
 * @brief Poszukiwanie spĂłjnych grafĂłw caĹ‚kowitych algorytmem zachĹ‚annym ulosowionym.
 *
 * Program generuje zadana liczbe losowych grafow spojnych o n wierzcholkach
 * i K krawedziach, optymalizuje je za pomoca algorytmu zachlannego ulosowionego
 * (wybor jednego z 5 najlepszych ruchow) i wypisuje znalezione grafy calkowite
 * w formacie graph6 na standardowe wyjscie.
 *
 * Kompilacja:
 * @code
 * gcc -O3 -Wall -Wextra random_greedy.c -o random_greedy -lm
 * @endcode
 */

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief Maksymalna obslugiwana liczba wierzcholkow grafu. */
#define NMAX 20

/** @brief Rozmiar bufora tekstowego dla reprezentacji graph6. */
#define BUFSIZE 1024

/** @brief Prog bledu spektralnego uznawany za graf calkowity. */
#define INTEGRAL_EPS 1e-7L

/** @brief Macierz sasiedztwa grafu o rozmiarze maksymalnym NMAX x NMAX. */
typedef int ta[NMAX][NMAX];

/**
 * @struct Move
 * @brief Reprezentuje pojedynczy ruch zamiany krawedzi w grafie oraz wynikowy blad.
 */
typedef struct {
    int u;            /**< Pierwszy wierzcholek usuwanej krawedzi. */
    int v;            /**< Drugi wierzcholek usuwanej krawedzi. */
    int x;            /**< Pierwszy wierzcholek dodawanej krawedzi. */
    int y;            /**< Drugi wierzcholek dodawanej krawedzi. */
    long double err;  /**< Wartosc funkcji bledu spektralnego po wykonaniu ruchu. */
} Move;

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
    if (N > 1) BUFFOR[poz++] = acc + 63;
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
 * @brief Uruchamia algorytm zachlanny ulosowiony na zadanym grafie startowym.
 *
 * W kazdym kroku przegladane sa wszystkie dopuszczalne zamiany pojedynczej krawedzi
 * zachowujace spojnosc grafu, a nastepnie losowany jest jeden z maksymalnie 5
 * najlepszych ruchow obnizajacych blad spektralny.
 *
 * @param n Liczba wierzcholkow grafu.
 * @param A Macierz sasiedztwa grafu (modyfikowana w miejscu do najlepszego osiagnietego stanu).
 * @return Koncowy blad spektralny grafu wynikowego.
 */
long double randomized_greedy(int n, ta A) {
    long double curr_err = evaluate_graph(n, A);
    Move top[5];
    while (curr_err > INTEGRAL_EPS && !stop_requested) {
        int count = 0;
        for (int u = 0; u < n && !stop_requested; u++) {
            for (int v = u + 1; v < n; v++) {
                if (!A[u][v]) continue;
                for (int x = 0; x < n; x++) {
                    for (int y = x + 1; y < n; y++) {
                        if (A[x][y] || (u == x && v == y)) continue;
                        A[u][v] = A[v][u] = 0;
                        A[x][y] = A[y][x] = 1;
                        if (is_connected(n, A)) {
                            long double err = evaluate_graph(n, A);
                            if (err < curr_err - 1e-9L) {
                                Move cand = {u, v, x, y, err};
                                int pos = count < 5 ? count++ : 4;
                                if (count <= 5 || err < top[4].err) {
                                    top[pos] = cand;
                                    for (int k = pos; k > 0 && top[k].err < top[k - 1].err; k--) {
                                        Move tmp = top[k]; top[k] = top[k - 1]; top[k - 1] = tmp;
                                    }
                                }
                            }
                        }
                        A[u][v] = A[v][u] = 1;
                        A[x][y] = A[y][x] = 0;
                    }
                }
            }
        }
        if (stop_requested || count == 0) break;
        Move chosen = top[rand() % count];
        A[chosen.u][chosen.v] = A[chosen.v][chosen.u] = 0;
        A[chosen.x][chosen.y] = A[chosen.y][chosen.x] = 1;
        curr_err = chosen.err;
    }
    return curr_err;
}

/**
 * @brief Punkt wejscia programu random_greedy.
 *
 * Wczytuje parametry <n> <K> <ile_grafow> <seed>, generuje i optymalizuje zadana
 * liczbe grafow, wypisuje znalezione grafy calkowite na stdout w formacie graph6,
 * a przy przerwaniu sygnalem lub braku trafien wypisuje najblizszy graf na stderr.
 *
 * @param argc Liczba argumentow wiersza polecen.
 * @param argv Tablica argumentow wiersza polecen.
 * @return 0 w przypadku poprawnego zakonczenia, 1 w przypadku bledu argumentow.
 */
int main(int argc, char *argv[]) {
    if (argc < 5) {
        fprintf(stderr, "Uzycie: %s <n> <K> <ile_grafow> <seed>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int K = atoi(argv[2]);
    long long count = atoll(argv[3]);
    unsigned int seed = (unsigned int)strtoul(argv[4], NULL, 10);

    if (n < 2 || n > NMAX || K < n - 1 || K > n * (n - 1) / 2 || count < 1) {
        fprintf(stderr, "Bledne parametry: wymagane 2 <= n <= %d, n-1 <= K <= n*(n-1)/2, ile_grafow >= 1\n", NMAX);
        return 1;
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    srand(seed);
    ta A, best_A;
    long double best_err = 1e18L;
    int has_best = 0;
    long long found_count = 0;
    char g6[BUFSIZE];

    for (long long i = 0; i < count && !stop_requested; i++) {
        generate_connected_graph(n, K, A);
        long double err = randomized_greedy(n, A);
        if (!has_best || err < best_err) {
            best_err = err;
            memcpy(best_A, A, sizeof(ta));
            has_best = 1;
        }
        if (err <= INTEGRAL_EPS) {
            found_count++;
            BMKencode(n, A, g6);
            printf("%s\n", g6);
            fflush(stdout);
        }
    }

    if (has_best && (stop_requested || found_count == 0)) {
        BMKencode(n, best_A, g6);
        fprintf(stderr, "Najblizszy graf (err=%.10Lf): %s\n", best_err, g6);
    }

    return 0;
}
