#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NMAX 20
#define BUFSIZE 1024
#define INTEGRAL_EPS 1e-7L

typedef int ta[NMAX][NMAX];
typedef struct { int u, v, x, y; long double err; } Move;

static volatile sig_atomic_t stop_requested = 0;

static void handle_signal(int sig) {
    (void)sig;
    stop_requested = 1;
}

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

// Wersja procedury A. Marciniaka zwracajaca wszystkie wartosci wlasne w x[1..n]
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

// Funkcja celu: 0.0 oznacza graf calkowity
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

// Algorytm zachlanny ulosowiony (wybor z top 5 ruchow)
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
