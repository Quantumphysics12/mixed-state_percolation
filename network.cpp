#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

enum Mode { PURE = 0, MIXED = 1, MIXEDPROB = 2 };
static const char* MODE_NAME[] = {"pure", "mixed", "mixedprob"};

struct Edge { double c; double P; };  // ideal concurrence, accumulated success probability

static inline Edge series(const Edge& a, const Edge& b) { return {a.c * b.c, a.P * b.P}; }

static inline Edge parallel(const Edge& a, const Edge& b, Mode m) {
    if (m == PURE) {
        auto f = [](double c) { return 0.5 * (1.0 + std::sqrt(std::max(0.0, 1.0 - c * c))); };
        double ff = f(a.c) * f(b.c);
        double c = (ff > 0.5) ? 2.0 * std::sqrt(std::max(0.0, ff - ff * ff)) : 1.0;
        return {c, 1.0};
    }
    double c = (a.c + b.c) / (1.0 + a.c * b.c);
    double P = (m == MIXEDPROB) ? a.P * b.P * 0.5 * (1.0 + a.c * b.c) : 1.0;
    return {c, P};
}

// Star-mesh edge between two neighbours of an eliminated node (local RG approximation).
static inline Edge starMeshEdge(const Edge& ei, const Edge& ej) { return series(ei, ej); }

struct Params {
    int L = 8;
    double pnn = 1.0, pnnn = 0.0, cnn = 1.0, cnnn = 1.0;
    std::string sweep = "c";  // c | pnn | pnnn | none
    double vmin = 0.0, vmax = 1.0;
    int steps = 21, samples = 20;
    uint64_t seed = 1;
    std::string out = "conpt_results.csv";
    std::vector<Mode> modes = {PURE, MIXED, MIXEDPROB};
};

static uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// One disorder realisation -> sponge-crossing concurrence for each requested mode.
static double sampleCSC(const Params& pr, double pnn, double pnnn, double cnn, double cnnn,
                        Mode mode, std::mt19937_64& rng) {
    const int L = pr.L, N = L * L * L, S = N, T = N + 1;
    auto id = [L](int x, int y, int z) { return (x * L + y) * L + z; };
    std::vector<std::unordered_map<int, Edge>> adj(N + 2);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    auto addBond = [&](int u, int v, Edge e) {
        auto it = adj[u].find(v);
        if (it == adj[u].end()) { adj[u][v] = e; adj[v][u] = e; }
        else { Edge n = parallel(it->second, e, mode); adj[u][v] = n; adj[v][u] = n; }
    };

    static const int NNs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static const int NNNs[6][3] = {{1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}, {0, 1, 1}, {0, 1, -1}};
    auto place = [&](const int (*sh)[3], int ns, double p, double c) {
        if (p <= 0.0 || c <= 0.0) return;
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z)
                    for (int s = 0; s < ns; ++s) {
                        int xx = x + sh[s][0];
                        if (xx < 0 || xx >= L) continue;  // x open
                        int yy = ((y + sh[s][1]) % L + L) % L, zz = ((z + sh[s][2]) % L + L) % L;
                        if (U(rng) < p) addBond(id(x, y, z), id(xx, yy, zz), {c, 1.0});
                    }
    };
    place(NNs, 3, pnn, cnn);
    place(NNNs, 6, pnnn, cnnn);
    for (int y = 0; y < L; ++y)
        for (int z = 0; z < L; ++z) {
            addBond(S, id(0, y, z), {1.0, 1.0});
            addBond(T, id(L - 1, y, z), {1.0, 1.0});
        }

    // min-degree elimination of all non-terminal nodes
    std::set<std::pair<size_t, int>> pq;
    for (int v = 0; v < N; ++v) pq.insert({adj[v].size(), v});
    std::vector<std::pair<int, Edge>> nb;
    while (!pq.empty()) {
        int v = pq.begin()->second;
        pq.erase(pq.begin());
        nb.assign(adj[v].begin(), adj[v].end());
        for (auto& [u, e] : nb)
            if (u != S && u != T) pq.erase({adj[u].size(), u});
        for (auto& [u, e] : nb) adj[u].erase(v);
        adj[v].clear();
        for (size_t i = 0; i < nb.size(); ++i)
            for (size_t j = i + 1; j < nb.size(); ++j) {
                int a = nb[i].first, b = nb[j].first;
                if (a == S && b == T) {} // allowed: direct S-T edge
                Edge ne = starMeshEdge(nb[i].second, nb[j].second);
                auto it = adj[a].find(b);
                if (it == adj[a].end()) { adj[a][b] = ne; adj[b][a] = ne; }
                else { Edge m = parallel(it->second, ne, mode); adj[a][b] = m; adj[b][a] = m; }
            }
        for (auto& [u, e] : nb)
            if (u != S && u != T) pq.insert({adj[u].size(), u});
    }
    auto it = adj[S].find(T);
    return it == adj[S].end() ? 0.0 : it->second.c * it->second.P;
}

static void usage() {
    std::cerr << "options: --L n --pnn p --pnnn p --cnn c --cnnn c --sweep {c|pnn|pnnn|none}\n"
                 "         --min v --max v --steps n --samples n --seed n --out file\n"
                 "         --modes pure mixed mixedprob (any subset)\n";
}

int main(int argc, char** argv) {
    Params pr;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(); std::exit(1); } return argv[++i]; };
        if (a == "--L") pr.L = std::stoi(next());
        else if (a == "--pnn") pr.pnn = std::stod(next());
        else if (a == "--pnnn") pr.pnnn = std::stod(next());
        else if (a == "--cnn") pr.cnn = std::stod(next());
        else if (a == "--cnnn") pr.cnnn = std::stod(next());
        else if (a == "--sweep") pr.sweep = next();
        else if (a == "--min") pr.vmin = std::stod(next());
        else if (a == "--max") pr.vmax = std::stod(next());
        else if (a == "--steps") pr.steps = std::stoi(next());
        else if (a == "--samples") pr.samples = std::stoi(next());
        else if (a == "--seed") pr.seed = std::stoull(next());
        else if (a == "--out") pr.out = next();
        else if (a == "--modes") {
            pr.modes.clear();
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string m = argv[++i];
                if (m == "pure") pr.modes.push_back(PURE);
                else if (m == "mixed") pr.modes.push_back(MIXED);
                else if (m == "mixedprob") pr.modes.push_back(MIXEDPROB);
                else { usage(); return 1; }
            }
        } else { usage(); return 1; }
    }
    if (pr.L < 3) { std::cerr << "L must be >= 3\n"; return 1; }
    const int npts = (pr.sweep == "none") ? 1 : pr.steps;

    std::ofstream fout(pr.out);
    fout << "mode,L,pnn,pnnn,cnn,cnnn,csc_mean,csc_err\n";
    std::printf("%-10s %6s %6s %6s %6s  %10s %9s\n", "mode", "pnn", "pnnn", "cnn", "cnnn", "C_SC", "err");

    for (int k = 0; k < npts; ++k) {
        double t = (npts > 1) ? pr.vmin + (pr.vmax - pr.vmin) * k / (npts - 1) : 0.0;
        double pnn = pr.pnn, pnnn = pr.pnnn, cnn = pr.cnn, cnnn = pr.cnnn;
        if (pr.sweep == "c") { cnn = t; cnnn = t; }
        else if (pr.sweep == "pnn") pnn = t;
        else if (pr.sweep == "pnnn") pnnn = t;
        for (Mode m : pr.modes) {
            std::vector<double> v(pr.samples);
#pragma omp parallel for schedule(dynamic)
            for (int s = 0; s < pr.samples; ++s) {
                std::mt19937_64 rng(splitmix(pr.seed * 1000003ULL + (uint64_t)k * 7919ULL + (uint64_t)s));
                v[s] = sampleCSC(pr, pnn, pnnn, cnn, cnnn, m, rng);
            }
            double mean = 0, var = 0;
            for (double x : v) mean += x;
            mean /= pr.samples;
            for (double x : v) var += (x - mean) * (x - mean);
            double err = pr.samples > 1 ? std::sqrt(var / (pr.samples - 1) / pr.samples) : 0.0;
            fout << MODE_NAME[m] << ',' << pr.L << ',' << pnn << ',' << pnnn << ',' << cnn << ',' << cnnn
                 << ',' << mean << ',' << err << '\n';
            std::printf("%-10s %6.3f %6.3f %6.3f %6.3f  %10.5f %9.5f\n", MODE_NAME[m], pnn, pnnn, cnn, cnnn, mean, err);
        }
        std::fflush(stdout);
    }
    return 0;
}

