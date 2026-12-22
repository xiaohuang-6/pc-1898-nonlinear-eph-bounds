# PC-001898 (Partial Result): Nonlinear Quantum Ionic-Fluctuation Renormalization of Static Electron–Phonon Coupling

This repository contains a **partial result** for **PC-001898** (*Nonlinear quantum ionic-fluctuation renormalization of electron-phonon coupling vertices*): five proved and machine-checked analytical theorems with strictly outward-rounded `flint.arb` infinite-dimensional $L^2(\mathbb{R})$ enclosures, together with a complete 6,144-row numerical and physical audit of the accompanying 1D anharmonic oscillator benchmark (`data/results_{0..5}.json.gz`).

## Scope

- **Solved and certified here:** Single-mode anharmonic nuclear Hamiltonian $H(g) = -\frac{1}{2}\partial_x^2 + \frac{1}{2}x^2 + \frac{g}{4}x^4$ ($g \in [0, 1]$, $T \in \{0.05, 0.4, 1.2\}$) with linear ($x$), cubic-dressed ($x + k x^3$), and mixed ($x + \frac{1}{2}x^2 + k x^3$) coupling vertices, mapped rigorously to the static limit of the Bianco–Errea nuclei-mediated interaction $W^{\mathrm{ph}}$ (`arXiv:2303.02621v2`, `arXiv:2603.03492v2`).
- **Left open:** First-principles Kohn–Sham matrix elements in 3D hydride crystals, frequency-dependent Eliashberg equations, Coulomb pseudopotentials $\mu^*$, and material-specific $T_c$ predictions across compressed high-$T_c$ superhydrides and ambient-pressure PdH/PdD/PdT.

## Key Results

1. **Theorem 1 (Parity & Kubo vs. Matsubara-$0$):** Under $\mathrm{Tr}((1+x^6)e^{-\beta H}) < \infty$ (automatic for the quartic oscillator at all $g \ge 0, T > 0$, whereas $V(x)=\log(1+x^2)$ has $Z = +\infty$ for $T \ge 2$ via $E_{n-1} \le \frac{\pi^2}{2} + \log(1+n^2)$), $A_{0,1}^2[\mathrm{both}] = A_{0,1}^2[\mathrm{cub}]$ identically; the quadratic term $c x^2$ acts strictly in even-$\Delta n \ge 2$ multiphonon transitions. For odd vertices (and at $c = 0$ or $T \to 0^+$), the retarded static Kubo susceptibility $\chi^{\mathrm{Kubo}}_f$ equals $-W^{\mathrm{ph}}_{f,f}(i\omega_l = 0)$, whereas for `both` at finite $T$ it omits $\chi^{\mathrm{diag}}_{c x^2} = \beta c^2\,\mathrm{Var}_P(\langle n|x^2|n\rangle)$, which equals $0$ at $c = 0$ and is strictly positive for all $c \neq 0$ (proved via the Wronskian of $\psi_0, \psi_1$, giving strictly increasing $\psi_1/\psi_0$ on $x > 0$ and hence $\langle 1|x^2|1\rangle > \langle 0|x^2|0\rangle$; for $c = 0.5$, it is $89.3\%$ of $\chi^{\mathrm{Kubo}}_{0.5x^2}$ at $g=0, T=1.2$ and $54.3\%$ at $g=1.0, T=1.2$).
2. **Theorem 2 (Exact Harmonic Limit & $GW^{\mathrm{ph}}$ Splitting):** Closed forms in $q = \coth(\beta/2)$ prove term-by-term equivalence at $T=0$ with `arXiv:2303.02621v2` Eq. (105) (while bare vertices overestimate $\chi_1$ by $16\times$ and $\chi_{\mathrm{cub}}$ by $6\times$ at $k = -0.5$), show exact finite-$T$ splitting of the $n=3$ $GW^{\mathrm{ph}}$ bubble into a 1-phonon thermal-scattering term $\frac{9}{8}k^2(q^2-1)$ and a 3-phonon term $\frac{1}{8}k^2(3q^2+1)$, and establish universal non-vanishing minima $\min_k \chi_1 \in [0, \frac{1}{3})$ and $\min_k \chi_{\mathrm{cub}} \in [\frac{2}{11}, \frac{2}{5})$.
3. **Theorem 3 (Ward Identity, SSCHA-Form Lower Bound & Gap Bound):** Non-perturbative identity $\chi^{\mathrm{Kubo}}_{f, V_g'} = \langle f'\rangle_{g,T}$ yields $\chi^{\mathrm{Kubo}}_f \ge (1 + 3k\langle x^2\rangle)^2 / (1 + 3g\langle x^2\rangle) + c^2\chi^{\mathrm{Kubo}}_{x^2}$, exact along $k = g$ with explicit orthogonal remainder $\left(\frac{k-g}{1+3g\langle x^2\rangle}\right)^2\chi^{\mathrm{Kubo}}_{x^3-3\langle x^2\rangle x}$. Self-contained log-concavity proves $E_1(g)-E_0(g) \ge 1$ and $\chi^{\mathrm{Kubo}}_x(g,0) \le (E_1-E_0)^{-2} \le 1$.
4. **Theorem 4 (Certified $L^2(\mathbb{R})$ Benchmarks):** Monotone $g$-continuation with Kato–Temple, Davis–Kahan, recursive moment ($\le x^{12}$), Parseval Bessel tail, and harmonic tail bounds certifies 7 $(g, T)$ benchmarks in `flint.arb` (230/230 strictly non-degenerate outward intervals including 9 Theorem 1 $\langle 0|x^2|0\rangle, \langle 1|x^2|1\rangle$, and difference intervals, radius $\le 1.81\times 10^{-12}$, Ward error $\le 5.97\times 10^{-11}$). At $k=-0.5, T=0.05$, bare $GW^{\mathrm{ph}}$ overestimates $\chi_{\mathrm{cub}}$ by $3.42$–$5.25\times$ while averaged $GW^{\mathrm{ph}}$ is within $-7.44\%$ to $+0.27\%$; at $T=1.2$, non-Gaussianity pushes exact finite-$T$ SSCHA $GW^{\mathrm{ph}}$ to $+35.3\%$ to $+67.3\%$ error on $\chi_{\mathrm{cub}}$ and $+31.91\%$ to $+46.69\%$ overestimate on $\chi^{\mathrm{diag}}_{0.5x^2}$ (and drops $66.9$–$80.8\%$ of $\chi_{\mathrm{cub}}$ if the $T=0$ formula Eq. (105) is used at $\sigma_{\mathrm{S}}^2(T)$).
5. **Theorem 5 (6,144-Row Audit):** Zero missing/NaN/negative rows, parity error $\le 2.33\times 10^{-13}$, solver replay error $\le 1.43\times 10^{-14}$. Quantifies $\mathcal{O}(h^2)$ discretization error, $L=7$ Dirichlet hard-wall distortion at $g=0$ ($E_{39} = 48.613$ vs. $39.479$, $+23.1\%$ above exact $39.5$, shifting $\chi_{\mathrm{cub}}$ by $9.97\times 10^{-5}$ at $T=1.2, k=0.5$), and $5.16\%$ ($n=480$) / $1.30\%$ ($n=960$) relative multiphonon error at $(g, k, T) = (5/31, -1/62, 0.05)$ due to $84.4\%$ destructive cancellation in $\langle 0|x + kx^3|3\rangle$.

## Files

- `proof.md` — full proofs, certified benchmark tables, audit tables, and 18 verified references.
- `verify.py` — standalone verifier using `flint.arb` (strictly outward `arf.man_exp()` $\to$ `Decimal` rounding), `sympy`, `numpy`, and `scipy`.
- `verify.sh` — single-thread reproducible wrapper around `verify.py`.
- `check_output.txt` — exact stdout of `sh verify.sh` (`EXIT=0`, `SUMMARY_JSON "status": "PASS"`).
- `data/results_{0..5}.json.gz` — deterministic gzipped copies of all 6 benchmark shards (6,144 rows).
- `log.md` — factual audit and derivation log.
- `candidate.json` — structured result summary and metadata.

## Reproduction

```sh
sh verify.sh
```

Requires Python 3 with `python-flint`, `numpy`, `scipy`, and `sympy`. Runs single-threaded in ~11.4 seconds and outputs `SUMMARY_JSON` with `"status": "PASS"`, matching `check_output.txt` byte-for-byte.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
