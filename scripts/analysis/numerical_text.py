"""PRL prose for the three sections generated from archived transfer records."""
from pathlib import Path
import re


def revise_numerics(folder):
    path = folder/'critical_check.tex'
    text = path.read_text()
    table = text[text.index(r'\begin{center}'):text.index(r'\end{center}')+len(r'\end{center}')]
    opening = text[:text.index(r'\begin{center}')]
    residual = opening.split('largest relative eigenpair residual was ')[1].split('. Direct')[0]
    agreement = opening.split('in relative root error to ')[1].strip().rstrip('.')
    path.write_text(r"""At isotropic criticality the scaled gaps $W^2\gamma_1$ and
$W^2\gamma_2$ reach their sampled maxima at $W=24$. Both remain
above the limiting coefficient $11.91$ at the largest widths studied.
Dashes denote untested pairs. Widths above 32 are exploratory in
this comparison.

""" + table + r"""

The exterior exponential in (A2) terminates after $b$ pair insertions.
The factorization $K=FDF^\top$ with $F_{ij}=a^{i-j}$ for $i\ge j$
and zero otherwise, $D_{11}=t$ and $D_{jj}=t(1-a^2)$ for $j>1$,
permits a matrix-free application of $\Gamma(K)$. Each adjacent row
addition in $F$ moves one particle to a vacant neighboring site
with amplitude $a$.

Double-precision symmetric Lanczos iteration from the all-ones vector
gave a maximum relative eigenpair residual of """ + residual + r""".
At $W=4,8$ the largest relative discrepancy from dense enumeration
was """ + agreement + r""". Sign changes in small computed components
limit the use of componentwise ratio bounds at large widths.
The archive retains two mask overflows and one failed dense index
conversion alongside the corrected calculations with arbitrary-precision
masks and integer array indices.
""")
    path = folder/'tower_data.tex'
    text = path.read_text()
    revised = r"""The minimum $b$ for simultaneous $5\%$ relative accuracy in the
first three odd gaps is one at $2\le W\le6$ and two at $7\le W\le12$.
Only two odd gaps exist at $W=2$. The comparison includes both
parity blocks at every $0\le b\le\lfloor W/2\rfloor$. At $W=12$,
$b=2$ gives a first-gap error of $4.91\%$.

At $W=64$ and $b=1$, the matrix-free values of $W^2\gamma_{b,j}$
are $(14.190,56.302,125.009)$ for $j=1,2,3$. The first exceeds its
limit $11.914$ by $19.1\%$. Finite-width corrections remain substantial
even when the gap ratios approach their limits.

\paragraph{Reflection symmetry.}
An all-ones initial vector has zero overlap with reflection-odd modes.
Its use in \texttt{critical1} is restricted to the Perron eigenvalue.
The calculation without reflection decomposition in \texttt{tower1} uses
standard normal initial vectors with seed $9182+100W+2b+r$ in
occupation parity $r$. At $b=1$ and $W=4,8,12,64$, normalized sums
and differences of each mask and its reversal resolve the two
reflection sectors. Separate diagonalizations give three eigenvalues
per sector with standard normal initial vectors and seeds $73000+2W$
and $73001+2W$, respectively. """ + text[text.index('The three largest roots after merging'):]
    # Require all generated decimal observations to survive the prose edit.
    assert sorted(re.findall(r'\d+\.\d+',text))==sorted(re.findall(r'\d+\.\d+',revised))
    path.write_text(revised)
    path = folder/'cylinder_data.tex'
    text = path.read_text()
    path.write_text(r"""At isotropic criticality the constant and first nonconstant
Fourier modes have distinct decay scales (Table~\ref{tab:cylinder}).
The even momentum grid is antiperiodic. The odd grid is periodic
with one unpaired momentum $q_l=2\pi l/W$, $l=0,1$.
The leading eigenvalue coupled to each normalized singleton Fourier
state determines $\gamma_l=\log(\Lambda_0/\Lambda_1(q_l))$.
The ratio $R_l$ of its squared overlap to the squared even vacuum
overlap fixes the leading term $R_l e^{-(M+1)\gamma_l}$ for that
momentum in $tW\tau_b^{\rm cyl}$.

""" + text[text.index('We used 80 decimal digits'):].replace(
        r'We used 80 decimal digits in \texttt{mpmath}.',
        r'The three Fourier blocks of A.9 were evaluated at 80 decimal digits in \texttt{mpmath}.'))


if __name__ == '__main__':
    revise_numerics(Path('paper/sections'))
