# The sharp universal factor at a positive initial norm

This supplementary calculation was developed after the [study plan](plan.md). It uses the frozen quadratic problems in [the main note](theory.md) and no benchmark observations.

**Theorem.** For $h=2\tau>0$ the largest constant $\gamma$ such that $S\geq\gamma J$ for every finite list with positive total unpenalized gain satisfies

$$
0.9903472644261834100 <\gamma< 0.9903472644261834101.
$$

Here $S$ is the sequential penalized gain and $J$ is the best joint penalized gain on the same list. The mass that minimizes the envelope ratio is unique. Its value in units of $\tau^2$ lies between $54.60598757356302104$ and $54.60598757356302106$. At that mass, increasingly long lists of equal gains approach the bound. The factor concerns commitment to jumps for one field with all offers held fixed. It gives no lower bound on predictive performance.

## 1. Reduce to the ratio of two curves

Divide all magnitudes and roots by $\tau$ and all scores by $\tau^2$, so $\tau=1$ and $h=2$ in what follows. Write $M>0$ for the scaled mass. By the sharp envelope theorem in the main note, the infimum of $S$ at mass $M$ is $C(x)$, where

$$
B(x)=x^2-4+4(x-2)+2\log(x/2)=M,\qquad C(x)=x^2+2x-8.
$$

If $y$ denotes the final root of the joint optimizer, its stationarity equation and score give

$$
G(y)=(y^2-4)(1+1/y)^2=M,\qquad J=D(y)=y^2-8/y .
$$

Both $B$ and $G$ are strictly increasing from zero to infinity on $[2,\infty)$. Parameterize by $y>2$ and let $x=x(y)=B^{-1}(G(y))$. We seek the infimum of $L(y)=C(x(y))/D(y)$. The ratio of the two derivatives with respect to mass is

$$
k(y)=\frac{C'(x)/B'(x)}{D'(y)/G'(y)}
=\frac{x(y+1)}{y(x+1)} .
$$

Consequently $L$ is the running mean of $k$ with positive weight $D'$, starting at 2. At the left endpoint $L\to k(2)=1$. At infinity $x/y\to1$ since $B(x)\sim x^2$ and $G(y)\sim y^2$, giving $L\to1$ there as well.

## 2. Prove a single turning point

We first show that $k$ strictly decreases and then strictly increases. From $B'(x)=2(x+1)^2/x$ and $G'(y)=2(y+1)(1+4/y^3)$,

$$
\frac{k'}{k}=
\frac{1}{y(y+1)}\left(\frac{F(y)}{(x+1)^3}-1\right),\qquad
F(y)=(y+1)^2(y+4/y^2).
$$

Put $A=F^{1/3}$. Since $F$ increases for $y\geq2$ and $A(2)=3$, the sign of $k'$ is the sign of $T(y)=B(A-1)-G(y)$. Differentiation gives

$$
\frac{T'}2=\frac{F'}{3(A-1)}-\frac{F}{y(y+1)}.
$$

Thus $T'$ has the sign of $P-A$, where

$$
P=1+\frac{y(y+1)F'}{3F}=\frac{3y^4+4y^3+4}{3(y^3+4)}.
$$

Both sides are positive. Cubing and clearing denominators yields the sign of the polynomial

$$
y^2(3y^4+4y^3+4)^3-27(y+1)^2(y^3+4)^4.
$$

The coefficients at degrees 0 through 11 are negative, those at 12 and 13 are positive, and the degree-14 terms cancel. The [certificate](constant.py) multiplies the integer polynomials to check these signs. Dividing by $y^{11}$ therefore gives a strictly increasing function on the positive axis. At 2 we have $P=7/3<3=A$, and eventually the leading term dominates. Hence $T'$ changes sign once from negative to positive. Also $T(2)=0$ and $T(y)\to\infty$ since $A=y+2/3+O(1/y)$ gives $T(y)=4y/3+O(\log y)$. This proves the claimed single turn of $k$.

Finally set $N(y)=D(y)k(y)-C(x(y))$. We have $N(2)=0$, $N'=Dk'$, and $L'=D'N/D^2$. Therefore $N$ first decreases below zero and then increases. It must cross zero because $L$ tends to one at both ends and strictly decreases initially. The crossing is unique, locates the global minimum of $L$, and satisfies $L=k$.

## 3. Certify the minimum with rational arithmetic

Define $H(x,y)=D(y)(1+1/y)-C(x)(1+1/x)$. On the curve $x=x(y)$ it equals $(1+1/x)N(y)$. At fixed $y$ it strictly decreases in $x$ since $C(x)(1+1/x)=x^2+3x-6-8/x$.

The [script](constant.py) supplies rationals $a<b$ and $c<d$ with $B(a)<G(c)$, $B(b)>G(d)$ and $H(a,c)<0<H(b,d)$. Thus $N(c)<0<N(d)$, the minimizing $y$ belongs to $(c,d)$ and its $x$ belongs to $(a,b)$. At the minimum $L=k$, so the certified ratio lies between $a(d+1)/(d(a+1))$ and $b(c+1)/(c(b+1))$. The normalized mass lies between $G(c)$ and $G(d)$.

For $z=(x-2)/(x+2)$, the only transcendental term $2\log(x/2)$ equals $4\sum_{j\geq0}z^{2j+1}/(2j+1)$. After $n$ terms its remaining positive tail is bounded by $4z^{2n+1}/((2n+1)(1-z^2))$. The script uses $n=56$ and exact fractions for all comparisons. Run from the repository root with

~~~powershell
python -BS research/offset256/constant.py
~~~

The decimal strings are certified endpoints. The separate floating-point ratio is a display value.
