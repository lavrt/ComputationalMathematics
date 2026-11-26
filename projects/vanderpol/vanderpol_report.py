"""Собрать отчёт с формулами, таблицами и графиками в Markdown."""

import argparse
import json
from math import log10
from pathlib import Path

import pandas as pd

from run_experiments import FIGURES, run


TABLES = ("fixed", "adaptive", "explicit", "orders")
REQUIRED = ("summary.json", *(f"{name}.csv" for name in TABLES), *FIGURES)


def markdown_table(frame):
    """Преобразовать DataFrame с подписанными строками в Markdown-таблицу."""
    def row(values):
        formatted = []
        for value in values:
            if isinstance(value, float):
                value = f"{value:.5g}" if pd.notna(value) else "—"
            formatted.append(str(value).replace("|", r"\|"))
        return "| " + " | ".join(formatted) + " |"

    index = frame.index.to_frame(index=False)
    headers = [name or "" for name in frame.index.names] + list(frame.columns)
    lines = [row(headers), row(["---"] * len(headers))]
    for index_values, values in zip(
        index.itertuples(index=False, name=None),
        frame.itertuples(index=False, name=None),
    ):
        lines.append(row((*index_values, *values)))
    return "\n".join(lines)


def case_label(a):
    return rf"$a=10^{{{round(log10(a))}}}$"


def fixed_result(row):
    if row.status == "ok":
        return "до 20"
    reason = {"newton": "Ньютон", "diverged": "срыв"}[row.status]
    return f"{row.t_end:.6g} · {reason}"


INTRODUCTION = r"""# Проектная работа № 2. Жёсткая задача Ван-дер-Поля

**Вычислительная математика · Практикум, часть II, X.9.1**

Цель работы — решить задачу Коши на $[0,20]$ для $a=10^3$ и $10^6$, сравнить устойчивость явных и неявных методов и проверить, как шаг влияет на точность быстрых переходов. Собственные реализации включают Рунге–Кутту и Адамса–Башфорта порядков 1–4, Radau IIA порядка 3, методы Гира BDF2 и BDF3 и BDF3 в представлении Нордсика.

Таблицы и графики строятся по данным расчётных скриптов проекта."""


PROBLEM = r"""## 1. Постановка и жёсткость

Обозначим $x=y_1$ и $v=y_2$. В исходных координатах (8.1)
$$
\dot x=v,\qquad
\dot v=-a\bigl((x^2-1)v+x\bigr),\qquad
(x(0),v(0))=(2,0).
$$
Якобиан правой части
$$
J(x,v)=
\begin{pmatrix}
0 & 1 \\
-a(2xv+1)&-a(x^2-1)
\end{pmatrix}.
$$
В начальной точке $\lambda^2+3a\lambda+a=0$. При больших $a$ одно собственное значение близко к $-3a$, другое — к $-1/3$. Быстрый масштаб в окрестности старта имеет порядок $(3a)^{-1}$, тогда как заметное изменение $x$ на медленной ветви занимает время порядка единицы. При увеличении $a$ в тысячу раз допустимый для явного метода шаг в этой окрестности уменьшается примерно во столько же раз.

### Переход к представлению Льенара

Положим $q(x)=x^3/3-x$ и $w=v+a\,q(x)$. Тогда
$$
\dot w=\dot v+a(x^2-1)\dot x=-ax,\qquad
\dot x=w-a\,q(x).
$$
Получили систему (8.2) с начальными условиями $(x(0),w(0))=(2,2a/3)$. Обратная замена имеет вид $v=w-a\,q(x)$.

Для рисунков и независимой проверки используем также $z=w/a$. Тогда $\dot x=a(z-q(x))$, $\dot z=-x$. На медленных ветвях $z\approx q(x)$ при $|x|>1$. Возле $x=\pm1$ эти ветви заканчиваются. Во время быстрого перехода $z$ меняется мало, а $x$ быстро переходит к другой ветви. Это видно на фазовой плоскости $(x,z)$ и по пикам $v$ в исходных координатах."""


EXPLICIT_METHODS = r"""## 2. Явные методы

Для явных Рунге–Кутты использованы Эйлер (RK1), средняя точка (RK2), трёхстадийный метод Кутты (RK3) и классический RK4. В коде таблицы Бутчера заданы массивами $A$, $b$ и $c$. Общая формула имеет вид
$$
K_i=f\left(t_n+c_i h,\ y_n+h\sum_{j<i} a_{ij}K_j\right),
\qquad y_{n+1}=y_n+h\sum_i b_iK_i .
$$

$$
\mathrm{RK1}\ \begin{array}{c|r}0&0\\\hline&1\end{array}
\qquad
\mathrm{RK2}\ \begin{array}{c|rr}0&0&0\\1/2&1/2&0\\\hline&0&1\end{array}
$$

$$
\mathrm{RK3}\ \begin{array}{c|rrr}
0&0&0&0\\1/2&1/2&0&0\\1&-1&2&0\\\hline&1/6&2/3&1/6
\end{array}
\qquad
\mathrm{RK4}\ \begin{array}{c|rrrr}
0&0&0&0&0\\1/2&1/2&0&0&0\\1/2&0&1/2&0&0\\1&0&0&1&0\\\hline&1/6&1/3&1/3&1/6
\end{array}
$$

В методах Адамса–Башфорта
$$
y_{n+1}=y_n+h\sum_{j=0}^{p-1}\beta_j f(t_{n-j},y_{n-j}).
$$

| Метод | Коэффициенты от нового значения $f_n$ к старым |
|---|---|
| AB1 | $1$ |
| AB2 | $(3,-1)/2$ |
| AB3 | $(23,-16,5)/12$ |
| AB4 | $(55,-59,37,-9)/24$ |

Стартовые значения для AB порядка $p$ даёт RK того же порядка. RK1 и AB1 совпадают.

На тестовом уравнении $y'=\lambda y$ выбранные RK имеют полином устойчивости $R_p(z)=\sum_{k=0}^p z^k/k!$, где $z=h\lambda$. Для AB проверяется условие на корни многошаговой схемы. На левой границе отрицательного вещественного интервала один из корней равен $-1$, откуда предельное $|z|$ равно $2/\sum_j(-1)^j\beta_j$. Подстановка быстрого собственного значения в начальной точке даёт **локальный** ориентир $h_{\rm кр}=|z_{\rm кр}|/|\lambda_{\rm fast}(0)|$."""


RADAU = r"""## 3. Неявный Рунге–Кутта. Совместная СНУ в Radau IIA

Взята двухстадийная схема **Radau IIA порядка 3**. Её таблица Бутчера
$$
\begin{array}{c|rr}
1/3 & 5/12 & -1/12\\
1   & 3/4 & 1/4\\ \hline
    & 3/4 & 1/4
\end{array}
$$
задаёт систему для двух неизвестных векторов $K_1$ и $K_2$.
$$
\begin{cases}
K_1-f\bigl(t_n+\tfrac h3,\ y_n+h(\tfrac5{12}K_1-\tfrac1{12}K_2)\bigr)=0,\\
K_2-f\bigl(t_n+h,\ y_n+h(\tfrac34K_1+\tfrac14K_2)\bigr)=0.
\end{cases}
$$
Для Ван-дер-Поля это четыре скалярных уравнения. После решения
$$
y_{n+1}=y_n+h\bigl(\tfrac34K_1+\tfrac14K_2\bigr).
$$

В программе эквивалентную СНУ решаем по стадийным состояниям $Y_i=y_n+h\sum_j a_{ij}K_j$, где $K_j=f(t_n+c_jh,Y_j)$. Тогда
$$
G_i(Y)=Y_i-y_n-h\sum_j a_{ij}f(t_n+c_jh,Y_j),
\qquad
\frac{\partial G_i}{\partial Y_j}=\delta_{ij}I-h a_{ij}J(t_n+c_jh,Y_j).
$$
Последняя строка $A$ совпадает с $b^\mathsf{T}$, поэтому можно записать $y_{n+1}=Y_2$.

В модуле **nonlinear.py** переиспользован векторный шаг Ньютона из функции **system_iteration** лабораторной № 3. На каждой итерации решается $G'(Y^{(k)})\Delta=-G(Y^{(k)})$ и выполняется $Y^{(k+1)}=Y^{(k)}+s\Delta$. Начальное приближение — две копии $y_n$. Если полный шаг увеличивает норму поправки, оценённой со старым якобианом, множитель $s$ уменьшается вдвое. Остановка использует норму невязки, а вблизи машинной точности также проверяет малость поправки с поправкой на округление в невязке.

Для тестового уравнения у этой схемы $R(z)=(1+z/3)/(1-2z/3+z^2/6)$. На отрицательной вещественной полуоси $|R(z)|\le 1$, а при $z\to-\infty$ имеем $R(z)\to0$. Это объясняет подавление быстро затухающей моды при шаге, который для явной схемы уже слишком велик.

### Один численный шаг

Ниже результат первого шага метода для $a=10^3$. Под таблицами показано совпадение $Y_2$ с формулой через стадии $K_i$."""


BDF_AND_ORDER = r"""## 4. Методы Гира и представление Нордсика

На равномерной сетке реализованы формулы обратного дифференцирования
$$
\begin{aligned}
\text{BDF2}\quad &\tfrac32 y_{n+1}-2y_n+\tfrac12y_{n-1}=hf(t_{n+1},y_{n+1}),\\
\text{BDF3}\quad &\tfrac{11}{6}y_{n+1}-3y_n+\tfrac32y_{n-1}-\tfrac13y_{n-2}
=hf(t_{n+1},y_{n+1}).
\end{aligned}
$$
В обоих случаях Ньютон применяется к $G(y)=y-b-\gamma f(t_{n+1},y)$ с якобианом $I-\gamma J$. Например, у BDF3
$$
b=\frac{3y_n-\tfrac32y_{n-1}+\tfrac13y_{n-2}}{11/6},
\qquad \gamma=\frac{h}{11/6}.
$$
Стартовые значения рассчитывает Radau IIA порядка 3. На переменной сетке веса производной вычисляются по интерполяционному полиному через новое значение и $p$ предыдущих значений в фактических точках времени.

### BDF3 на равномерной сетке в представлении Нордсика

Храним коэффициенты интерполяционного полинома в переменной $\theta=(t-t_n)/h$.
$$
Z_n=(P(t_n),\ hP'(t_n),\ h^2P''(t_n)/2,\ h^3P'''(t_n)/6)^\mathsf{T}.
$$
Сдвиг центра разложения на следующий шаг даёт прогноз
$$
Z^{(p)}=\begin{pmatrix}
1&1&1&1\\0&1&2&3\\0&0&1&3\\0&0&0&1
\end{pmatrix} Z_n .
$$
Полином поправки $\ell(\theta)=(\theta+1)(\theta+2)(\theta+3)/6$ равен единице при $\theta=0$ и нулю в трёх предыдущих точках. Поэтому после поправки
$$
Z_{n+1}=Z^{(p)}+(1,11/6,1,1/6)^\mathsf{T}(y_{n+1}-Z^{(p)}_0).
$$
Условие $Z_{n+1,1}=h f(t_{n+1},y_{n+1})$ снова даёт СНУ BDF3. Первое состояние строится по трём стартовым значениям с нулевым кубическим коэффициентом. На равномерной сетке обе формы реализуют одну схему.

## 5. Проверка порядка и методика сравнения

Порядки проверены на трёхкомпонентной задаче $\dot u_i=k_i u_i+\sin t$ с известным точным решением и численным якобианом. Ошибка $E_h$ — максимум абсолютной ошибки по компонентам и точкам сетки. Использованы $k=(-1,-0{,}5,0{,}3)$, $u(0)=(1,2,-0{,}5)$, $t\in[0,2]$ и
$$
u_i(t)=e^{k_i t}\left(u_i(0)+\frac{1}{1+k_i^2}\right)-\frac{k_i\sin t+\cos t}{1+k_i^2}.
$$
Порядок оцениваем как $\log_2(E_{2h}/E_h)$.

Для Ван-дер-Поля контрольный расчёт выполнен библиотечным Radau IIA порядка 5 с относительным допуском $2\cdot10^{-11}$ и абсолютным $4\cdot10^{-13}$. Контроль проверен расчётом с допусками в 10 раз слабее и независимым интегрированием уравнений Льенара. Все исследуемые методы реализованы в проекте. SciPy используется для контрольного решения и поиска границ устойчивости RK."""


FIXED_GRID = r"""## 6. Равномерный шаг и устойчивость явных методов

Все 12 реализаций запущены из одного начального состояния на $[0,20]$ с общими шагами $0{,}02$, $0{,}005$ и $0{,}00125$. Для $a=10^3$ добавлен прогон с $h=0{,}0005$ для RK4 и неявных схем. В таблице **срыв** означает, что численное значение перестало быть конечным или $\|y\|_\infty$ превысила $50a$. Метка **Ньютон** означает, что не удалось решить СНУ для очередного шага. Указано время последней принятой точки. Такой сбой возможен даже при подавлении быстрой затухающей моды. Крупный шаг может дать плохое начальное приближение для Ньютона или исказить форму перехода."""


STABILITY_EXPERIMENT = r"""Крестик отмечает последнюю принятую точку при остановке расчёта. Слишком грубая сетка может даже дать продолжение кривой с неверным моментом перехода. Поэтому факт достижения $t=20$ проверяется вместе с ошибкой относительно контроля. При $a=10^3$ RK4 прошёл весь интервал с $h=0{,}0005$, но при $h=0{,}00125$ вышел за предел нормы после $t=0{,}0075$. На последней сетке все четыре неявные реализации дошли до $t=20$.

При $a=10^6$ все три исследованные равномерные сетки оказались слишком грубыми для неявных схем в окрестности первого перехода. Для явной RK4 даже начальная оценка $h_{\rm кр}\approx9{,}28\cdot10^{-7}$ даёт около $2{,}15\cdot10^7$ шагов на всём интервале при постоянном шаге на границе устойчивости. Устойчивый короткий расчёт для этого параметра проверен в следующем эксперименте.

Для отдельной проверки ограничения устойчивости все явные методы также запущены на коротком промежутке $0\le t\le25/a$. На нём хорошо видна быстрая начальная релаксация. Для каждой схемы взяты шаги около $0{,}8h_{\rm кр}$ и $1{,}3h_{\rm кр}$ с округлением количества шагов до целого. На рисунке показаны RK4 и AB4. Таблица содержит фактические прогоны всех явных схем. Ошибка берётся по принятым точкам, поэтому при ранней остановке она относится только к рассчитанному отрезку."""


ADAPTIVE_GRID = r"""## 7. Интегральные кривые и фазовый портрет

Полные траектории получены адаптивными Radau3, BDF2 и BDF3 в исходных координатах (8.1). Radau3 запущен с $r=10^{-6}$ и $h_{\max}=0{,}04$, затем с $r=10^{-8}$ и $h_{\max}=0{,}01$. Для $a=10^6$ добавлен расчёт с $r=10^{-10}$ при том же $h_{\max}=0{,}01$. Абсолютный допуск равен $r/50$. Стартовый шаг $0{,}08/a$. В адаптивных BDF2 и BDF3 использованы $r=10^{-6}$ и $h_{\max}=0{,}04$. Временные кривые и фазовые портреты показывают Radau3 с самым строгим допуском для каждого $a$, BDF3 и контроль.

У Radau3 сравниваются полный шаг и два половинных, оценивается ошибка результата двух половинных шагов $(y_{h/2,h/2}-y_h)/(2^3-1)$. У методов Гира индикатор шага — разность между найденным решением и экстраполяцией полиномом степени $p$ по прошлым точкам. В обеих схемах индикатор отнесён к масштабу $r/50+r\max(|y_n|,|y_{n+1}|)$ по каждой компоненте. Шаг принимается, если наибольшее нормированное значение не больше единицы, иначе он уменьшается. При отказе Ньютона шаг также уменьшается. В таблицах считаются попытки решения СНУ, включая отклонённые шаги."""


PHASE_AND_STEPS = r"""Левые фазовые графики показывают именно $y_2$ от $y_1$ в обозначениях (8.1). Правые показывают ту же динамику в масштабированных координатах Льенара, где видны две медленные ветви и два быстрых перехода. В координатах Льенара виден криволинейный контур с двумя почти горизонтальными участками. Криволинейный параллелограмм преподаватель упомянул в записи как ориентир.

На следующих графиках слева показан фактический шаг до первого скачка. На правых графиках время каждого решения отсчитывается от его собственного момента $t_*$, когда $x=0$. Такая привязка показывает форму перехода отдельно от ошибки его момента. Ошибки моментов приведены в таблице выше. Максимумы ошибок и амплитуд вычислены по точкам соответствующей сетки."""


CONCLUSIONS = r"""## 8. Выводы

- Разделение масштабов видно как по начальной линеаризации, так и по расчётам. Границы шага в коротком тесте уменьшаются примерно в тысячу раз при переходе от $a=10^3$ к $a=10^6$. Шаги ниже локальной границы подавляют затухающую моду, а выше неё возникают растущие колебания.
- Неявные методы позволяют брать крупные шаги на медленных участках. Прогоны на равномерной сетке показывают, что подавления жёсткой моды недостаточно для точного прохождения каждого скачка. Адаптивный шаг уменьшается вблизи скачков, после чего снова растёт.
- Даже небольшая ошибка момента перехода даёт большую поточечную ошибку $y_2$ в узкой окрестности скачка. Поэтому точность проверяется по времени перехода, форме импульса и фазовой траектории.
- Совместная СНУ для стадий Radau и СНУ в методах Гира решаются одним адаптированным модулем Ньютона. Численный тест подтверждает порядки всех схем и эквивалентность двух представлений BDF3 на равномерной сетке."""


PRESENTATION = r"""### Доклад на 7 минут

1. **1 минута.** Постановка Ван-дер-Поля, параметры $a$ и два временных масштаба.
2. **1 минута.** Короткий эксперимент с RK4 и AB4 по обе стороны границы устойчивости.
3. **2 минуты.** Таблица Бутчера Radau IIA, совместная СНУ для стадий и один шаг с Ньютоном. Кратко показать, где возникает СНУ в BDF3.
4. **2 минуты.** Показать, как меняется шаг около перехода, и сопоставить временные графики с фазовыми траекториями.
5. **1 минута.** Сравнить точность моментов перехода и подвести итог по равномерной и адаптивной сеткам.

### Материалы

- Практикум по вычислительной математике, часть II, § X.9.1, и пояснение преподавателя на семинаре.
- Лабораторная работа № 3 по нелинейным уравнениям и системам, функция **system_iteration**.
- Для контрольного интегратора — [документация SciPy по solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
- Таблица Radau IIA — [учебный материал Ulm University, Angewandte Numerik 2](https://www.uni-ulm.de/fileadmin/website_uni_ulm/mawi.inst.070/ws13_14/AngewandteNumerik2/Vorlesungsskript/AngNum2_03_Komplett.pdf)."""


def build_report(results):
    if not all((results / name).is_file() for name in REQUIRED):
        run(results)

    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    fixed, adaptive, explicit, orders = [
        pd.read_csv(results / f"{name}.csv") for name in TABLES
    ]
    parts = []

    def table(frame):
        parts.append(markdown_table(frame))

    def figure(name, caption):
        parts.append(f"![{caption}]({name})")

    def case_table(field_names):
        return pd.DataFrame(
            [{label: case[key] for key, label in field_names}
             for case in summary["cases"].values()],
            index=[int(a) for a in summary["cases"]],
        ).rename_axis("a")

    parts.extend((INTRODUCTION, PROBLEM))

    parts.append(EXPLICIT_METHODS)

    edges = explicit[explicit["regime"] == 0.8].pivot(
        index="method", columns="a", values="h_critical"
    )
    table(edges.rename_axis("Метод").rename(
        columns={1000: "h кр, a=10³", 1000000: "h кр, a=10⁶"}
    ))

    parts.append(RADAU)

    stage = summary["stage_example"]
    table(pd.DataFrame(stage["y_stage"], index=["Y₁", "Y₂"], columns=["x", "v"]))
    table(pd.DataFrame(stage["k"], index=["K₁", "K₂"], columns=["x′", "v′"]))
    parts.append(
        f"$h={stage['h']:.0e}$, $y_{{n+1}}=({stage['next_y'][0]:.9f}, "
        f"{stage['next_y'][1]:.9f})$. Разность двух формул в норме "
        f"$\\|\\cdot\\|_\\infty$ равна **{stage['consistency']:.2e}**."
    )
    table(pd.DataFrame({"Невязка": stage["residual"]}).rename_axis("Итерация Ньютона"))

    parts.append(BDF_AND_ORDER)

    order_table = orders[orders["h"] == 0.025].set_index("method")
    table(order_table[["order", "error", "slope"]].rename(columns={
        "order": "Заявленный порядок", "error": "Ошибка при h=0,025", "slope": "Наблюдаемый порядок"
    }))
    parts.append(
        "На контрольной задаче максимальное различие двух форм BDF3 равно "
        f"**{summary['nordsieck_control_max_diff']:.2e}**. "
        "Для Ван-дер-Поля при $a=10^3$ и $h=0{,}0005$ обе формы дошли до $t=20$. "
        "Их максимальное абсолютное различие по компонентам и узлам равно "
        f"**{summary['cases']['1000']['nordsieck_max_diff']:.2e}**."
    )

    table(case_table([
        ("first_zero", "Первый переход x=0"), ("transitions", "Число переходов"),
        ("x_end", "x(20)"), ("v_end", "v(20)"), ("peak_v_over_a", "max |v|/a"),
    ]))
    table(pd.DataFrame([
        {
            "a": int(a),
            "Δt переходов при уточнении": case["reference_check"]["delta_t_max"],
            "Δx при уточнении": case["reference_check"]["delta_x_max"],
            "Δ(v/a) при уточнении": case["reference_check"]["delta_v_over_a_max"],
            "Δx при замене Льенара": case["lienard_check"]["max_x"],
            "Δ(w/a) при замене Льенара": case["lienard_check"]["max_w_scaled"],
        } for a, case in summary["cases"].items()
    ]).set_index("a"))

    parts.append(FIXED_GRID)

    methods = orders["method"].drop_duplicates().tolist()
    fixed_display = fixed.assign(Результат=fixed.apply(fixed_result, axis=1))
    for a, group in fixed_display.groupby("a"):
        parts.append(f"**{case_label(a)}**")
        table(group.pivot(index="method", columns="h", values="Результат")
                .reindex(methods).sort_index(axis=1, ascending=False)
                .fillna("—").rename_axis(index="Метод", columns="Шаг"))
    completed = fixed[fixed["status"] == "ok"]
    table(completed[["a", "method", "h", "error_x", "error_v_over_a", "first_zero_error", "x_end"]]
            .rename(columns={"method": "Метод", "h": "Шаг", "error_x": "max |Δx|",
                             "error_v_over_a": "max |Δv|/a", "first_zero_error": "|Δt₁|",
                             "x_end": "x(20)"}).set_index(["a", "Метод", "Шаг"]))
    figure("fixed.png", "Решения на равномерных сетках")

    parts.append(STABILITY_EXPERIMENT)

    for a, group in explicit.groupby("a"):
        parts.append(f"**{case_label(a)}**")
        exp_view = group.pivot(index="method", columns="regime", values=["tau_end", "max_v_error"])
        exp_view.columns = ["τ конца, 0,8hкр", "τ конца, 1,3hкр",
                            "Ошибка v, 0,8hкр", "Ошибка v, 1,3hкр"]
        table(exp_view.reindex(methods[:8]).rename_axis("Метод"))
    figure("explicit.png", "Проверка устойчивости RK4 и AB4")

    parts.append(ADAPTIVE_GRID)

    columns = {
        "method": "Метод", "rtol": "r", "steps": "Шаги", "rejected": "Отказы",
        "solves": "Решения СНУ", "h_min": "min h", "h_max": "max h",
        "first_zero_error": "|Δt₁|", "last_zero_error": "|Δt послед.|",
    }
    for a, group in adaptive.groupby("a"):
        parts.append(f"**{case_label(a)}**")
        table(group[list(columns)].rename(columns=columns).set_index("Метод"))
    figure("trajectories.png", "Интегральные кривые")
    figure("phase.png", "Фазовые портреты")

    parts.append(PHASE_AND_STEPS)

    figure("steps.png", "Шаги адаптивных методов и быстрые переходы")

    error_columns = {
        "method": "Метод", "error_x": "max |Δx| в узлах",
        "error_v_over_a": "max |Δv|/a в узлах", "peak_v_over_a": "max |v|/a",
        "x_end": "x(20)", "v_end": "v(20)",
    }
    for a, group in adaptive.groupby("a"):
        parts.append(f"**{case_label(a)}**")
        table(group[list(error_columns)].rename(columns=error_columns).set_index("Метод"))

    parts.append(CONCLUSIONS)

    loose = adaptive[adaptive["method"] == "Radau3"].set_index("a")
    tight = adaptive[adaptive["method"].str.startswith("Radau3")].sort_values("rtol")
    tight = tight.drop_duplicates("a").set_index("a")
    lines = []
    for a in summary["cases"]:
        number = int(a)
        ref = summary["cases"][a]
        lines.append(
            f"- При {case_label(number)} первый переход в контрольном расчёте наступил при "
            f"**$t_*={ref['first_zero']:.8f}$**. Всего переходов через $x=0$ за время расчёта — "
            f"**{ref['transitions']}**. "
            f"Уточнение Radau3 изменило ошибку первого перехода с "
            f"**{loose.loc[number, 'first_zero_error']:.2e}** до "
            f"**{tight.loc[number, 'first_zero_error']:.2e}**. "
            f"Ошибка момента последнего перехода на самой подробной сетке — "
            f"**{tight.loc[number, 'last_zero_error']:.2e}**."
        )
    parts.append("\n".join(lines))

    parts.append(PRESENTATION)

    report = results / "vanderpol_report.md"
    report.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parent / "results",
        help="Папка с расчётными данными и отчётом",
    )
    print(build_report(parser.parse_args().results).resolve())


if __name__ == "__main__":
    main()
