"""Собирает автономную страницу из агрегатов. Исходные окна не публикуются."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
head="""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MarketScreener · Контроль качества</title><link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#19283d;font:16px/1.5 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}
main,header div{width:min(1060px,93%);margin:auto}header{background:#121f38;color:white;padding:22px 0}
header div{display:flex;justify-content:space-between;align-items:center}header b{font-size:20px}a{color:inherit}
h1{font-size:clamp(26px,4vw,40px);line-height:1.2;margin-bottom:12px;letter-spacing:-.7px}h2{font-size:21px;margin:0 0 6px}
p{max-width:85ch;margin:6px 0 16px}article{border:1px solid #dfe6ef;border-radius:16px;background:white;margin:18px 0;padding:clamp(14px,3vw,26px)}
.row{display:flex;flex-wrap:wrap;gap:12px} .stat{flex:1;min-width:130px;padding:14px 18px;background:#e8f0fc;border-radius:14px}
.stat b{display:block;font-size:26px}small,.hint{color:#52657c;font-size:14px}
.wrap{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{text-align:right;padding:12px 10px;border-bottom:1px solid #e8ecf1}
td:first-child,th:first-child{text-align:left;padding-left:0}th{font-size:13px;font-weight:600;color:#52657c}
td strong{color:#1555b5}td span{height:5px;border-radius:7px;display:block;margin:4px 0 0 auto;background:#3065d7}
section{display:none}label{cursor:pointer;display:inline-block;background:white;border:1px solid #c9d6e6;padding:8px 14px;border-radius:10px;margin:6px 4px 2px 0}
input[type=radio]{position:absolute;opacity:0}input:checked+label{background:#15375d;color:white}input:focus-visible+label{outline:3px solid #2087ea}
#both:checked~.both,#first:checked~.first,#last:checked~.last{display:block}
#zero:not(:checked)~section .filtered,#zero:checked~section .raw{display:none}
#zero+label{border:none;background:none;color:#243f61;font-size:14px;padding-left:4px}
#zero{accent-color:#196a69}footer{margin:20px 0 44px}summary{cursor:pointer;font-weight:600}details{margin-top:16px}
@media(max-width:620px){
header div span{font-size:12px}label{padding:7px 9px;font-size:14px}#zero{vertical-align:middle}
#zero+label{width:calc(100% - 34px);vertical-align:middle;line-height:1.3}
table,tbody{display:block}thead{display:none}tr{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid #dfe6ef;padding:8px 0}
td,td:first-child{padding:3px 4px;text-align:left;border:none}td:first-child,td:nth-child(2){font-weight:bold;font-size:16px}
td:nth-child(2){text-align:right}td:nth-child(2) strong:before{content:'F1 · '}td span{display:none}
td:nth-child(n+3):before{display:block;font-size:12px;color:#52657c}
td:nth-child(3):before{content:'Сигналов'}td:nth-child(4):before{content:'Верно'}
td:nth-child(5):before{content:'Точность'}td:nth-child(6):before{content:'Полнота'}
}.grid{display:grid;grid-template-columns:1.35fr repeat(3,1fr);margin:14px 0 24px;text-align:right}
.grid>*{padding:9px 7px;border-bottom:1px solid #dfe6ef;align-content:center}
.grid strong{color:#52657c;font-size:.92em}.grid b,.grid strong:first-child{text-align:left}
.grid .win{background:#e2f5ee;color:#065f46;font-weight:700}
.moves{grid-template-columns:1.3fr 1fr 1fr 1.65fr}
@media(max-width:540px){.grid{font-size:clamp(10px,3vw,14px)}.grid>*{padding:8px 2px;overflow-wrap:anywhere}}
#sampleArchive:checked~section .apiSample,#sampleApi:checked~section .fullSample{display:none}
#sampleArchive:checked+label,#sampleApi:checked+label{background:#087365}
#sampleArchive:checked~.apiNote,#sampleApi:checked~.archiveNote{display:none}
#sampleApi:checked~#archive-detail{display:none}
.quality .slice{display:none}
.quality input[id$="-all"]:checked~.all,.quality input[id$="-up"]:checked~.up,.quality input[id$="-down"]:checked~.down{display:block}
.quality .grid{grid-template-columns:1fr 1.15fr 1fr 1fr}
.quality i{display:block;height:5px;border-radius:4px;background:#1a68b7;margin:4px 0 0 auto}
.quality .grid span:nth-child(4n) i{background:#087365}
</style><header><div><b>MarketScreener</b><span>Проверка моделей · 1m</span></div></header>
<main><h1>Что меняется при выборе модели</h1>
<p>18 и 19 декабря 2026 года. Пороги и веса зафиксированы до сравнения. В каждом окне 64 закрытые минуты.</p>
<input type="radio" name="sample" id="sampleArchive" checked><label for="sampleArchive">Полный архив</label>
<input type="radio" name="sample" id="sampleApi"><label for="sampleApi">Записи Анны</label>
<p class="hint archiveNote">Все доступные дневные файлы. Нужны десять будущих минут. Шаг цены оцениваем по первому окну непрерывного участка.</p>
<p class="hint apiNote">Короткие фрагменты потока. Для разворота нужны три будущие минуты, для направления — десять. Шаг цены оценён по октябрьской истории. Выборки пересекаются.</p>
<input type="radio" name="date" id="both" checked><label for="both">Оба дня</label>
<input type="radio" name="date" id="first"><label for="first">18 декабря</label>
<input type="radio" name="date" id="last"><label for="last">19 декабря</label>
<br><input type="checkbox" id="zero" checked><label for="zero">При нулевом объёме последней свечи обе модели воздерживаются</label>
"""
def fmt(x,n=5):
    return f"{x:.{n}f}".replace(".",",")

def panel(df,flag):
    sub=df[df.block_last_zero==flag]
    def pick(base,cand):
        return sub[(sub.baseline==base)&(sub.candidate==cand)].iloc[0]
    turn=pick("v1_turn","v2_turn")
    agree=pick("v1_turn","turn_agree")
    union=pick("v1_turn","turn_union")
    state=pick("v1_state","v2_state")
    joint=pick("rule","decision")
    extra=pick("rule","v2_selected")
    def table(items):
        result='<div class="wrap"><table><thead><tr>'+''.join(f'<th>{k}</th>' for k in
            ["Модель","Macro F1","Сигналов","Верно","Точность","Полнота"])+'</tr></thead><tbody>'
        for title,r,k in items:
            f=r[k+"_f1"]
            result+=f'<tr><td>{title}</td><td><strong>{fmt(f)}</strong><span style="width:{f*100:.2f}%"></span></td>'
            result+=f'<td>{r[k+"_signals"]}</td><td>{r[k+"_hits"]}</td>'
            result+=f'<td>{fmt(r[k+"_precision"]*100,1)}%</td><td>{fmt(r[k+"_recall"]*100,1)}%</td></tr>'
        return result+"</tbody></table></div>"
    cards="".join(f'<div class="stat"><small>{k}</small><b>{v}</b></div>' for k,v in
            [("Минутных окон",turn.n),("Инструментов",turn.symbols),("Разворотов",turn.actual),("Нулевой объём",turn.zero_volume)])
    cls="filtered" if flag else "raw"
    return f"""<div class="{cls}"><div class="row">{cards}</div>
    <article><h2>Разворот на последней свече</h2>
    <p class="hint">Macro F1 усредняет F1 трёх классов. Точность — доля верных сигналов, полнота — доля найденных событий. Учитываем минуту и сторону.</p>
    {table([("V1 · основная",turn,"baseline"),("V2 · скринер",turn,"candidate"),("Только согласие",agree,"candidate"),("Объединение",union,"candidate")])}
    <p class="hint">Согласие требует одной и той же стороны у двух моделей. Объединение принимает сигнал хотя бы одной модели и отменяет его при противоположных знаках.</p>
    <p>Разность V2 − V1 составляет {fmt(turn.delta)}. 95%-й интервал при повторных выборках монет от {fmt(turn.delta_p025)} до {fmt(turn.delta_p975)}.</p>
    <p>Для объединения разность с V1 составляет {fmt(union.delta)}. Интервал от {fmt(union.delta_p025)} до {fmt(union.delta_p975)}.</p><p class="hint">Оценки зависят от состава инструментов. Для вывода о переносе на другой рыночный режим нужны дополнительные дни.</p></article>
    <article><h2>Направление движения</h2>
    <p class="hint">{state.n} окон с десятью последующими закрытиями. Устойчивое движение требует семи закрытий по одну сторону и превышения порога волатильности.</p>
    {table([("V1",state,"baseline"),("V2",state,"candidate")])}</article>
    <article><h2>Совместный сигнал</h2>
    <p class="hint">{joint.actual} совпадений направления и разворота в разметке на {joint.n} окнах. Правило требует совпадения двух прогнозов V1, Decision оценивает их совместно.</p>
    {table([("Правило V1",joint,"baseline"),("Decision",joint,"candidate"),("Кандидат V2",extra,"candidate")])}
    <p class="hint">Сравниваем классификацию. Выставление заявок и исполнение сделок не моделируются.</p></article></div>"""

def targets():
    # Группы и цвета фиксированы для двух выборок. Данные не зависят от переключателя объёма.
    oct_test=pd.read_csv(ROOT/"labels29_cross.csv").iloc[:3]
    dec_test=pd.read_csv(ROOT/"labels29_dec.csv")
    order=["close","wick","both"]
    dec_test=dec_test[dec_test.День=="Все"].set_index("Модель").loc[order]
    names=["Закрытия","High/low","Совпадение"]
    def matrix(df):
        scores=df[names].to_numpy(dtype=float)
        cells=[]
        for i,row in enumerate(scores):
            cells.append('<b>'+names[i]+'</b>')
            for j,value in enumerate(row):
                cl=' class="win"' if value==scores[:,j].max() else ''
                cells.append(f'<span{cl}>{fmt(value,4)}</span>')
        return ('<div class="grid"><strong>Обучение ↓</strong><strong>Закрытия</strong>'
                '<strong>High/low</strong><strong>Оба</strong>'+''.join(cells)+'</div>')
    return f"""<article id="labels"><h2>Почему оценки по разным разметкам расходятся</h2>
    <p>Строка показывает, как размечали развороты при обучении. Столбец задаёт критерий проверки. В каждом столбце выделен лучший Macro F1 среди трёх октябрьских ансамблей.</p>
    <p class="hint">Отдельное исследование на октябрьском тесте и записях Анны. Переключатели источника, дней и объёма выше не меняют эти таблицы.</p>
    <h3>24–27 октября · {int(oct_test.Окон.iloc[0]):,} окон</h3>{matrix(oct_test)}
    <h3>18–19 декабря · записи Анны · {int(dec_test.Окон.iloc[0]):,} окон</h3>{matrix(dec_test)}
    <p>Закрытия определяют локальный экстремум цены закрытия. High/low учитывает внутриминутный диапазон. Для совпадения нужен одинаковый знак по обоим критериям. Из декабрьской проверки исключены 12 неоднозначных окон или окон без масштаба движения.</p>
    <details><summary>Что происходит после получения окна</summary>
    <p>В следующей таблице берём движение от закрытия t+1 до закрытия t+3 с учётом знака сигнала. Один базисный пункт равен 0,01%. Столбец «Без одной монеты» показывает диапазон средних при поочерёдном исключении инструментов.</p>
    {stability_view()}
    <p class="hint">Взяты все 1 625 окон с ценами до третьей минуты без отбора по будущему объёму. Выборки сигналов различны. Оценка не учитывает спред, комиссии и фактическую цену исполнения.</p></details></article>"""

def stability_view():
    data=pd.read_csv(ROOT/"labels29_stability.csv").query("Отбор=='Все окна'").set_index("Модель")
    values=[]
    for key,name in [('v1','V1'),('v2','V2'),('union','Объединение'),('close','Закрытия'),('wick','High/low'),('both','Совпадение')]:
        row=data.loc[key]
        values.append(f'<b>{name}</b><span>{int(row.Сигналов)}</span><span>{fmt(row.Среднее,2)}</span>'
                      f'<span>{fmt(row["Мин. без одной"],2)} … {fmt(row["Макс. без одной"],2)}</span>')
    return ('<div class="grid moves"><strong>Модель</strong><strong>Сигналы</strong>'
            '<strong>Б.п.</strong><strong>Без одной монеты</strong>'+''.join(values)+'</div>')

def archive_detail():
    df=pd.read_csv(ROOT/"archive_virtual.csv")
    v=df[df.period=="all"].set_index("method")
    lines=[]
    for key,name in [('rule','Правило'),('decision','Decision'),('v2_selected','V2')]:
        r=v.loc[key]
        lines.append(f'<b>{name}</b><span>{int(r.trades)}</span><span>{fmt(r.gross_bp,2)}</span><span>{fmt(r.net_bp,2)}</span>')
    return f"""<article id="archive-detail"><h2>Проверка за пределами коротких записей</h2>
    <p class="hint">Фиксированные результаты за оба дня с фильтром последнего объёма. Данные в этом разделе не зависят от переключателей выше.</p>
    <p>Оставляем только те архивные окна, у которых ни одна из 64 входных и десяти следующих минут не пересекается с проверенными окнами того же инструмента из записей Анны.</p>
    <div class="grid"><strong>Окна</strong><strong>V1</strong><strong>V2</strong><strong>Объединение</strong>
    <b>27 789</b><span>0,49401</span><span>0,51709</span><span>0,51751</span>
    <b>25 380</b><span>0,49159</span><span>0,51516</span><span>0,51573</span></div>
    <p>В скринере выбрана V2. У объединения на 1 411 сигналов больше и на 248 больше точных попаданий. Разница Macro F1 с V2 составляет 0,00042. Парный интервал от −0,00573 до +0,00710 включает ноль.</p>
    <details><summary>Чем классификация отличается от виртуальной сделки</summary>
    <p>Условная сделка открывается по цене открытия t+2 и закрывается на открытии t+12. Повторный вход ограничен на 12 минут по инструменту. Вычитаем 12 базисных пунктов на полный оборот. В таблице приведены средние изменения цены в базисных пунктах.</p>
    <div class="grid"><strong>Метод</strong><strong>Сделок</strong><strong>До затрат</strong><strong>После затрат</strong>{''.join(lines)}</div>
    <p>Для правила, Decision и V2 соответственно исключены 48, 87 и 45 попыток без подходящей цены или объёма. Ни один вариант не показал положительного среднего результата после принятых затрат. Это условная симуляция, в ней нет реального исполнения.</p></details></article>"""

def quality_panel(period):
    """Распределение оценок на 17 декабря и неизменные срезы на двух контрольных днях."""
    scores=pd.read_csv(ROOT/"quality_scores.csv")
    errors=pd.read_csv(ROOT/"quality_causes.csv")
    days=[18,19] if period=="both" else [18] if period=="first" else [19]
    scores=scores.loc[scores.day.isin(days)]
    errors=errors.loc[errors.day.isin(days)]
    prefix="quality-"+period
    controls=[]
    views=[]
    for group,caption,sign in [("all","Оба направления",0),("up","Вверх",1),("down","Вниз",-1)]:
        key=prefix+"-"+group
        checked=" checked" if sign==0 else ""
        controls.append(f'<input type="radio" id="{key}" name="{prefix}"{checked}><label for="{key}">{caption}</label>')
        part=scores if not sign else scores.loc[scores.side==sign]
        summary=part.groupby("q")[["alarms","hits","actual"]].sum()
        reasons=errors if not sign else errors.loc[errors.side==sign]
        causes=reasons.groupby("reason")["count"].sum()
        fp=int(summary.loc[0,"alarms"]-summary.loc[0,"hits"])
        if int(causes.sum())-int(causes.get("hit",0))!=fp:
            raise ValueError("Разные числа ложных сигналов")
        lines=[]
        for q,title in [(0,"Все"),(25,"От Q1"),(50,"От медианы"),(75,"От Q3")]:
            r=summary.loc[q]
            precision=100*r.hits/r.alarms
            recall=100*r.hits/r.actual
            values=[f"{v:.2f}".replace(".",",") for v in (precision,recall)]
            lines.append(f'<b>{title}</b><span>{r.hits} / {r.alarms}</span>'
                         f'<span>{values[0]}%<i style="width:{precision:.2f}%"></i></span>'
                         f'<span>{values[1]}%<i style="width:{recall:.2f}%"></i></span>')
        right=int(causes.get("right_extreme",0))
        lost=int(summary.loc[0,"hits"]-summary.loc[50,"hits"])
        views.append(f"""<div class="slice {group}">
        <div class="grid"><strong>Отбор</strong><strong>Верно / всего</strong><strong>Точность</strong><strong>Полнота</strong>{''.join(lines)}</div>
        <p>Отбор по медиане исключает <b>{lost}</b> верных прогнозов. Среди {fp} ложных сигналов без отбора в <b>{right}</b> случаях первым нарушилось условие трёх следующих закрытий.</p>
        </div>""")
    return f"""<article class="filtered quality"><h2>Помогает ли отбор по оценке V2</h2>
    <p>Точность показывает долю верных сигналов, полнота — долю найденных разворотов. Границы для каждого направления заданы по сигналам 17 декабря. Q1 и Q3 соответствуют 25-му и 75-му процентилям.</p>
    {''.join(controls)}{''.join(views)}
    <p class="hint">Для разворота вверх три следующих закрытия должны быть строго выше цены сигнала, для разворота вниз — строго ниже. Проверка доступна только после поступления свечей. Выбор направления влияет только на эту карточку.</p></article>"""


def render(frame):
    html=head
    archive=pd.read_csv(ROOT/"archive_scores.csv")
    for name,key in [("both","all"),("first","2026-12-18"),("last","2026-12-19")]:
        df=frame[frame.period==key]
        full=archive[archive.period==key]
        html+=f'<section class="{name}"><div class="fullSample">'+panel(full,True)+panel(full,False)+quality_panel(name)+'</div><div class="apiSample">'+panel(df,True)+panel(df,False)+"</div></section>"
    return html+archive_detail()+targets()+"""<footer><details><summary>Как получены оценки</summary>
    <p>Порог разворота по закрытиям учитывает волатильность и минимальный шаг цены по истории соответствующей выборки. Требуются три следующие свечи. Сравнение проводится на полученных окнах с последующей подтверждённой меткой, до проверки возраста сигнала. Окна соседних минут пересекаются.</p>
    <p>Результаты двух дней объединены по окнам. Для интервалов использованы 10 000 парных выборок по инструментам. Этот расчёт не оценивает смену рыночного режима.</p>
    </details></footer></main></html>"""

if __name__=="__main__":
    (ROOT/"Validation.html").write_text(render(pd.read_csv(ROOT/"compare_dec.csv")),encoding="utf-8",newline="\n")
