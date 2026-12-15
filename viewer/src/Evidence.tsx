import {useState} from 'react'

type Run = {
  run_id:string, run_name:string, experiment:string, status:string,
  metrics:Record<string,number>, params:Record<string,string>, tags:Record<string,string>,
  artifacts:string[]
}
type Case = {id:string,row:number,col:number,dnbr:number,observations:{date:string,nbr:number}[]}
type Check = {crs:string, width:number, height:number, x:number, y:number, pixel_m:number,
  models:Record<string,{pixels_sha256:string}>}
export type Evidence = {
  runs:Record<string,Run>, cases:Case[],
  checks:{windows:Check,docker:Check},
  samples:{validation:{positive:number,negative:number,events:number}}
}

const labels:Record<string,string> = {dnbr:'dNBR',rf:'Random Forest'}
const integer=(n:number)=>n.toLocaleString('ru-RU')
const decimal=(n:number,d=4)=>n.toFixed(d).replace('.',',')
const metrics=[
  ['iou','IoU','Пересечение масок, делённое на их объединение'],
  ['dice','Dice','Удвоенное пересечение, делённое на сумму размеров масок'],
  ['precision','Точность','Доля гари по разметке среди срабатываний'],
  ['recall','Полнота','Доля найденных пикселей гари по разметке']
]

function Matrix({run,method,stage,negative}:{run:Run,method:string,stage:string,negative:number}){
  const count=(key:string)=>run.metrics[stage+'_'+key]
  const tp=count('tp'),fp=count('fp'),fn=count('fn'),tn=negative-fp
  return <article className="panel matrix">
    <h3>{labels[method]}</h3>
    <table>
      <thead><tr><th>Разметка ↓</th><th>Прогноз гари</th><th>Прогноз фона</th></tr></thead>
      <tbody>
        <tr><th>Гарь</th><td className="correct">{integer(tp)} TP</td><td>{integer(fn)} FN</td></tr>
        <tr><th>Фон</th><td>{integer(fp)} FP</td><td className="correct">{integer(tn)} TN</td></tr>
      </tbody>
    </table>
    <p>IoU = {integer(tp)} / ({integer(tp)} + {integer(fp)} + {integer(fn)}) = <b>{decimal(tp/(tp+fp+fn))}</b></p>
  </article>
}

export function Comparison({info}:{info:Evidence}){
  const [stage,setStage]=useState('val')
  const validation=stage==='val'
  const {runs,samples}=info
  const rf=runs.rf.metrics,base=runs.dnbr.metrics
  const negatives=validation?samples.validation.negative:rf.test_eval_unburned_px
  return <div className="stack">
    <div className="panel">
      <div className="row between">
        <h2>Качество на размеченных участках</h2>
        <div className="tabs row">
          <button aria-pressed={validation} onClick={()=>setStage('val')}>Валидация</button>
          <button aria-pressed={!validation} onClick={()=>setStage('test')}>Архара</button>
        </div>
      </div>
      <p className="muted">{validation?
        '17 апреля и 5 мая 2020 г. · Два отдельных пожара для подбора параметров. По 6 000 пикселей гари и фона.':
        '5 и 22 мая 2020 г. · Контрольный участок. В оценку вошли 67 891 пиксель внутри сезонного контура и 484 пикселя фоновых окон.'}</p>
      <div className="insight">{validation?
        <>На валидации лес пропустил на <b>{integer(base.val_fn-rf.val_fn)}</b> пикселей гари меньше, но дал на <b>{integer(rf.val_fp-base.val_fp)}</b> ложных срабатываний больше.</>:
        <>Полнота показывает покрытие сезонного контура. Фон проверен только в четырёх окнах, поэтому точность 1,0000 нельзя переносить на всю карту.</>}</div>
      <div className="key row">{Object.keys(runs).map(k=><span key={k}><i className={k}/>{labels[k]}</span>)}</div>
      <div className="charts">{metrics.map(([key,title,meaning])=>
        <div key={key} className="chart">
          <h3>{title}</h3>
          <p className="muted">{meaning}</p>
          {Object.entries(runs).map(([k,run])=>{
            const value=run.metrics[stage+'_'+key]
            return <div key={k} className="bar" aria-label={labels[k]+' '+title+' '+decimal(value)}>
              <div><i className={k} style={{width:100*value+'%'}}/></div><b>{decimal(value)}</b>
            </div>
          })}
        </div>)}</div>
    </div>
    <div className="matrix-grid">{Object.entries(runs).map(([k,run])=>
      <Matrix key={k} method={k} run={run} stage={stage} negative={negatives}/>)}</div>
    <div className="row between">
      <span className="muted">Матрицы ошибок в пикселях. FP — ложная тревога, FN — пропуск. TP и TN — верные ответы.</span>
      <a href="/api/evidence/comparison.json">↓ Отчёт эксперимента · JSON</a>
    </div>
  </div>
}

export function Cases({info}:{info:Evidence}){
  const [active,setActive]=useState('A')
  const choice=info.cases.find(c=>c.id===active)
  return <div className="stack">
    <article className="panel cases">
      <div className="row between">
        <h2>Разбор ложных срабатываний</h2>
        <div className="tabs row">{[...info.cases.map(item=>item.id),'rf'].map(id=>
          <button key={id} aria-pressed={active===id} onClick={()=>setActive(id)}>
            {id==='rf'?'Лес':'Точка '+id}
          </button>)}</div>
      </div>
      {choice ? <>
        <h3>{active==='A'?'Поле у диагональной дороги':'Изгиб полевой дороги'} · Архара</h3>
        <p>Порог dNBR сработал при <b>{decimal(choice.dnbr,5)}</b>. Случайный лес определил фон.
          {active==='A'?' На двух снимках сохраняются границы и полосы поля.':' Узкая полоса повторяет край дороги на обе даты.'}
          {' '}Изменение влажности почвы могло повлиять на индекс. Без полевой проверки это вероятная ошибка.</p>
        <a href={'/api/evidence/'+active+'.png'} target="_blank" rel="noreferrer">
          <img alt={'Снимки и прогноз в точке '+active} src={'/api/evidence/'+active+'.png'}/></a>
        <div className="row between"><h3>Индекс NBR за шесть дат</h3>
          <a href="/api/evidence/dates.csv">↓ Наблюдения · CSV</a></div>
        <div className="dates">{choice.observations.map(item=>
          <div key={item.date}>{Number(item.date.slice(-2))} мая<b>{decimal(item.nbr,5)}</b></div>)}</div>
        <p className="muted">Строка {choice.row}, столбец {choice.col}. Чтобы изменить масштаб и сравнить методы, на карте примера выберите «Точка {active}».</p>
        <div className="insight">Почему на Архаре в таблице 0 ложных тревог? Точки A и B лежат за пределами проверенного фона B01–B04 и не участвуют в расчёте.</div>
      </> : <>
        <p>На двух пожарах валидации лес принял за гарь {integer(info.runs.rf.metrics.val_fp)} пикселя фона.
          Жёлтым отмечены два примера. Фоновая разметка задана отступом от сезонных контуров на 300 м и более.</p>
        <a href="/api/evidence/validation.png" target="_blank" rel="noreferrer">
          <img src="/api/evidence/validation.png" alt="Два ошибочных прогноза леса на валидации относительно разметки"/></a>
      </>}
      <p className="muted">Нажмите на изображение, чтобы открыть его в полном размере.</p>
    </article>
  </div>
}

export function Runs({info}:{info:Evidence}){
  const {windows, docker}=info.checks
  const sameGrid=(['crs','width','height','x','y','pixel_m'] as const).every(k=>windows[k]===docker[k])
  const same=sameGrid && Object.keys(info.runs).every(k=>windows.models[k].pixels_sha256===docker.models[k].pixels_sha256)
  return <div className="stack">
    <div className="panel">
      <h2>История эксперимента {info.runs.rf.experiment}</h2>
      <p>Сохранённые карточки MLflow из <code>docs/02-model/runs/</code>. На четырёх пожарах обучали лес, на двух выбирали параметры. Архара осталась для итоговой проверки.</p>
      <div className="insight">Запуски из веб-приложения пересчитывают прогнозы локально. Они не меняют этот архив.</div>
    </div>
    <div className="matrix-grid">{Object.entries(info.runs).map(([k,run])=>
      <article className="panel run-card" key={k}>
        <div className="row between"><h2>{labels[k]}</h2><span className="badge">{run.status}</span></div>
        <p>{k==='rf'?run.params.n_estimators+' деревьев · глубина '+run.params.max_depth+' · seed '+run.params.random_state:
          'Фиксированный порог FIREMON · '+run.params.threshold.replace('.',',')}</p>
        <dl>
          <dt>IoU на валидации</dt><dd>{decimal(run.metrics.val_iou)}</dd>
          <dt>Площадь на Архаре</dt><dd>{integer(run.metrics.test_burned_ha_full_window)} га</dd>
          <dt>Версия кода</dt><dd><code>{run.tags.git_commit.slice(0,12)}</code></dd>
          <dt>SHA-256 разбиения, начало</dt><dd><code>{run.params.split_sha256}</code></dd>
        </dl>
        <p className="muted">Идентификатор запуска</p><code>{run.run_id}</code>
        <p className="muted">Отпечаток сетки и классов маски</p><code>{run.tags.mask_fingerprint}</code>
        <details><summary>Артефакты и команда повтора</summary>
          {run.artifacts.map(s=><p key={s}><code>{s}</code></p>)}
          <code>{run.tags.replay_command}</code>
          <p className="muted">Для повтора нужны исходные данные. Для леса дополнительно требуется локальная база MLflow с сохранённой моделью этого запуска.</p>
        </details>
        <a href={'/api/evidence/'+(k==='rf'?'random-forest':'dnbr-firemon')+'.json'}>↓ Карточка MLflow · JSON</a>
      </article>)}</div>
    <article className="panel run-card">
      <h2>Проверка воспроизводимости · Windows и Docker</h2>
      <p>{same?'В двух контрольных прогонах совпали сетка и SHA-256 классов обоих методов.':'В контрольных прогонах обнаружены различия.'}</p>
      <p className="muted">Отпечаток MLflow включает геопривязку. В отчёте карты pixels_sha256 учитывает классы по строкам. Поле sha256 относится к байтам файла GeoTIFF и может различаться из-за особенностей записи.</p>
      <div className="row"><a href="/api/evidence/windows.json">↓ Windows · JSON</a><a href="/api/evidence/docker.json">↓ Docker · JSON</a></div>
    </article>
  </div>
}
