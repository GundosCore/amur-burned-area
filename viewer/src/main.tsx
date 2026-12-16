import {useEffect,useState} from 'react'
import {createRoot} from 'react-dom/client'
import Maps, {type Point} from './Maps'
import {Comparison, Cases, Runs, type Evidence} from './Evidence'
import './styles.css'
import './evidence.css'

type Metrics={name:string, pixels:number,ha:number,sha256:string}
type Report={crs:string,width:number,height:number,x:number,y:number,valid:number,excluded:number,
  dates:(string|null)[],models:Record<string,Metrics>}
export type Data={before:string,after:string,report:Report,demo:boolean,dnbr:string,
  reference:null|{lines:[number,number][][],valid:number,hits:Record<string,number>},
  layers:Record<string,Metrics & {overlay:string,codes:string,tiff:string}>}
const fmt=(n:number,d=0)=>n.toLocaleString('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d})
const bytes=(s:string)=>Uint8Array.from(atob(s),x=>x.charCodeAt(0))
function save(blob:Blob,name:string){
  const link=document.createElement('a')
  link.download=name
  link.href=URL.createObjectURL(blob)
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),3000)
}
function Results({data}:{data:Data}){
  const [outline,toggle]=useState(true)
  const [layer,setLayer]=useState(Object.keys(data.layers)[0])
  const [opacity,setOpacity]=useState(72)
  const [point,select]=useState<Point|null>(null)
  const r=data.report, current=data.layers[layer]
  const [index]=useState(()=>new Float32Array(bytes(data.dnbr).buffer))
  const [masks]=useState(()=>Object.fromEntries(Object.entries(data.layers).map(([k,l])=>[k,bytes(l.codes)])))
  const pos=point?point.row*r.width+point.col:-1
  const example=data.demo && point && ((point.row===445 && point.col===475)||(point.row===411 && point.col===495))
  return <section>
    <div className="metrics">{Object.entries(r.models).map(([k,m])=>
      <button key={k} aria-pressed={k===layer} className="metric" onClick={()=>setLayer(k)}>
        <span><i/>{m.name}</span><strong>{fmt(m.ha,2)} <small>га</small></strong>
        <span className="muted">{fmt(m.pixels)} пикс. · {fmt(100*m.pixels/r.valid,2)} % участка</span>
      </button>)}</div>
    <div className="panel results">
      <div className="row between"><h2>{data.demo?'Архаринский район':'Загруженные снимки'}</h2>
        <span className="muted">{r.crs} · {r.width} × {r.height} пикс.</span>
      </div>
      <Maps data={data} layer={layer} opacity={opacity} point={point} select={select} outline={outline} toggle={toggle}/>
      <div className="legend row between"><div className="row"><b className="dot"/>Гарь · {current.name}<b className="dot grey"/>Нет оценки</div>
        <label className="row">Маска <input type="range" min="0" max="100" value={opacity} onChange={e=>setOpacity(+e.target.value)}/>{opacity}%</label></div>
      <div className="inspect">{point ? <>
        <b>Строка {point.row}, столбец {point.col}</b> · X {r.x+point.col*20+10} м · Y {r.y-point.row*20-10} м
        <br/>{masks[layer][pos]===255?'Пиксель исключён':<>
          dNBR {fmt(index[pos],5)} {Object.entries(masks).map(([k,m])=>
            <span key={k}> · {r.models[k].name} — <b>{m[pos]?'гарь':'фон'}</b></span>)}</>}
        {example && <p>Вероятная ошибка порога у полевой дороги. На шести датах сохраняется структура поля. Изменение влажности грунта могло повлиять на индекс. Полевой проверки нет.</p>}
      </>:'Нажмите на снимок, чтобы увидеть координаты, изменение индекса и класс пикселя.'}</div>
      {data.reference && outline && <div className="coverage">
        <b>{fmt(100*data.reference.hits[layer]/data.reference.valid,2)} %</b> покрытия сезонного контура · {fmt(data.reference.hits[layer])} из {fmt(data.reference.valid)} пригодных пикселей.
        <p>Период разметки Greenpeace заканчивается 15 мая, за неделю до второго снимка.</p>
      </div>}
      <div className="row exports">
        <button onClick={()=>save(new Blob([bytes(current.tiff)],{type:'image/tiff'}),'mask_'+layer+'.tif')}>↓ Маска {current.name} · GeoTIFF</button>
        <button onClick={()=>save(new Blob([JSON.stringify(r,null,2)],{type:'application/json'}),'report.json')}>↓ Отчёт JSON</button>
      </div>
      <p className="muted">Оценено {fmt(r.valid)} пикс. · исключено {fmt(r.excluded)} · 1 пиксель = 0,04 га. Площадь по прогнозу требует независимой проверки.</p>
    </div>
  </section>
}

function App(){
  const [page,setPage]=useState(0)
  const [info,setInfo]=useState<Evidence|null>(null)
  const [archiveError,setArchiveError]=useState(false)
  const [demo,setDemo]=useState(true), [busy,setBusy]=useState(false)
  const [error,setError]=useState(''), [data,setData]=useState<Data|null>(null)
  const [method,setMethod]=useState('all')
  async function run(body:FormData){
    setBusy(true);setError('');setData(null)
    try{
      const response=await fetch('/api/analyze',{method:'POST',body})
      if(!response.headers.get('content-type')?.includes('json'))throw Error('Сервер не ответил. Проверьте запуск приложения.')
      const result=await response.json()
      if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Проверьте выбранные файлы.')
      setData({...result,demo:Boolean(result.reference)})
    } catch(e){setError(e instanceof Error?e.message:'Ошибка анализа')}
    finally{setBusy(false)}
  }
  useEffect(()=>{
    void run(new FormData())
    fetch('/api/experiments').then(response=>{
      if(!response.ok)throw Error()
      return response.json()
    }).then(setInfo).catch(()=>setArchiveError(true))
  },[])
  function reset(){setError('');setData(null)}
  return <>
    <header><div className="wrap row between">
      <div className="row"><svg viewBox="0 0 36 36" width="38" aria-hidden="true">
        <path fill="#9be5c4" d="M1 11 18 2l17 9-17 9z"/><path fill="none" stroke="#9be5c4" strokeWidth="3" d="m2 18 16 8 16-8M2 25l16 8 16-8"/>
      </svg><b>АМУР</b><span>Спутниковый анализ</span></div>
      <span className="local">Локальный режим</span>
    </div></header>
    <main className="wrap">
      <div className="heading row between">
        <h1>Выгоревшие территории</h1>
        <nav aria-label="Разделы">{['Карта','Сравнение','Ошибки','Запуски'].map((name,i)=>
          <button key={i} aria-pressed={i===page} onClick={()=>setPage(i)}>{name}</button>)}</nav>
      </div>
      <div hidden={page!==0}><div className="layout">
        <aside>
          <form className="panel" onSubmit={e=>{e.preventDefault();void run(new FormData(e.currentTarget))}} onChange={reset}>
            <fieldset disabled={busy}>
              <h2>Пара снимков</h2>
              <div className="tabs row">{['Пример','Свои файлы'].map((name,i)=>
                <button key={name} type="button" aria-pressed={demo===(i===0)} onClick={()=>{
                  if(demo!==(i===0)){setDemo(i===0);reset()}
                }}>{name}</button>)}</div>
              <input type="hidden" name="source" value={demo?'demo':'upload'}/>
              {demo?<div className="scene"><b>Амурская область</b><br/>5 и 22 мая 2020 г.<br/>Sentinel-2B · 20 м</div>:
                ['before','after'].map((name,i)=><label className="file" key={name}>{i?'После':'До'} пожара
                  <input required name={name} type="file" accept=".tif,.tiff"/></label>)}
              <details open={!demo}><summary>Формат и примеры файлов</summary>
                <p>Два GeoTIFF до 30 МБ каждый. Сетка 20 м, до 1 048 576 пикселей. Подписанные каналы Float32 в порядке B04, B03, B02, B8A, B12, valid. Отражение 0–1, маска пригодности 0 или 1.</p>
                <div className="row"><a href="/api/demo/before">↓ До</a><a href="/api/demo/after">↓ После</a></div>
              </details>
              <label className="method">Метод анализа
                <select name="method" value={method} onChange={e=>setMethod(e.target.value)}>
                  <option value="all">Сравнить три метода</option>
                  <option value="dnbr">dNBR</option><option value="rf">Random Forest</option><option value="catboost">CatBoost</option>
                </select>
              </label>
              <button className="run">{busy?'Идёт расчёт…':'Запустить анализ'}</button>
            </fieldset>
          </form>
          <div className="help"><b>Как читать результат</b>
            <p>Порог dNBR отмечает участки, где индекс горения снизился на 0,10 и более.</p>
            <p>Random Forest и CatBoost используют одни и те же 15 признаков. Выберите карточку метода над картой, чтобы сменить маску.</p>
            <p>Модели обучены на весенних пожарах Амурской области. Перенос на другие регионы и сезоны требует проверки.</p>
          </div>
        </aside>
        {data?<Results data={data}/>:<div className="panel empty" role="status">{busy?<><div className="spinner"/>Обработка снимков и расчёт площади…</>:
          error?<strong role="alert">{error}</strong>:'Выберите снимки и запустите анализ.'}</div>}
      </div></div>
      {page!==0 && <div className="archive">
        <div className="archive-title">Материалы эксперимента · Амурская область · весна 2020</div>
        {!info?<p role="status">{archiveError?'Не удалось загрузить архив эксперимента. Обновите страницу.':'Чтение архива…'}</p>:
          page===1?<Comparison info={info}/>:page===2?<Cases info={info}/>:<Runs info={info}/>}
      </div>}
      <footer>Снимки · Copernicus Sentinel-2, 2020, с обработкой. Контуры · участники проекта по картографированию пожаров © Greenpeace 2020, CC BY-SA 2.0. Загрузки обрабатываются локально.</footer>
    </main>
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
