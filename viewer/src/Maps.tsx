import {useEffect, useRef} from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import type {Data} from './main'

export type Point = {row:number, col:number}
type Props = {data:Data, layer:string, opacity:number, point:Point|null, select:(p:Point|null)=>void,
  outline:boolean,toggle:(v:boolean)=>void}

export default function Maps({data,layer,opacity,point,select,outline,toggle}:Props){
  const left=useRef<HTMLDivElement>(null), right=useRef<HTMLDivElement>(null)
  const maps=useRef<L.Map[]>([]), overlay=useRef<L.ImageOverlay|null>(null)
  const {height:h,width:w,dates}=data.report
  const bounds=L.latLngBounds([0,0],[h,w])
  function home(){ maps.current.forEach(m=>m.fitBounds(bounds,{animate:false})) }

  useEffect(()=>{
    const pair=[left.current!,right.current!].map((node,i)=>{
      const map=L.map(node,{crs:L.CRS.Simple, minZoom:-6,maxZoom:6,zoomSnap:0.1,
        zoomDelta:0.5,attributionControl:false,zoomControl:false,zoomAnimation:false,
        maxBounds:bounds.pad(.25),maxBoundsViscosity:1, inertia:false})
      L.imageOverlay(i?data.after:data.before,bounds).addTo(map)
      map.on('click',e=>{
        const row=Math.floor(h-e.latlng.lat),col=Math.floor(e.latlng.lng)
        if(row>=0 && row<h && col>=0 && col<w) select({row,col})
      })
      return map
    })
    maps.current=pair
    home()
    let busy=false
    pair.forEach((m,i)=>m.on('move',()=>{
      if(busy)return
      busy=true
      pair[1-i].setView(m.getCenter(),m.getZoom(),{animate:false})
      busy=false
    }))
    let previousSize=''
    const observer=new ResizeObserver(([entry])=>{
      const {width,height}=entry.contentRect
      if(!width||!height)return
      const size=width+'x'+height
      pair.forEach(m=>m.invalidateSize())
      if(previousSize!==size)home()
      previousSize=size
    })
    observer.observe(left.current!)
    return ()=>{observer.disconnect(); pair.forEach(m=>m.remove())}
  },[data])

  useEffect(()=>{
    const mask=L.imageOverlay(data.layers[layer].overlay,bounds,{opacity:opacity/100}).addTo(maps.current[1])
    overlay.current=mask
    return ()=>{mask.remove()}
  },[data,layer])
  useEffect(()=>{overlay.current?.setOpacity(opacity/100)},[opacity])
  useEffect(()=>{
    const ref=data.reference
    if(!outline || !ref)return
    const lines=maps.current.map(m=>L.polyline(ref.lines,{
      color:'#53fff1',weight:2,opacity:.95,interactive:false,className:'outline'
    }).addTo(m))
    return ()=>{lines.forEach(line=>line.remove())}
  },[data,outline])
  useEffect(()=>{
    if(!point)return
    const markers=maps.current.map(m=>L.circleMarker([h-point.row-.5,point.col+.5],
      {radius:7,weight:2,color:'white',fillOpacity:0,interactive:false,className:'target'}).addTo(m))
    return ()=>{markers.forEach(m=>m.remove())}
  },[point,data])
  function focus(row:number,col:number){
    maps.current[0].setView([h-row-.5,col+.5],2,{animate:false})
    select({row,col})
  }
  return <>
    <div className="maptools">
      <div className="row">
        <button aria-label="Уменьшить" onClick={()=>maps.current[0].zoomOut(.5)}>−</button>
        <button aria-label="Увеличить" onClick={()=>maps.current[0].zoomIn(.5)}>+</button>
        <button onClick={()=>{home();select(null)}}>Весь участок</button>
      </div>
      {data.demo && <div className="row">
        <label className="outline-switch"><input type="checkbox" checked={outline} onChange={e=>toggle(e.target.checked)}/> Сезонный контур</label>
        <button onClick={()=>focus(445,475)}>Точка A</button>
        <button onClick={()=>focus(411,495)}>Точка B</button>
      </div>}
    </div>
    <div className="maps">
      {[left,right].map((ref,i)=><div className="frame" key={i}>
        <div ref={ref} className="map"/>
        <div className="tag">{i?'После':'До'} {dates[i] && ' · '+dates[i]!.split('-').reverse().join('.')}</div>
      </div>)}
    </div>
  </>
}
