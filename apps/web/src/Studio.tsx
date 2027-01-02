import {useState, type ReactNode} from 'react';
import {Icon} from './Brand';

type ProjectEntry = {id:string; name:string; revision:number};

export function Library({projects,open,disabled,children}:{
  projects:ProjectEntry[]; open:(id:string)=>void; disabled:boolean; children:ReactNode;
}) {
  const [query,setQuery] = useState('');
  const [sort,setSort] = useState<'default'|'name'>('default');
  const matches=projects.filter(project=>project.name.toLowerCase().includes(query.trim().toLowerCase()));
  if(sort==='name') matches.sort((a,b)=>a.name.localeCompare(b.name,'ru',{numeric:true}));
  return <div className="libraryLayout">
    <section className="projectLibrary" aria-label="Библиотека проектов">
      <div className="libraryTools">
        <h2>Мои проекты <span>{projects.length}</span></h2>
        {projects.length>0&&<>
          <label className="projectSearch"><Icon name="search"/>
            <input type="search" aria-label="Поиск по названию" placeholder="Найти проект" value={query} onChange={e=>setQuery(e.target.value)}/>
          </label>
          <select aria-label="Порядок проектов" value={sort} onChange={e=>setSort(e.target.value==='name'?'name':'default')}>
            <option value="default">По умолчанию</option><option value="name">По названию</option>
          </select>
        </>}
      </div>
      {matches.length?matches.map(p=><button className="projectCard" key={p.id} disabled={disabled} onClick={()=>open(p.id)}>
        <span className="fileIcon"><Icon name="score"/></span>
        <strong>{p.name}</strong><small>Ревизия {p.revision}</small><Icon name="arrow"/>
      </button>):<div className="libraryEmpty">
        <Icon name={query?'search':'folder'}/>
        {query?<><h3>Проект не найден</h3><button onClick={()=>setQuery('')}>Сбросить поиск</button></>:
          <><h3>Здесь появятся твои проекты</h3><p>Начни с записи или перетащи файл Guitar Pro в окно.</p></>}
      </div>}
    </section>
    <aside className="libraryStorage">{children}</aside>
  </div>;
}

// Geometric illustrations for the three entry points. No samples from user projects.
export function SourceArt({kind}:{kind:'audio'|'video'|'gp'}) {
  return <svg className="sourceArt" viewBox="0 0 320 126" aria-hidden="true" preserveAspectRatio="xMidYMid slice">
    {kind==='video'?<g transform="rotate(-11 160 63)">
      <rect x="-20" y="11" width="360" height="104" rx="4" fill="#25252b" stroke="#828187"/>
      {[20,106].map(y=><g key={y} fill="#8d8a88">{Array.from({length:23},(_,i)=><rect key={i} x={i*16-9} y={y-3} width="8" height="5" rx="1"/>)}</g>)}
      <g stroke="#77767d" fill="none">{[0,1,2,3,4,5].map(i=><path key={i} d={'M-10 '+(36+i*11)+'h340'}/>)}</g>
      {[6,73,135,192,245,295].map(x=><path key={x} d={'M'+x+' 33v61'} stroke="#b2ada7" strokeWidth="2"/>)}
      <circle cx="160" cy="63" r="33" fill="#ec795e"/>
      <path d="M152 49v28l23-14z" fill="#19191d" transform="rotate(11 160 63)"/>
    </g>:kind==='audio'?<>
      <g stroke="#f3ac9b" opacity=".6">{[0,1,2,3,4].map(i=><path key={i} d={'M'+(i*76+8)+' 12v102'}/>)}</g>
      {Array.from({length:78},(_,i)=>{
        const amplitude=(Math.sin(.088*i)**2*38+6)*(0.48+.55*Math.sin(i*1.7)**2);
        return <path key={i} d={'M'+(4.2*i)+' '+(63-amplitude)+'v'+(amplitude*2)}
          stroke={i<47?'#fff5ed':'#452420'} strokeWidth="2.5" strokeLinecap="round"/>;
      })}
      <path d="M196 8h8l-4 6v104" stroke="#221b19" fill="#221b19" strokeWidth="1.6"/>
    </>:<g transform="rotate(10 160 63)">
      <rect x="39" y="-24" width="242" height="188" rx="5" fill="#fffdf6" stroke="#aba496"/>
      <path d="M58 5h72m-72 9h50m-50 97h44" stroke="#b8b2a4" strokeWidth="4"/>
      <g stroke="#4d4b48">{[0,1,2,3,4,5].map(i=><path key={i} d={'M58 '+(36+i*11)+'h204'}/>)}
        <path d="M58 36v55m204-55v55m-4-55v55"/></g>
      <rect x="134" y="27" width="44" height="73" fill="#ed795c" opacity=".33"/>
      <path stroke="#b3402d" d="M134 27v73" strokeWidth="2"/>
      <rect x="69" y="32" width="20" height="65" fill="#fffdf6"/>
      <text x="74" y="48" fill="#232327" fontFamily="monospace" fontWeight="bold" fontSize="16">T<tspan x="74" dy="19">A</tspan><tspan x="74" dy="19">B</tspan></text>
    </g>}
  </svg>;
}

const tools = [
  ['notes','Ноты','score'],['analysis','Аудиосверка','audio'],['rhythm','Ритм','tempo'],
  ['geometry','Гриф','frets'],['sync','Синхронизация','sync'],['media','Файлы','folder'],
] as const;
export type ToolPage = typeof tools[number][0];

export function ToolRail({page,onChange}:{page:string;onChange:(page:ToolPage)=>void}) {
  return <nav className="tabs" aria-label="Инструменты редактора">
    {tools.map(([key,label,icon])=><button key={key} aria-pressed={page===key} aria-label={label} title={label}
      className={page===key?'selected':''} onClick={()=>onChange(key)}>
      <Icon name={icon}/><span>{key==='sync'?'Синхр.':key==='analysis'?'Сверка':label}</span>
    </button>)}
  </nav>;
}

export function PanelHeading({page}:{page:string}) {
  return <div className="inspectorTitle"><h2>{tools.find(([id])=>id===page)?.[1]}</h2>
    <button className="backToStage" onClick={()=>document.querySelector<HTMLElement>('.workspaceBar')?.scrollIntoView()}>К рабочей области ↑</button>
  </div>;
}
