import { useState } from 'react';

const preference = 'ritsu.theme';
function initialTheme() {
  try { return localStorage.getItem(preference) === 'dark' ? 'dark' : 'light'; }
  catch { return 'light'; }
}
document.documentElement.dataset.theme = initialTheme();

const paths = {
  inspector: 'M3 4h18v16H3zM14 4v16m3-12h1m-1 4h1m-1 4h1',
  tempo: 'M9 3h6l5 18H4L9 3ZM8 16h8m-4 0 7-12',
  frets: 'M2 6h20v12H2zM2 10h20M2 14h20M9 6v12m7-12v12',
  sync: 'M3 8h17m-4-4 4 4-4 4M21 16H4l4 4m-4-4 4-4',
  search: 'M16 10a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0Zm-2 5 7 7',
  split: 'M3 4h18v16H3zM12 4v16',
  previous: 'M5 5v14m14-14v14L8 12z',
  next: 'M19 5v14M5 5v14l11-7z',
  loop: 'M3 11V9a3 3 0 0 1 3-3h14l-3-3m3 3-3 3M21 13v2a3 3 0 0 1-3 3H4l3 3m-3-3 3-3',
  moon: 'M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z',
  sun: 'M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
  undo: 'M9 4 3 10l6 6M4 10h10q7 0 7 7v2',
  redo: 'M15 4l6 6-6 6m5-6H10q-7 0-7 7v2',
  video: 'M3 5h12v14H3zM15 10l6-4v12l-6-4',
  audio: 'M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4',
  score: 'M9 17V5l11-2v12M9 17a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm11-2a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
  folder: 'M2 6V4h8l3 3h9v13H2V6ZM2 10h20',
  export: 'M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6',
  arrow: 'M5 12h14m-6-6 6 6-6 6',
  play: 'M6 4v16l13-8z',
  pause: 'M7 5v14m10-14v14',
};
export function Icon({name}: {name: keyof typeof paths}) {
  return <svg className="icon" viewBox="0 0 24 24" width="18" height="18"
    fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"
    strokeLinejoin="round" aria-hidden="true"><path d={paths[name]}/></svg>;
}

export function ThemeButton() {
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === 'dark');
  const label = dark ? 'Включить светлую тему' : 'Включить тёмную тему';
  function toggle() {
    const next = dark ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    setDark(!dark);
    try { localStorage.setItem(preference, next); } catch { /* Session only. */ }
  }
  return <button className="themeButton" title={label} aria-label={label} onClick={toggle}>
    <Icon name={dark ? 'sun' : 'moon'}/>
  </button>;
}

export function BrandLogo() {
  return <span className="wordmark">
    <img className="day" src="/assets/ritsu/ritsu-primary.svg" alt="RITSU"/>
    <img className="night" src="/assets/ritsu/ritsu-inverse.svg" alt="RITSU"/>
    <img className="compact" src="/assets/ritsu/ritsu-symbol.svg" alt="RITSU"/>
  </span>;
}
